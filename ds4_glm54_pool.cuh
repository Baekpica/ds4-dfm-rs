/* Included by ds4_glm54_gpu.cuh. GLM-5.4's experts between SSD and memory.
 *
 * The release holds 139 GiB of expert records, more than the host's memory.
 * The pool keeps the most used ones in pinned memory that both the SSD
 * (O_DIRECT) and the GPU address: a miss lands where the kernels read it.
 *
 *   part files --pread--> slot <--pointer-- expert kernels
 *
 * Records come in two sizes (12- and 13-bit layers), so slots do too. A slot
 * is overwritten only when no launched kernel can still read it: `pin` names
 * the last evaluation that may, `serial` the one the host has reached.
 *
 * Two access patterns:
 *   demand   decode and short appends: misses replace the least used slots
 *   stream   long prefill reads every expert of every layer, which would
 *            cycle any replacement policy; absent experts then pass through
 *            a few staging slots, read ahead in evaluation order, and the
 *            resident set stays. */
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace glm54 {

enum { POOL_CLASSES = 2, POOL_IO_THREADS = 8, POOL_PIECE = 1u << 20, POOL_STAGE = 128 };
static constexpr uint64_t POOL_SEGMENT = 512ull << 20, POOL_BLOCK = 32ull << 20;
// A block this slow made the kernel compact. Rest three times as long after it, which
// holds memory pressure near a quarter, and end the growth after five seconds of them.
static constexpr double POOL_SLOW_S = 0.1, POOL_SLOW_REST = 3.0, POOL_SLOW_MOST = 5.0;
// Bytes of the 13-bit class: 28 of 75 MoE layers, each read twice a token.
static constexpr double POOL_LOOP_SHARE = 0.42;
// Tokens after which a use counts half.
static constexpr double POOL_HALF_LIFE = 64.0;
static constexpr int POOL_KEYS = GLM54_ALL_LAYERS * GLM54_EXPERTS;

enum class urgency { now, ahead };

struct pool_slot {
    uint8_t *ptr = nullptr;
    int key = -1;
    uint64_t pin = 0;
    bool stage = false, dead = false;
    std::atomic<int> pending{0};
};

struct pool_piece {
    std::atomic<int> *pending;
    uint8_t *dst;
    int fd;
    uint64_t offset, bytes, need;   // need: bytes the file still holds, less than `bytes` in the last record's padding
};

static double now_s() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* A segment's memory: 2 MiB pages of the host both processors map. Pages from
 * cudaHostAlloc are shmem to the kernel, which takes them for movable: with
 * 96 GiB pinned, kcompactd tried to migrate them without end and the memory
 * guard read a stalled host. The GPU also reads these faster, 232 against
 * 190 GB/s, and O_DIRECT fills both alike.
 *
 * Once the kernel is out of whole 2 MiB blocks it compacts for each page and
 * stalls the host: a block of 32 MiB takes a second instead of 3 ms. One slow
 * block means little, as after a build: the next ones may be quick again. When
 * `slow`, the seconds spent on them, runs out the segment ends (null) and with
 * it the pool's growth. */
static void segment_free(uint8_t *ptr, uint64_t bytes) {
    for (uint64_t at = 0; at < bytes; at += POOL_BLOCK) { (void)cuMemUnmap((CUdeviceptr)ptr + at, POOL_BLOCK); }
    (void)cuMemAddressFree((CUdeviceptr)ptr, POOL_SEGMENT);
}

static uint8_t *segment_alloc(double *slow) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    CUmemAccessDesc access[2] = {};
    access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[1].location = prop.location;
    access[0].flags = access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUdeviceptr base;
    if (cuMemAddressReserve(&base, POOL_SEGMENT, 0, 0, 0) != CUDA_SUCCESS) { return nullptr; }
    uint64_t held = 0;
    bool ok = true;
    while (ok && held < POOL_SEGMENT) {
        const double t = now_s();
        CUmemGenericAllocationHandle handle;
        if (cuMemCreate(&handle, POOL_BLOCK, &prop, 0) != CUDA_SUCCESS) { break; }
        // The mapping keeps the memory once the handle is gone.
        ok = cuMemMap(base + held, POOL_BLOCK, 0, handle, 0) == CUDA_SUCCESS;
        (void)cuMemRelease(handle);
        held += ok ? POOL_BLOCK : 0;
        const double took = now_s() - t;
        if (took < POOL_SLOW_S) { continue; }
        *slow += took;
        ok = ok && *slow < POOL_SLOW_MOST;
        if (ok) { std::this_thread::sleep_for(std::chrono::duration<double>(took * POOL_SLOW_REST)); }
    }
    if (ok && held == POOL_SEGMENT && cuMemSetAccess(base, POOL_SEGMENT, access, 2) == CUDA_SUCCESS) { return (uint8_t *)base; }
    segment_free((uint8_t *)base, held);
    return nullptr;
}

struct pool_segment {
    uint8_t *ptr;
    int cls;
    std::vector<pool_slot *> slots;
};

struct pool_stats {
    uint64_t hits = 0, misses = 0, ahead = 0, streamed = 0, bytes = 0;
    double wait = 0;
};

class expert_pool {
public:
    pool_stats stats;
    uint64_t serial = 1;

    static int key_of(unsigned il, unsigned e) { return (int)(il * GLM54_EXPERTS + e); }
    static int class_of(int key) { return glm54_bits(key / GLM54_EXPERTS) == 13; }
    static uint64_t pitch(int cls) { return glm54_expert_bytes(cls ? 13 : 12); }

    // A descriptor of our own past the page cache: O_DIRECT is a property of the open file.
    static int direct(int file) {
        const std::string path = "/proc/self/fd/" + std::to_string(file);
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        return fd < 0 ? ::open(path.c_str(), O_RDONLY) : fd;
    }

    bool open(const glm54_weights *w, const glm54_part *parts, unsigned count) {
        at_.assign(POOL_KEYS, {-1, 0, 0});
        slot_of_.assign(POOL_KEYS, nullptr);
        heat_.assign(POOL_KEYS, -INFINITY);
        for (unsigned il = GLM54_FIRST_MOE; il < (w->mtp ? GLM54_ALL_LAYERS : GLM54_LAYERS); il++) {
            for (unsigned p = 0; p < count; p++) {
                const uint64_t first = w->layer[il].expert[0];
                if (first < parts[p].base || first >= parts[p].base + parts[p].bytes) { continue; }
                const int fd = direct(parts[p].fd);
                if (fd < 0) { return false; }
                fds_.push_back(fd);
                for (unsigned e = 0; e < GLM54_EXPERTS; e++) {
                    at_[key_of(il, e)] = {fd, w->layer[il].expert[e] - parts[p].base, parts[p].bytes};
                }
            }
            if (at_[key_of(il, 0)].fd < 0) { return false; }
        }
        for (int i = 0; i < POOL_IO_THREADS; i++) { workers_.emplace_back([this] { work(); }); }
        return true;
    }

    ~expert_pool() {
        {
            std::lock_guard<std::mutex> l(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        for (auto &t : workers_) { t.join(); }
        for (int fd : fds_) { close(fd); }
        collect();
        for (auto &s : segments_) { segment_free(s.ptr, POOL_SEGMENT); }
    }

    uint64_t bytes() const { return segments_.size() * POOL_SEGMENT; }
    bool full() const { return full_; }   // the host ran out of whole blocks before `grow` was done

    // Allocate segments until the pool holds `target` bytes.
    bool grow(uint64_t target) {
        while (!full_ && bytes() + POOL_SEGMENT <= target) {
            unsigned loop = 0;
            for (const auto &s : segments_) { loop += s.cls; }
            const int cls = loop < POOL_LOOP_SHARE * (segments_.size() + 1);
            uint8_t *p = segment_alloc(&slow_);
            full_ = !p;
            if (p) { add(p, cls); }
        }
        return bytes() >= GLM54_POOL_MIN / 2;
    }

    // Free the least used segments until the pool is at most `target` bytes.
    // Kernels launched before the call must have finished, and no stream runs.
    bool shrink(uint64_t target) {
        while (bytes() > target) {
            pool_segment s;
            if (!take(&s)) { return false; }
            segment_free(s.ptr, POOL_SEGMENT);
            full_ = false;
            slow_ = 0;
        }
        return true;
    }

    // Lend the least used segment as plain memory, under shrink's conditions.
    // Freeing it and allocating anew stalls a full host in reclaim.
    uint8_t *lend() {
        pool_segment s;
        if (bytes() <= GLM54_POOL_MIN / 2 || !take(&s)) { return nullptr; }
        lent_.push_back({s.ptr, s.cls, {}});
        return s.ptr;
    }

    void collect() {
        for (const auto &s : lent_) { add(s.ptr, s.cls); }
        lent_.clear();
    }

    // Fill empty slots with the given experts, most used first.
    void seed(const std::vector<int> &order) {
        for (int key : order) {
            if (slot_of_[key] || at_[key].fd < 0) { continue; }
            pool_slot *s = empty(class_of(key));
            if (s) { load(s, key, urgency::ahead); }
        }
    }

    // Wait until every read asked for has landed.
    bool settle() {
        for (const auto &s : slots_) {
            while (s.pending.load(std::memory_order_acquire) > 0 && !failed_.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        }
        return !failed_.load();
    }

    void tick(double tokens) { clock_ += tokens; }

    void touch(int key) {
        const double t = clock_ / POOL_HALF_LIFE, old = heat_[key];
        heat_[key] = (float)(old == -INFINITY ? t : t + log2(1.0 + exp2(old - t)));
    }

    // Slot of `key`, reading it when absent. null: every slot is in use.
    pool_slot *get(int key, uint64_t pin, urgency u) {
        pool_slot *s = slot_of_[key];
        if (s) {
            if (u == urgency::now) { stats.hits++; }
        } else {
            s = claim(class_of(key));
            if (!s) { return nullptr; }
            if (u == urgency::now) { stats.misses++; } else { stats.ahead++; }
            load(s, key, u);
        }
        s->pin = std::max(s->pin, pin);
        return s;
    }

    bool resident(int key) const { return slot_of_[key] != nullptr; }

    // Start reading an expert the next layer may route to; it stays until that layer has run.
    void expect(int key) { (void)get(key, serial + 1, urgency::ahead); }

    bool wait(pool_slot *s) {
        if (s->pending.load(std::memory_order_acquire) > 0) {
            const double t = now_s();
            while (s->pending.load(std::memory_order_acquire) > 0) { std::this_thread::yield(); }
            stats.wait += now_s() - t;
        }
        return !failed_.load();
    }

    // Gather rows of a file into `dst`; runs of neighbouring rows make one read.
    bool rows(uint8_t *dst, int fd, uint64_t base, uint64_t row, const int *ids, unsigned n) {
        std::atomic<int> pending{0};
        {
            std::lock_guard<std::mutex> l(mutex_);
            for (unsigned i = 0; i < n;) {
                unsigned j = i + 1;
                while (j < n && ids[j] == ids[j - 1] + 1) { j++; }
                const uint64_t bytes = (j - i) * row;
                pending.fetch_add(1);
                urgent_.push_back({&pending, dst + i * row, fd, base + ids[i] * row, bytes, bytes});
                i = j;
            }
        }
        ready_.notify_all();
        while (pending.load(std::memory_order_acquire) > 0) { std::this_thread::yield(); }
        return !failed_.load();
    }

    // Read `bytes` of a file at `offset` into `dst`, which has room up to the next page.
    bool file(uint8_t *dst, int file, uint64_t offset, uint64_t bytes) {
        const int fd = direct(file);
        if (fd < 0) { return false; }
        std::atomic<int> pending{0};
        {
            std::lock_guard<std::mutex> l(mutex_);
            for (uint64_t at = 0; at < bytes; at += POOL_PIECE) {
                const uint64_t n = std::min<uint64_t>(POOL_PIECE, bytes - at);
                pending.fetch_add(1);
                urgent_.push_back({&pending, dst + at, fd, offset + at, (n + 4095) / 4096 * 4096, n});
            }
        }
        ready_.notify_all();
        while (pending.load(std::memory_order_acquire) > 0) { std::this_thread::yield(); }
        close(fd);
        return !failed_.load();
    }

    // Read the absent experts of `layers`, in order, through staging slots.
    bool stream_begin(const std::vector<int> &layers) {
        queue_.clear();
        next_ = 0;
        for (int il : layers) {
            for (unsigned e = 0; e < GLM54_EXPERTS; e++) {
                const int key = key_of(il, e);
                if (!slot_of_[key]) { queue_.push_back(key); }
            }
        }
        for (int c = 0; c < POOL_CLASSES; c++) {
            for (int i = 0; i < POOL_STAGE && !queue_.empty(); i++) {
                pool_slot *s = claim(c);
                if (!s) { return false; }
                drop(s);
                s->stage = true;
                free_[c].push_back(s);
            }
        }
        // The staging slots may have evicted experts already passed over.
        std::vector<int> all;
        for (int il : layers) {
            for (unsigned e = 0; e < GLM54_EXPERTS; e++) {
                const int key = key_of(il, e);
                if (!slot_of_[key]) { all.push_back(key); }
            }
        }
        queue_ = std::move(all);
        pump();
        return true;
    }

    // Next staged expert of layer `il`, in queue order; null when none is left.
    pool_slot *stream_next(int il) {
        pump();
        // Nothing on its way, more to come: every staging slot still feeds a kernel.
        while (staged_.empty() && next_ < queue_.size() && !retiring_.empty()) {
            if (retiring_.front().done) { cudaEventSynchronize(retiring_.front().done); }
            pump();
        }
        if (staged_.empty()) { return nullptr; }
        pool_slot *s = staged_.front();
        if (s->key / GLM54_EXPERTS != il) { return nullptr; }
        staged_.pop_front();
        return s;
    }
    bool stream_ready() const { return !staged_.empty() && staged_.front()->pending.load() == 0; }

    // The kernels reading `s` end before `done` (null: none was launched).
    void stream_retire(pool_slot *s, cudaEvent_t done) { retiring_.push_back({s, done}); }

    void stream_end() {
        for (auto &r : retiring_) {
            if (r.done) { cudaEventSynchronize(r.done); }
            free_[class_of(r.slot->key)].push_back(r.slot);
        }
        retiring_.clear();
        for (auto *s : staged_) {
            wait(s);
            free_[class_of(s->key)].push_back(s);
        }
        staged_.clear();
        queue_.clear();
        next_ = 0;
        for (auto &f : free_) {
            for (auto *s : f) {
                s->stage = false;
                // What it last held is as good a resident as any.
                if (s->key >= 0 && !slot_of_[s->key]) { slot_of_[s->key] = s; } else { s->key = -1; }
            }
            f.clear();
        }
    }

private:
    struct place { int fd; uint64_t offset, end; };   // end: size of the part
    struct retired { pool_slot *slot; cudaEvent_t done; };

    std::vector<place> at_;
    std::vector<pool_slot *> slot_of_;
    std::vector<float> heat_;   // log2 of the decayed use count, at clock 0
    double clock_ = 0;
    std::deque<pool_slot> slots_;
    std::vector<pool_slot *> class_[POOL_CLASSES], free_[POOL_CLASSES];
    std::vector<pool_segment> segments_, lent_;
    bool full_ = false;   // the host has no more whole blocks
    double slow_ = 0;     // seconds slow blocks have taken since the pool last shrank

    void add(uint8_t *ptr, int cls) {
        pool_segment s{ptr, cls, {}};
        for (uint64_t i = 0; i < POOL_SEGMENT / pitch(cls); i++) {
            slots_.emplace_back();
            slots_.back().ptr = ptr + i * pitch(cls);
            s.slots.push_back(&slots_.back());
            class_[cls].push_back(&slots_.back());
        }
        segments_.push_back(std::move(s));
    }

    // Empty the least used segment and hand it over.
    bool take(pool_segment *out) {
        int best = -1;
        double low = INFINITY;
        unsigned in_class[POOL_CLASSES] = {};
        for (const auto &s : segments_) { in_class[s.cls]++; }
        const double share = (double)in_class[1] / segments_.size();
        for (int i = 0; i < (int)segments_.size(); i++) {
            const auto &s = segments_[i];
            // Keep the classes near their shares.
            if (s.cls != (share > POOL_LOOP_SHARE) || in_class[s.cls] < 2) { continue; }
            double sum = 0;
            for (const auto *c : s.slots) { sum += c->key < 0 ? 0 : exp2(heat_[c->key] - clock_ / POOL_HALF_LIFE); }
            if (sum < low) { low = sum; best = i; }
        }
        if (best < 0) { return false; }
        cancel(segments_[best]);
        for (auto *c : segments_[best].slots) {
            if (c->key >= 0) { slot_of_[c->key] = nullptr; }
            c->key = -1;
            c->dead = true;
        }
        auto &list = class_[segments_[best].cls];
        list.erase(std::remove_if(list.begin(), list.end(), [](const pool_slot *c) { return c->dead; }), list.end());
        *out = std::move(segments_[best]);
        segments_.erase(segments_.begin() + best);
        return true;
    }
    std::vector<int> fds_, queue_;
    size_t next_ = 0;
    std::deque<pool_slot *> staged_;
    std::deque<retired> retiring_;

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<pool_piece> urgent_, ahead_;
    std::vector<std::thread> workers_;
    std::atomic<bool> failed_{false};
    bool stop_ = false;

    void drop(pool_slot *s) {
        if (s->key >= 0 && !s->stage) { slot_of_[s->key] = nullptr; }
        s->key = -1;
    }

    // Take back the segment's queued reads and wait for the running ones.
    void cancel(const pool_segment &s) {
        {
            std::lock_guard<std::mutex> l(mutex_);
            for (auto *q : {&urgent_, &ahead_}) {
                std::deque<pool_piece> keep;
                for (const auto &p : *q) {
                    if (p.dst < s.ptr || p.dst >= s.ptr + POOL_SEGMENT) { keep.push_back(p); } else { p.pending->fetch_sub(1); }
                }
                q->swap(keep);
            }
        }
        for (const auto *c : s.slots) {
            while (c->pending.load(std::memory_order_acquire) > 0) { std::this_thread::yield(); }
        }
    }

    pool_slot *empty(int cls) {
        for (auto *s : class_[cls]) {
            if (s->key < 0 && !s->stage && !s->pending.load()) { return s; }
        }
        return nullptr;
    }

    pool_slot *victim(int cls) {
        pool_slot *best = nullptr;
        float low = INFINITY;
        for (auto *s : class_[cls]) {
            if (s->stage || s->pin >= serial || s->pending.load(std::memory_order_relaxed) > 0) { continue; }
            if (s->key < 0) { return s; }
            if (heat_[s->key] < low || !best) { low = heat_[s->key]; best = s; }
        }
        return best;
    }

    // A victim, once a read in flight frees one if need be.
    pool_slot *claim(int cls) {
        for (;;) {
            pool_slot *s = victim(cls);
            if (s) { return s; }
            bool landing = false;
            for (const auto *c : class_[cls]) { landing |= !c->stage && c->pin < serial; }
            if (!landing) { return nullptr; }
            std::this_thread::yield();
        }
    }

    void load(pool_slot *s, int key, urgency u) {
        drop(s);
        s->key = key;
        if (!s->stage) { slot_of_[key] = s; }
        const uint64_t bytes = pitch(class_of(key));
        const int pieces = (int)((bytes + POOL_PIECE - 1) / POOL_PIECE);
        s->pending.store(pieces, std::memory_order_relaxed);
        stats.bytes += bytes;
        {
            std::lock_guard<std::mutex> l(mutex_);
            auto &q = u == urgency::now ? urgent_ : ahead_;
            for (int i = 0; i < pieces; i++) {
                const uint64_t off = (uint64_t)i * POOL_PIECE;
                const place &p = at_[key];
                const uint64_t size = std::min<uint64_t>(POOL_PIECE, bytes - off);
                q.push_back({&s->pending, s->ptr + off, p.fd, p.offset + off, size, std::min(size, p.end - p.offset - off)});
            }
        }
        ready_.notify_all();
    }

    void pump() {
        while (!retiring_.empty() && (!retiring_.front().done || cudaEventQuery(retiring_.front().done) == cudaSuccess)) {
            pool_slot *s = retiring_.front().slot;
            free_[class_of(s->key)].push_back(s);
            retiring_.pop_front();
        }
        while (next_ < queue_.size()) {
            auto &f = free_[class_of(queue_[next_])];
            if (f.empty()) { return; }
            pool_slot *s = f.back();
            f.pop_back();
            load(s, queue_[next_++], urgency::ahead);
            staged_.push_back(s);
            stats.streamed++;
        }
    }

    void work() {
        for (;;) {
            pool_piece p;
            {
                std::unique_lock<std::mutex> l(mutex_);
                ready_.wait(l, [this] { return stop_ || !urgent_.empty() || !ahead_.empty(); });
                if (stop_) { return; }
                auto &q = urgent_.empty() ? ahead_ : urgent_;
                p = q.front();
                q.pop_front();
            }
            for (uint64_t done = 0; done < p.need;) {
                const ssize_t got = pread(p.fd, p.dst + done, p.bytes - done, (off_t)(p.offset + done));
                if (got <= 0) {
                    if (got < 0 && errno == EINTR) { continue; }
                    if (!failed_.exchange(true)) {
                        fprintf(stderr, "ds4: GLM-5.4 expert read failed: %s\n", got < 0 ? strerror(errno) : "short file");
                    }
                    break;
                }
                done += (uint64_t)got;
            }
            p.pending->fetch_sub(1, std::memory_order_release);
        }
    }
};

} // namespace glm54
