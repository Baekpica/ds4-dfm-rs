# Guarding model jobs on a unified-memory host

Run resident owners and their workers through `tools/host_memory_guard.py`.
Separate fixed limits can overcommit one host: an owner allowed 108 GiB and
a worker allowed 24 GiB exceed the 121.6 GiB installed on this GB10.

The guard reads host `MemAvailable` before launch and limits the new job to
the smaller of the requested ceiling and available memory minus a 12 GiB
reserve. It installs `MemoryMax`, `MemoryHigh`, `MemorySwapMax=0`, and an OOM
preference of 800 in a unique user systemd scope. The watchdog stays outside
that scope. Launch the worker only after the owner is ready and stable.

```sh
python3 tools/host_memory_guard.py \
  --max-gib 24 --high-gib 21 --reserve-gib 12 \
  --log scratch/bench.memory.jsonl -- ./ds4-bench <benchmark arguments>
```

For a persistent owner, use its measured ceiling, `--reserve-gib 12
--trip-gib 8 --timeout 0`; keep the worker's default 12 GiB trip floor.
Both retain the same admission reserve. Different trip floors let the
worker release memory before the stable owner's emergency watchdog acts.
If memory drops below both floors, or severe pressure persists, both jobs
can be stopped. Two watchers using the same floor have no shutdown priority.

The default job deadline is 1,800 seconds. The guard samples the whole host
every 100 ms, including memory that the CUDA driver may not charge to the
scope. It refuses launch at memory PSI full stalls of 20% or higher.
During execution, it sends SIGTERM when the trip floor is crossed or PSI full
stalls reach 20%, then SIGKILL after one second. CUDA allocation/reclaim can
stall with substantial `MemAvailable`; the PSI trigger is independent of
the available-memory floor. `--psi-full-limit PERCENT` changes this threshold
for both launch and execution. Use `--psi-full-limit 0` to record PSI without
refusing or stopping a reclaim-heavy model load. The memory floor, cgroup
limits, deadline and cleanup still apply; system-level OOM policies are separate.

For a dedicated resident-model run with a 2 GiB host reserve:

```sh
python3 tools/host_memory_guard.py \
  --max-gib 128 --high-gib 128 --reserve-gib 2 --trip-gib 2 \
  --psi-full-limit 0 --timeout 0 \
  --log scratch/resident.memory.jsonl -- ./ds4-server <server arguments>
```

The effective ceiling remains available memory minus 2 GiB, capped at the
requested maximum; `MemoryHigh` starts reclaim up to 1 GiB below that ceiling.
The watchdog stops the scope when host `MemAvailable` drops below 2 GiB.

Only that job's scope is targeted, including profiler descendants that
create a separate process session. A filesystem cgroup kill is the fallback
if the user service manager does not respond. It never directly kills a
separate owner's scope. If `cgroup.kill` is missing or cannot be written,
it scans `cgroup.procs` and signals pidfds after verifying scope membership.
Exit 75 means the job was refused or interrupted by
the guard; do not use its partial benchmark outputs.

## Fragmented free memory

The driver backs device memory with 2 MiB pages. After days of uptime free
memory splinters: with every cache dropped, 119.2 GiB were free and 110.0
GiB of them in blocks of 2 MiB or more, and four loads of a ~108 GiB model
ended at PSI full 40% (exit 75) while `MemAvailable` still read gigabytes.
Before a load that nearly fills the host, sum `/proc/buddyinfo` from order
9 up:

```sh
awk '/Normal/ {b = 0; for (o = 9; o <= 13; o++) b += $(5 + o) * 4096 * 2 ^ o;
     printf "%.1f GiB in 2 MiB blocks\n", b / 2 ^ 30}' /proc/buddyinfo
```

A short process that pins device memory (`cuMemCreate`) up to the stall
point and frees it makes the kernel compact; three passes with
`clear_cache` between them raised the total to 115.5 GiB with user rights
alone. A reboot does the same.

A load that fits can still leave too few blocks for the session. Ling-3.3 at
1M takes 108.9 GiB for the load and 4.9 GiB for the first requests. With 113.9
GiB or more in 2 MiB blocks at launch every first request ran at full speed;
one launch without that check answered two of them after 18 and 78 s instead of
0.3 and 5.7.

Timestamped JSONL samples and stop events are synced to disk. Stop the
campaign on any guard failure, inspect the log and remaining PIDs, then
reclaim page cache only after the affected processes have exited. A
userspace watchdog cannot guarantee recovery from a kernel or GPU-driver
lockup; this guard addresses memory admission and observed memory pressure.

During the 2026-09-07 Solar 64K campaign, a host freeze still required a
forced reboot while the guard was active. Its cause is unresolved. Treat
this script as an optional admission and cleanup aid, not a demonstrated
fix for that incident. See the [campaign closure](../evidence/campaigns/2026-09/solar-open2-optimization-2026-09-07.md#campaign-closure-and-limits).

`python3 tests/test_host_memory_guard.py` checks the installed cgroup limits,
owner-aware admission, launch refusal, escaped descendants, user-manager
failure and repeated termination signals using small processes. A two-guard
test verifies worker-first shutdown and the owner's lower emergency floor.
The tests do not deliberately exhaust host memory.
