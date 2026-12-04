/* Model-free test for the hVQ calibration capture's layer selection. The
 * header is compiled into ds4_cuda.o after the Gemma-4 MoE definitions; this
 * test supplies the same constants and a stub for the one GPU read, so the
 * mask parser and its defaults are checked without a model or a device. */

#include <stdint.h>

#define G4_LAYERS 30u
#define G4_EMBED 2816u
#define G4_FF 704u
#define G4_EXPERTS 128u
#define G4_USED 8u

typedef struct { int unused; } ds4_gpu_tensor;

static int ds4_gpu_tensor_read(const ds4_gpu_tensor *t, uint64_t off,
        void *dst, uint64_t bytes) {
    (void)t;
    (void)off;
    (void)dst;
    (void)bytes;
    return 1;
}

#include "../ds4_gemma4_hvq_stats.cuh"

static int bit(uint32_t layer) {
    return (int)((g_hvq.layers_mask[layer / 32u] >> (layer % 32u)) & 1u);
}

static void clear(void) {
    memset(&g_hvq, 0, sizeof g_hvq);
    g_hvq.on = 1;
}

int main(void) {
    /* Absent list: every layer, the documented default. */
    clear();
    if (!ds4_hvq_parse_layers(NULL)) { return 1; }
    for (uint32_t l = 0; l < G4_LAYERS; l++) {
        if (!bit(l)) { return 2; }
    }

    /* A list selects only its layers. */
    clear();
    if (!ds4_hvq_parse_layers("0,2,29")) { return 3; }
    if (!bit(0) || !bit(2) || !bit(29) || bit(1) || bit(28)) { return 4; }

    /* Empty is the same every-layer default, not "none". */
    clear();
    if (!ds4_hvq_parse_layers("")) { return 5; }
    for (uint32_t l = 0; l < G4_LAYERS; l++) {
        if (!bit(l)) { return 6; }
    }

    /* A non-number is refused. */
    clear();
    if (ds4_hvq_parse_layers("0,x")) { return 7; }

    /* Out-of-range entries are ignored; in-range ones still apply. */
    clear();
    if (!ds4_hvq_parse_layers("30,1")) { return 8; }
    if (!bit(1) || bit(0) || bit(29)) { return 9; }

    return 0;
}
