#ifndef DS4_GEMMA4_HVQ_H
#define DS4_GEMMA4_HVQ_H

#include <stdint.h>

#include "ds4_gpu.h"
#include "ds4_glmvq.h"

/* Repoint the drafter's linear GVQ plan at a device-resident copy of its map.
 * Defined in ds4_gemma4_hvq.cuh (CUDA); the shared GVQ unit is unchanged. */
#ifdef __cplusplus
extern "C" {
#endif
int ds4_gemma4_hvq_promote_linear(ds4_gvq_model *model,
        const ds4_gpu_tensor *base, uint64_t size);
#ifdef __cplusplus
}
#endif

#endif /* DS4_GEMMA4_HVQ_H */
