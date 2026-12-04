/* Gemma-4 hVQ drafter promotion, kept in a Gemma-owned header so the shared
 * GVQ unit is not changed. Included after ds4_glmvq_gpu.cuh, whose plan
 * struct and span helper are in scope; the host declaration is in
 * ds4_gemma4_hvq.h, which must not be included here because ds4_gpu.h is
 * not re-entrant in the CUDA translation unit. */
#ifndef DS4_GEMMA4_HVQ_CUH
#define DS4_GEMMA4_HVQ_CUH

extern "C" int ds4_gemma4_hvq_promote_linear(ds4_gvq_model *model,
        const ds4_gpu_tensor *base, uint64_t size) {
    if (!model || !model->device || !base || !base->ptr || base->bytes < size) { return 0; }
    for (size_t i = 0; i < model->records.size(); i++) {
        const ds4_gvq_record &r = model->records[i];
        if (r.scale != DS4_GVQ_NO_LINK || r.book != DS4_GVQ_NO_LINK ||
            r.res != DS4_GVQ_NO_LINK || !gvq_span(r.offset, r.bytes, size)) {
            return 0;
        }
    }
    /* Data pointers first: a linked pointer would need its own rebase, which
     * this linear entry point deliberately refuses. */
    for (size_t i = 0; i < model->records.size(); i++) {
        const ds4_gvq_record &r = model->records[i];
        model->source[i].data = (const uint8_t *)base->ptr + r.offset;
    }
    const uint64_t bytes = (uint64_t)model->source.size() * sizeof(glmvq_source);
    return ds4_gpu_tensor_write(model->device, 0, model->source.data(), bytes) ? 1 : 0;
}

#endif /* DS4_GEMMA4_HVQ_CUH */
