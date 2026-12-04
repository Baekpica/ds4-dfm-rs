#ifndef DS4_GEMMA4_GRAPH_CUH
#define DS4_GEMMA4_GRAPH_CUH

/* cuda/gemma4_graph.cuh — Gemma-4's decode-step CUDA graph primitives.
 *
 * The family's counterpart of cuda/ds41_graph.cuh: start and stop a capture
 * over one whole decode step, instantiate it once per regime, replay it with
 * a single cudaGraphLaunch, destroy it with the regime. Host policy -- when
 * to capture, which regime a step belongs to, how a step is accounted -- lives
 * in ds4_gemma4_capture.inc, never here.
 *
 * Included at the end of ds4_gemma4_gpu.cuh, inside ds4_cuda.cu, so
 * ds4_capture_active, ds4_capture_set_stream, ds4_current_stream, cuda_ok
 * (ds4_cuda.cu:514-536, :2583) and ds4_glmvq_gpu.cuh's gvq_stream (:746) are
 * already in scope. ds4_cuda.cu is not edited: Gemma-4 owns its capture end to
 * end, the way DeepSeek V4.1 owns cuda/ds41_graph.cuh.
 *
 * Adaptations from ds41, each named:
 *
 *  - Stream. One dedicated stream created with default (blocking) flags, and
 *    ds4_current_stream() routed onto it for the capture. Blocking is
 *    load-bearing, not cosmetic: the legacy default stream implicitly
 *    synchronizes with every blocking stream in both directions, so eager
 *    stream-0 work (prefill chunks, the lazy logits readback, MTP publish,
 *    bank KV copies, payload save/restore) drains before a replay starts and
 *    a replay drains before the next eager read of g->logits. A nonblocking
 *    stream would lose that ordering and the next step could read
 *    pre-replay state; cuda/ds41_graph.cuh:11-35 states the same rule.
 *
 *  - No PDL edge rewrite. ds41 rewrites captured default edges into
 *    programmatic ones (cuda/ds41_graph.cuh:92-130) because its launch path
 *    does not carry the attribute. Gemma-4 launches decode kernels through
 *    glmvq_launch_kernel with cudaLaunchAttributeProgrammaticStreamSerialization
 *    already set (cuda/glm_vq.cuh:85-98, ds4_glmvq_gpu.cuh:529), and CUDA
 *    records that attribute on the captured node, so the programmatic edges
 *    exist without a rewrite. On sm_89 the attribute is not supported and the
 *    driver records an ordinary edge, which is the correct edge there. There
 *    is also no v41_pdl_is_ready registry to consult: it belongs to ds41's
 *    launch macros, not to this family.
 *
 *  - cuBLAS pre-bind. gvq_stream (ds4_glmvq_gpu.cuh:746-761) mutates the
 *    cuBLAS handle's stream and workspace the first time it sees a new
 *    stream. Those are host library calls and would void a capture, so the
 *    stream is bound before cudaStreamBeginCapture instead of during it.
 *
 *  - Routing is restored on EVERY exit (failed pre-bind, failed begin, voided
 *    capture, failed instantiate). A leaked routing would send later eager
 *    launches to the graph stream.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

#include "../ds4_gemma4_knobs.h"

/* One blocking stream, created on the first capture and kept for the process:
 * instantiated graphs replay on the stream they were captured on, so it must
 * outlive every regime. */
static cudaStream_t g_gemma4_graph_stream = (cudaStream_t)0;

/* Node dump for a capture diff (DS4_GEMMA4_GRAPH_NODE_DUMP=<prefix>): one line
 * per node -- sequence, kind, kernel name, launch geometry -- so a captured
 * step can be diffed against the eager launch sequence node by node. Debug
 * only: nothing is written unless the variable is set, and a capture happens
 * once per regime. cuda/ds41_graph.cuh:138-179 is the ds41 twin. */
static void g4_graph_node_dump(cudaGraph_t graph, const char *prefix) {
    static unsigned seq = 0;
    char path[512];
    snprintf(path, sizeof path, "%s.%u.txt", prefix, seq++);

    FILE *f = fopen(path, "w");
    if (!f) {
        return;
    }

    size_t nn = 0;
    if (cudaGraphGetNodes(graph, NULL, &nn) != cudaSuccess || nn == 0) {
        (void)cudaGetLastError();
        fclose(f);
        return;
    }

    cudaGraphNode_t *nodes = (cudaGraphNode_t *)malloc(nn * sizeof *nodes);
    if (!nodes || cudaGraphGetNodes(graph, nodes, &nn) != cudaSuccess) {
        (void)cudaGetLastError();
        free(nodes);
        fclose(f);
        return;
    }

    for (size_t i = 0; i < nn; i++) {
        cudaGraphNodeType t = cudaGraphNodeTypeEmpty;
        if (cudaGraphNodeGetType(nodes[i], &t) != cudaSuccess) {
            (void)cudaGetLastError();
        }

        if (t == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams kp;
            memset(&kp, 0, sizeof kp);
            const char *nm = "?";
            if (cudaGraphKernelNodeGetParams(nodes[i], &kp) == cudaSuccess) {
                (void)cudaFuncGetName(&nm, kp.func);
            } else {
                (void)cudaGetLastError();
            }
            fprintf(f, "%zu\tkernel\t%s\tg%ux%ux%u b%ux%ux%u s%u\n", i, nm,
                    kp.gridDim.x, kp.gridDim.y, kp.gridDim.z,
                    kp.blockDim.x, kp.blockDim.y, kp.blockDim.z, kp.sharedMemBytes);
        } else if (t == cudaGraphNodeTypeMemcpy) {
            cudaMemcpy3DParms mp;
            memset(&mp, 0, sizeof mp);
            unsigned long long bytes = 0;
            if (cudaGraphMemcpyNodeGetParams(nodes[i], &mp) == cudaSuccess) {
                bytes = (unsigned long long)mp.extent.width * (mp.extent.height ? mp.extent.height : 1u) *
                        (mp.extent.depth ? mp.extent.depth : 1u);
            } else {
                (void)cudaGetLastError();
            }
            fprintf(f, "%zu\tmemcpy\t%llu\n", i, bytes);
        } else if (t == cudaGraphNodeTypeMemset) {
            fprintf(f, "%zu\tmemset\n", i);
        } else if (t == cudaGraphNodeTypeHost) {
            fprintf(f, "%zu\thost\n", i);
        } else if (t == cudaGraphNodeTypeGraph) {
            fprintf(f, "%zu\tsubgraph\n", i);
        } else {
            fprintf(f, "%zu\tother%d\n", i, (int)t);
        }
    }

    free(nodes);
    fclose(f);
}

/* Start capturing one decode step on the dedicated stream and route
 * ds4_current_stream() onto it. Returns 1 when the capture is open, 0 when it
 * is unavailable (kill switch, nested capture, busy stream, create or begin
 * failure); the caller then runs the step by direct dispatch.
 *
 * `gvq` may be NULL. When it is given, its cuBLAS stream is bound before the
 * capture opens (see the header comment). */
extern "C" int ds4_gpu_g4_graph_capture_begin(ds4_gvq_ctx *gvq) {
    /* The kill switch is checked here, not only in the orchestration: a switch
     * the caller can forget is not a kill switch. */
    if (ds4_gemma4_knob_no_graph()) {
        return 0;
    }

    if (!g_gemma4_graph_stream && cudaStreamCreate(&g_gemma4_graph_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "ds4: [gemma4-graph] capture stream create failed\n");
        return 0;
    }

    /* Never nest: the thread-local routing is shared with every other capture
     * in this translation unit, so a second capture would steal the first
     * one's stream. */
    if (ds4_capture_active()) {
        return 0;
    }

    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(g_gemma4_graph_stream, &cs) != cudaSuccess ||
        cs != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return 0;
    }

    /* Bind cuBLAS first: the call needs the routing to already name the graph
     * stream, but it must not happen inside the capture. */
    ds4_capture_set_stream(g_gemma4_graph_stream);
    if (gvq && !gvq_stream(gvq)) {
        ds4_capture_set_stream((cudaStream_t)0);
        fprintf(stderr, "ds4: [gemma4-graph] cuBLAS stream pre-bind failed\n");
        return 0;
    }

    /* ThreadLocal: a synchronous call from this thread voids the capture and
     * capture_end reports NULL, which is the safety net -- the caller falls
     * back to direct dispatch instead of replaying a graph that silently lost
     * a step. */
    if (cudaStreamBeginCapture(g_gemma4_graph_stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        fprintf(stderr, "ds4: [gemma4-graph] capture begin failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        ds4_capture_set_stream((cudaStream_t)0);
        return 0;
    }

    return 1;
}

/* Close the capture, instantiate it, and hand the executable back. Returns
 * NULL when the capture was voided or instantiation failed; the caller must
 * then run that step by direct dispatch. The routing is restored on every
 * path, first thing. */
extern "C" void *ds4_gpu_g4_graph_capture_end(void) {
    ds4_capture_set_stream((cudaStream_t)0);

    if (!g_gemma4_graph_stream) {
        return NULL;
    }

    cudaGraph_t graph = NULL;
    const cudaError_t e = cudaStreamEndCapture(g_gemma4_graph_stream, &graph);
    if (e != cudaSuccess || !graph) {
        /* A voided capture reports the call that broke it, which is the only
         * record of why: the restriction list is not queryable after the
         * fact. */
        fprintf(stderr, "ds4: [gemma4-graph] capture voided: %s\n", cudaGetErrorString(e));
        (void)cudaGetLastError();
        if (graph) {
            (void)cudaGraphDestroy(graph);
        }
        return NULL;
    }

    size_t n_nodes = 0;
    (void)cudaGraphGetNodes(graph, NULL, &n_nodes);

    const char *dump = getenv("DS4_GEMMA4_GRAPH_NODE_DUMP");
    if (dump && *dump) {
        g4_graph_node_dump(graph, dump);
    }

    cudaGraphExec_t exec = NULL;
    const cudaError_t ei = cudaGraphInstantiate(&exec, graph, 0);
    (void)cudaGraphDestroy(graph);
    if (ei != cudaSuccess || !exec) {
        fprintf(stderr, "ds4: [gemma4-graph] instantiate failed (%zu nodes): %s\n",
                n_nodes, cudaGetErrorString(ei));
        (void)cudaGetLastError();
        return NULL;
    }

    fprintf(stderr, "ds4: [gemma4-graph] decode step captured: %zu nodes\n", n_nodes);
    return (void *)exec;
}

/* Replay one instantiated step on the capture stream. */
extern "C" int ds4_gpu_g4_graph_launch(void *exec) {
    if (!exec) {
        return 0;
    }
    return cuda_ok(cudaGraphLaunch((cudaGraphExec_t)exec, g_gemma4_graph_stream), "gemma4 graph launch");
}

/* Drain the capture stream. Every read of a graph's product (the 4-byte argmax
 * landing, the full logits vector, a route table) happens after this returns. */
extern "C" void ds4_gpu_g4_graph_sync(void) {
    if (!g_gemma4_graph_stream) {
        return;
    }
    (void)cuda_ok(cudaStreamSynchronize(g_gemma4_graph_stream), "gemma4 graph sync");
}

/* The stream's capture status, for a diagnostic when a capture has already
 * been invalidated: cudaStreamCaptureStatusInvalidated means an unsupported
 * call was recorded and the graph was dropped. */
extern "C" int ds4_gpu_g4_graph_capture_status(void) {
    if (!g_gemma4_graph_stream) {
        return (int)cudaStreamCaptureStatusNone;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(g_gemma4_graph_stream, &cs) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return (int)cs;
}

extern "C" void ds4_gpu_g4_graph_free(void *exec) {
    if (exec) {
        (void)cudaGraphExecDestroy((cudaGraphExec_t)exec);
    }
}

#endif
