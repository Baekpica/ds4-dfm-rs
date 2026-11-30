# NVFP4 key and value caches

## Applicability and state

Price the packed codes and their scales across all full layers. K2-Horizon hVQ has 61 layers, 48 query heads, eight KV heads and 128 dimensions. Its NVFP4 K/V uses 70,272 bytes per token, or 34.31 GiB per 524,288-token bank. K is quantized after RoPE.

## Prefill and decode

K2's prefill tile alternates decoding and consumption between two groups of head warps. Decode tiles share each KV head across six query heads and merge split partials. Inkling-2 also uses NVFP4 full-layer cache pages and can tier cold blocks to SSD.

## Validated and rejected techniques

On K2, ping-pong prefill raised 32K attention throughput from 62.3 to 81.0 TFLOPS and cold prefill from 770.4–772.3 to 826.5–827.2 tok/s. The campaign declined F16 attention operands because the query had no F16 range guarantee. Compressing the stored K/V does not establish a safe narrower query type.

## Numerical constraints and performance bound

E2M1 values multiplied by their E4M3 block scale fit exactly in BF16. KV quantization, softmax arithmetic and accumulation order remain separate error sources. K2's 32K prefill frontier KL was 0.044 vs 0.031 for its chunk change. Held-out mean NLL moved +0.0007 (SE 0.0018). Its 64K decode tile reached 224 GB/s against about 240 GB/s sustainable streaming.

## Implementation and evidence

[K2 attention](../../../cuda/k2h_attn.cuh) · [Kernel gate](../../../tests/test_k2h_attn.cu) · [K2 layout](../../models/k2h-vq.md) · [Matched campaign](../../evidence/campaigns/2026-11/k2h-vq-optimization-2026-11-25.md) · [Inkling-2 tiered layout](../../models/inkling2-vq.md)
