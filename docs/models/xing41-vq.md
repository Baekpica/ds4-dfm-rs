# Xing4.1-Preview R13+8 hVQ

The single-CUDA reference path opens a named `xing41_vq` release directory and runs the 45-layer target one position at a time. The checkpoint has a 1,048,576-position limit. Context capacity, throughput and peak memory on GB10 still require measurements.

## Checkpoint contract

The host pins the source revision, config, tokenizer and template. It verifies the local part lengths and SHA-256 digests against `release.json`. The config declares `DeepseekV32ForCausalLM`, 4,096 hidden units, 128 MLA heads, a 1,536-wide query adapter and a 512-wide latent. Each decoder layer has a 64-head, 128-dimensional DSA indexer selecting up to 2,048 positions. Three dense layers precede 42 MoE layers. Each MoE layer uses eight of 256 routed experts and one shared expert. YaRN scales the original 32,768 positions by 32 with `rope_theta=100000`. [Pinned source config](https://huggingface.co/XingChen-AGI/Xing4.1-Preview/blob/0b056837dd19d4348e8d71395b340e7af0236382/config.json)

The official Python helper specifies interleaved trunk RoPE, RMS epsilon `1e-6` at the two low-rank adapters and `1e-5` at the decoder norms. Its router ranks corrected sigmoid scores and weights the selected experts with their original scores, normalizes and applies the factor 2.5. The helper implements dense attention. The checkpoint supplies the extra per-layer indexer tensors and the separate predictor block at layer 45. The runtime catalog follows the source tensor names and dimensions. [Official modeling code](https://huggingface.co/XingChen-AGI/Xing4.1-Preview/blob/0b056837dd19d4348e8d71395b340e7af0236382/modeling_deepseek.py) · [Checkpoint weight map](https://huggingface.co/XingChen-AGI/Xing4.1-Preview/blob/0b056837dd19d4348e8d71395b340e7af0236382/model.safetensors.index.json)

The Rust inventory maps the Q8_0/source-precision body, layers 03–44 and the BF16 input embedding. A full artifact probe or the opt-in MTP diagnostic inserts the MTP body and layer 45 before the embedding, yielding 46 parts and 67,009 stored tensors. Each expert projection has one GVQ1 13-bit stage, one GVR8 residual stage, eight-wide E4M3FN codewords and a per-output-row gain. The two layer-local codebooks resolve by name, ID and digest. The default body contains a separate Q8_0 output head.

## Exercise the port on Spark

Download the [quantized release](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-GGUF) at one revision and set `XING41_VQ_MODEL` to its directory. The explicit `--ctx` keeps the smoke test small. Capturing logits also permits comparison to the released teacher and hVQ reference outputs at matching token positions.

```sh
make CUDA_ARCH=sm_121 ds4
cargo test -p ds4-core --lib xing41_vq::
XING41_VQ_MODEL="$XING41_VQ_MODEL" cargo test -p ds4-core --lib \
    xing41_vq::tests::all_release_parts_bind -- --ignored --exact
./ds4 --cuda -m "$XING41_VQ_MODEL" --ctx 256 --mtp-draft 1 \
    --temp 0 -n 1 -p 'Write the number three.'
```

The serial route uses a resident 132-byte index key per layer and token and a 656-byte latent row. Up to 196,608 latent rows per layer stay hot. With a larger configured context, set `DS4_KV_OFFLOAD_DIR` to an NVMe directory with space for `45 × context × 656` bytes. The target reads BF16 input embedding rows from their own part. The host memory quote includes a provisional 3 GiB workspace allowance. Banks, prefix reuse, disk snapshots and speculative execution have no qualified serving lane in this port.

With `DS4_XING41_VERIFY_MTP=1`, the native session keeps the predictor cache and logits for teacher-forced comparisons. After committing token `t > 0`, its most recent predictor logits use that token’s embedding and the target final-normalized hidden state at `t − 1`. They predict token `t + 1`. Compare them with the MTP oracle recorded at target position `t − 1`. The diagnostic adds one cache layer and the two predictor weight parts. Contexts above the hot-row limit reserve `46 × context × 656` bytes on NVMe. Generation still uses target logits and draft width one. Build `make CUDA_ARCH=sm_121 tests/xing41_mtp_logits` and pass the release directory, a JSON array of token IDs and a new output directory to compare both vocabulary rows.
