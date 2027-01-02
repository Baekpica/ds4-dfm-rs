#!/usr/bin/env python3
"""Convert Dyluhn/Agnes-3.1-Pro-DFlash2 (BF16 safetensors) into the GGUF the
Agnes engine drafts with.

  agnes_dflash2.py SRC_DIR OUT.gguf --revision SHA

Values as beam_dflash2.py writes them: matrices Q8_0, norms and convolution
base kernels F32, selector codebooks BF16. The K and V projections of all
layers, which read the same context rows, become one matrix, kv.weight: of
layer 0 K, then V, then those of layer 1. fc.weight stays whole."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from beam_dflash2 import (ALIGN, BF16, F32, F32_META, Q8_0, QK, STRING, U32, align, bf16_to_f32,
                          meta_value, q8_0, quantized, safetensors, string)

ARCH = 'agnes_dflash2'
SOURCE = 'Dyluhn/Agnes-3.1-Pro-DFlash2'
BASE = 'incoai/Qwen3.8-Flash-Next-DFlash2'


def metadata(cfg, revision, digest):
    df = cfg['dflash_config']
    ours = {
        'block_count': (U32, cfg['num_hidden_layers']),
        'embedding_length': (U32, cfg['hidden_size']),
        'feed_forward_length': (U32, cfg['intermediate_size']),
        'attention.head_count': (U32, cfg['num_attention_heads']),
        'attention.head_count_kv': (U32, cfg['num_key_value_heads']),
        'attention.key_length': (U32, cfg['head_dim']),
        'attention.sliding_window': (U32, cfg['sliding_window']),
        'attention.layer_norm_rms_epsilon': (F32_META, cfg['rms_norm_eps']),
        'rope.freq_base': (F32_META, float(cfg['rope_parameters']['rope_theta'])),
        'vocab_size': (U32, cfg['vocab_size']),
        'target_layers': (STRING, ','.join(str(i) for i in df['target_layer_ids'])),
    }
    ours |= {k: (U32, df[k]) for k in ('block_size', 'mask_token_id', 'conv_kernel_size', 'conv_group_size',
                                       'selector_rank', 'selector_top_k', 'stream_mean')}
    return {
        'general.architecture': (STRING, ARCH),
        'general.name': (STRING, 'Agnes-3.1-Pro-DFlash2'),
        'general.license': (STRING, 'apache-2.0'),
        'general.source.repo': (STRING, SOURCE),
        'general.source.revision': (STRING, revision),
        'general.source.sha256': (STRING, digest),
        'general.base_model.0.repo': (STRING, BASE),
        'general.alignment': (U32, ALIGN),
    } | {f'{ARCH}.{k}': v for k, v in ours.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--revision', required=True)
    a = p.parse_args()
    cfg = json.loads((a.src / 'config.json').read_text())
    st = a.src / 'model.safetensors'
    with st.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    base, head = safetensors(st)
    assert all(t['dtype'] == 'BF16' for t in head.values())

    # A tensor of the file is the rows of one or more of the source's.
    parts = {name: [name] for name in head}
    parts['kv.weight'] = [f'layers.{il}.self_attn.{k}_proj.weight' for il in range(cfg['num_hidden_layers']) for k in 'kv']
    for name in parts['kv.weight']:
        del parts[name]
    entries, offset = [], 0
    for name in sorted(parts):
        shapes = [head[n]['shape'] for n in parts[name]]
        shape = [sum(s[0] for s in shapes)] + shapes[0][1:]
        typ = Q8_0 if quantized(name, shape) else BF16 if name.endswith('_codebook') else F32
        count = int(np.prod(shape))
        size = count // QK * 34 if typ == Q8_0 else count * (2 if typ == BF16 else 4)
        entries.append((name, shape, typ, offset, size))
        offset = align(offset + size)

    meta = metadata(cfg, a.revision, digest)
    out = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, len(entries), len(meta)))
    for key, (typ, val) in meta.items():
        out += string(key) + struct.pack('<I', typ) + meta_value(typ, val)
    for name, shape, typ, at, _ in entries:
        out += string(name) + struct.pack(f'<I{len(shape)}QIQ', len(shape), *reversed(shape), typ, at)
    out += bytes(align(len(out)) - len(out))
    with st.open('rb') as src, a.out.open('wb') as dst:
        dst.write(out)
        for name, shape, typ, _, size in entries:
            data = b''
            for part in parts[name]:
                begin, end = head[part]['data_offsets']
                src.seek(base + begin)
                raw = src.read(end - begin)
                if typ == Q8_0:
                    raw = q8_0(bf16_to_f32(raw, head[part]['shape']))
                elif typ == F32:
                    raw = bf16_to_f32(raw, (-1,)).tobytes()
                data += raw
            assert len(data) == size, name
            dst.write(data + bytes(align(size) - size))
    print(json.dumps({'out': str(a.out), 'tensors': len(entries), 'bytes': a.out.stat().st_size, 'source_sha256': digest}))


if __name__ == '__main__':
    main()
