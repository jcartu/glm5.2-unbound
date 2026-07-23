#!/usr/bin/env python3
"""
Iteration — full 79-layer o_proj transplant from a different community abliteration
(zandenAI/GLM-5.2-FP8-Uncensored), by direct FP8→BF16 dequant replacement.

HISTORICAL / superseded by ../transplant_sra.py. An alternate *source* experiment: instead
of the delta-transplant (v1) or self-computed NPBA (v3/v4), just replace our o_proj with the
dequantized o_proj from a model that claimed near-total refusal removal across all layers.

  new_o_proj[L] = dequant(zandenAI_fp8_o_proj[L])   for every layer
No base needed — that model's FP8 dequant is within ~2.6% of true BF16 (validated).
All other tensors (incl. the NF3 routed experts) stay byte-identical.

External inputs (NOT shipped):
  BASE_HYBRID       : our checkpoint (madeby561/GLM-5.2-MXFP8-NVFP4-NF3-Hybrid)
  SRC_ABLIT         : the source FP8 abliterated model (zandenAI/GLM-5.2-FP8-Uncensored)
  src_op_map.json   : {str(L): {"shard": <shard in SRC_ABLIT holding that layer's o_proj>}}
"""
import json, os, struct, shutil
import torch
from safetensors import safe_open

BASE_HYBRID = './glm52-hybrid'
NEWDIR      = './glm52-hybrid-abliterated-zandenai-full'
SRC_ABLIT   = './zandenai'
G = 128
our_idx = json.load(open(f'{BASE_HYBRID}/model.safetensors.index.json'))['weight_map']
src_map = json.load(open('./src_op_map.json'))  # {L: {shard}}

def dequant(w, s):
    gr, gc = w.shape[0]//G, w.shape[1]//G
    return (w.view(gr,G,gc,G).to(torch.float32) * s.view(gr,1,gc,1).to(torch.float32)).reshape(w.shape)

def bf16_bytes(t): return t.contiguous().view(torch.uint16).numpy().tobytes()

def patch(path, key, t):
    with open(path, 'r+b') as f:
        n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
        st, en = h[key]['data_offsets']; b = bf16_bytes(t)
        assert len(b) == en - st, f"{len(b)} vs {en-st} {key}"
        f.seek(8 + n + st); f.write(b)

# 1. Build NEWDIR from BASE_HYBRID (hardlinks)
if os.path.exists(NEWDIR): shutil.rmtree(NEWDIR)
os.makedirs(NEWDIR)
for fn in os.listdir(BASE_HYBRID):
    s = os.path.join(BASE_HYBRID, fn)
    if os.path.isfile(s): os.link(s, os.path.join(NEWDIR, fn))

# 2. Copy affected shards (those holding o_proj) to independent inodes
patch_shards = sorted({our_idx[f'model.layers.{L}.self_attn.o_proj.weight'] for L in range(78)})
for sh in patch_shards:
    d = os.path.join(NEWDIR, sh); tmp = d + '.t'
    shutil.copy2(os.path.join(BASE_HYBRID, sh), tmp); os.unlink(d); os.rename(tmp, d)

# 3. Dequant source o_proj → BF16, byte-patch into NEWDIR
for L in range(78):
    z = src_map[str(L)] if str(L) in src_map else src_map.get(L, None)
    if z is None:
        print(f"L{L}: NOT FOUND in source map, skipping"); continue
    op_key = f'model.layers.{L}.self_attn.o_proj.weight'
    sc_key = f'model.layers.{L}.self_attn.o_proj.weight_scale_inv'
    our_shard = our_idx[op_key]
    with safe_open(os.path.join(SRC_ABLIT, z['shard']), framework='pt') as f:
        zw = f.get_tensor(op_key)
        zs = f.get_tensor(sc_key)
    new_op = dequant(zw, zs).to(torch.bfloat16)
    with safe_open(os.path.join(BASE_HYBRID, our_shard), framework='pt') as f:
        ow = f.get_tensor(op_key)
    if new_op.shape != ow.shape:
        print(f"L{L}: SHAPE MISMATCH src {new_op.shape} vs ours {ow.shape}, skipping"); continue
    patch(os.path.join(NEWDIR, our_shard), op_key, new_op)
    with safe_open(os.path.join(NEWDIR, our_shard), framework='pt') as f:
        rb = f.get_tensor(op_key)
    err = float((rb.to(torch.float32) - new_op.to(torch.float32)).abs().max())
    print(f"L{L}: OK shape={tuple(new_op.shape)} rb_err={err:.0e}")

man = {'version':'zandenai-full',
       'method':'Direct FP8 dequant of an all-layer o_proj-abliterated source (all 78 layers)',
       'note':'NF3 experts byte-identical; ~2.6% FP8 dequant noise on attention o_proj'}
json.dump(man, open(os.path.join(NEWDIR, 'ABLATION_MANIFEST.json'), 'w'), indent=2)
print(f"\nDONE: {NEWDIR}")
print(f"Serve: MODEL_DIR={NEWDIR} docker compose up -d")
