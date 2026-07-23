#!/usr/bin/env python3
"""
Iteration v1 — o_proj abliteration transplant from a known-good FP8 abliterated model.

HISTORICAL / superseded by ../transplant_sra.py (the SRA λ=3.0 variant is what we serve).
Kept for the record: this is the first of five hand-built abliterated checkpoints.

Method (per layer 60..77):
    new_o_proj = our_bf16 + (abliterated_bf16 - base_fp8_dequant)
i.e. transplant the *delta* that the reference abliteration applied to o_proj onto our
hybrid's o_proj. Writes by in-place byte replacement of ONLY the o_proj tensor in a copy
of each affected shard. Every other tensor (incl. the NF3 routed experts) stays
byte-identical (unaffected shards are hard-linked, so the output costs ~no extra disk).

External inputs (NOT shipped — bring your own):
  BASE_HYBRID : our target checkpoint  (madeby561/GLM-5.2-MXFP8-NVFP4-NF3-Hybrid)
  BASE_FP8    : the original FP8 base   (to recover the abliteration delta by dequant)
  REF_ABLIT   : a known-good FP8 abliterated GLM-5.2 (source of the o_proj delta;
                we used Bahushruth/GLM-5.2-FP8-abliterated — norm-preserving o_proj)
  layer_map.json : {str(layer): {"our": shard, "base": shard, "ref": shard}}
                   derivable from each model's model.safetensors.index.json weight_map.

Edit the path constants below to your local layout, then run.
"""
import json, os, struct, shutil, hashlib
import torch
from safetensors import safe_open

BASE_HYBRID = './glm52-hybrid'                              # our hybrid (o_proj is BF16)
NEWDIR      = './glm52-hybrid-abliterated-v1-oproj60-77'    # output
BASE_FP8    = './base'                                      # original FP8 base
REF_ABLIT   = './ref-abliterated'                           # e.g. Bahushruth FP8 abliterated
G = 128                                                     # FP8 dequant group size

layer_map = json.load(open('./layer_map.json'))

def dequant(w_fp8, scale):
    gr, gc = w_fp8.shape[0] // G, w_fp8.shape[1] // G
    return (w_fp8.view(gr, G, gc, G).to(torch.float32) * scale.view(gr, 1, gc, 1).to(torch.float32)).reshape(w_fp8.shape)

def load(path, key, scale_key=None):
    with safe_open(path, framework='pt') as f:
        keys = set(f.keys())
        w = f.get_tensor(key)
        s = f.get_tensor(scale_key) if (scale_key and scale_key in keys) else None
    return w, s

def bf16_bytes(t):
    return t.contiguous().view(torch.uint16).numpy().tobytes()

def patch_tensor_inplace(path, key, new_tensor):
    with open(path, 'r+b') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
        start, end = header[key]['data_offsets']
        b = bf16_bytes(new_tensor)
        assert len(b) == end - start, f"size mismatch {len(b)} vs {end-start}"
        f.seek(8 + n + start)
        f.write(b)

# 1. Build NEWDIR: hard-link every regular file from BASE_HYBRID (same fs -> works in bind mount).
os.makedirs(NEWDIR, exist_ok=True)
for fn in os.listdir(BASE_HYBRID):
    src = os.path.join(BASE_HYBRID, fn)
    if not os.path.isfile(src):
        continue  # skip .cache dir etc.
    dst = os.path.join(NEWDIR, fn)
    if os.path.lexists(dst):
        os.unlink(dst)
    os.link(src, dst)  # hard link: shares inode, path-independent

patch_shards = sorted({v['our'] for v in layer_map.values()})
# 2. For each patch-shard: turn hard link into an independent copy.
for sh in patch_shards:
    dst = os.path.join(NEWDIR, sh)
    tmp = dst + '.origtmp'
    shutil.copy2(dst, tmp)   # fresh inode
    os.unlink(dst)
    os.rename(tmp, dst)

# 3. Compute + apply delta per layer, with read-back verification.
results = []
for L in sorted(layer_map, key=int):
    op = f'model.layers.{L}.self_attn.o_proj.weight'
    sc = f'model.layers.{L}.self_attn.o_proj.weight_scale_inv'
    m = layer_map[str(L)]
    ow, _ = load(os.path.join(BASE_HYBRID, m['our']), op)
    fw, fs = load(os.path.join(BASE_FP8, m['base']), op, sc)
    bw, _ = load(os.path.join(REF_ABLIT, m['ref']), op)
    assert str(bw.dtype) == 'torch.bfloat16', f"L{L} ref not bf16: {bw.dtype}"
    base_bf = dequant(fw, fs)
    delta = bw.to(torch.float32) - base_bf
    new_op = (ow.to(torch.float32) + delta).to(torch.bfloat16)
    dnorm = float(torch.linalg.norm(delta)); bnorm = float(torch.linalg.norm(base_bf))
    shard_dst = os.path.join(NEWDIR, m['our'])
    patch_tensor_inplace(shard_dst, op, new_op)
    # verify read-back
    rb, _ = load(shard_dst, op)
    maxerr = float((rb.to(torch.float32) - new_op.to(torch.float32)).abs().max())
    results.append((L, dnorm / bnorm, maxerr))
    print(f"L{L}: ||delta||/||base||={dnorm/bnorm:.6f}  readback_maxerr={maxerr:.2e}")

# 4. Verification summary.
print("\nVerification summary:")
print(f"  patched layers: {len(results)}")
print(f"  all readback maxerr < 1e-6: {all(r[2] < 1e-6 for r in results)}")
print(f"  NEWDIR at {NEWDIR}")
print(f"  NEWDIR file count: {len(os.listdir(NEWDIR))}")
print(f"\nServe: MODEL_DIR={NEWDIR} docker compose up -d")
