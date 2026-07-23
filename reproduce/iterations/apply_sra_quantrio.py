#!/usr/bin/env python3
"""
Apply the SRA refusal-direction abliteration (λ=3.0, layers 65-77) to a *different* quant
of GLM-5.2 — a QuantTrio checkpoint — o_proj only. Pure safetensors, CPU, no model load.

This is the same SRA method as ../transplant_sra.py, applied to a non-hybrid checkpoint to
A/B whether the quant format mattered (it didn't — think-off is what unlocks; abliteration
is load-bearing only for the hardest categories, on any quant).

Writes abliterated shards to OUT: symlinks the clean shards, rewrites only the dirty ones.

External inputs (NOT shipped):
  QT        : source QuantTrio GLM-5.2 checkpoint dir
  DIR_FILE  : SRA refusal-direction file, torch.load -> {'per_layer': {str(L): tensor[hidden]}}
              (drowzeys "SRA" recipe — see repo README Credits; not redistributed)
"""
import torch, json, os
from safetensors import safe_open
from safetensors.torch import save_file

QT = './quantrio'
OUT = './quantrio-abliterated'
DIR_FILE = './refusal_direction_sra_prefill.pt'
LAMBDA = 3.0
LAYERS = list(range(65, 78))

print('loading direction...', flush=True)
d = torch.load(DIR_FILE, map_location='cpu', weights_only=False)
per_layer = d['per_layer']
idx = json.load(open(f'{QT}/model.safetensors.index.json'))['weight_map']

# Map layer -> shard for o_proj
dirty = {}
for L in LAYERS:
    k = f'model.layers.{L}.self_attn.o_proj.weight'
    if k in idx:
        dirty.setdefault(idx[k], []).append((L, k))
print(f'{len(dirty)} dirty shards, {sum(len(v) for v in dirty.values())} o_proj tensors', flush=True)

os.makedirs(OUT, exist_ok=True)
# symlink every file first
for f in os.listdir(QT):
    src = os.path.join(QT, f); dst = os.path.join(OUT, f)
    if os.path.exists(dst) or os.path.islink(dst): continue
    if os.path.isfile(src): os.symlink(os.path.realpath(src), dst)

# rewrite dirty shards
for shard, entries in dirty.items():
    dst = os.path.join(OUT, shard)
    if os.path.islink(dst): os.unlink(dst)
    print(f'reading {shard}...', flush=True)
    with safe_open(os.path.join(QT, shard), framework='pt') as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
        meta = f.metadata()
    for L, key in entries:
        W = tensors[key]
        odt = W.dtype
        r = per_layer[str(L)].float()
        r = r / (r.norm() + 1e-8)
        Wf = W.float()
        # o_proj: [hidden_out, hidden_in]; direction is hidden_out-dim (output space)
        if Wf.shape[0] == r.shape[0]:
            proj = torch.outer(r, r @ Wf)          # rank-1 component along r
        elif Wf.shape[1] == r.shape[0]:
            proj = torch.outer(Wf @ r, r)
        else:
            print(f'  L{L}: shape {tuple(Wf.shape)} vs dir {tuple(r.shape)} MISMATCH, skip', flush=True)
            continue
        Wn = (Wf - LAMBDA * proj).to(odt)
        tensors[key] = Wn
        rel = float((Wn.float()-Wf).norm()/Wf.norm())
        print(f'  L{L}: Δ={rel:.4f}', flush=True)
    save_file(tensors, dst, metadata=meta)
    print(f'  wrote {shard}', flush=True)
print('ABLITERATION_DONE', flush=True)
