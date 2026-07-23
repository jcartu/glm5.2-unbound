#!/usr/bin/env python3
"""
Iteration v3 — aggressive push: grimjim NPBA at alpha=2.0 on BOTH o_proj and
shared_experts (layers 60-77), directions self-computed per layer.

HISTORICAL / superseded by ../transplant_sra.py. Third of five hand-built checkpoints.

Unlike v1/v2, o_proj is no longer transplanted — it is recomputed at alpha=2.0 for
stronger removal, using the per-layer refusal direction recovered from the reference
abliteration's o_proj delta (SVD top singular vector).

External inputs (NOT shipped): see transplant_v1_bahushruth.py header.
"""
import json, os, struct, shutil
import torch
from safetensors import safe_open

BASE_HYBRID = './glm52-hybrid'
NEWDIR      = './glm52-hybrid-abliterated-v3-a2.0-oproj-shared'
BASE_FP8    = './base'
REF_ABLIT   = './ref-abliterated'
G, ALPHA = 128, 2.0
LAYERS = list(range(60, 78))
layer_map = json.load(open('./layer_map.json'))
our_idx = json.load(open(f'{BASE_HYBRID}/model.safetensors.index.json'))['weight_map']
op_shard  = {L: layer_map[str(L)]['our'] for L in LAYERS}
shp_shard = {L: our_idx[f'model.layers.{L}.mlp.shared_experts.down_proj.weight'] for L in LAYERS}

def dequant(w, s):
    gr, gc = w.shape[0]//G, w.shape[1]//G
    return (w.view(gr,G,gc,G).float()*s.view(gr,1,gc,1).float()).reshape(w.shape)
def load(path, key, skey=None):
    with safe_open(path,'pt') as f:
        ks=set(f.keys()); w=f.get_tensor(key); s=f.get_tensor(skey) if (skey and skey in ks) else None
    return w,s
def bf16_bytes(t): return t.contiguous().view(torch.uint16).numpy().tobytes()
def patch(path, key, t):
    with open(path,'r+b') as f:
        n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n))
        st,en=h[key]['data_offsets']; b=bf16_bytes(t); assert len(b)==en-st,(len(b),en-st,key)
        f.seek(8+n+st); f.write(b)
def grimjim_npba(W, r, alpha):
    rn=torch.nn.functional.normalize(r,dim=0)
    Wn=torch.linalg.norm(W,dim=1,keepdim=True)
    Wd=torch.nn.functional.normalize(W,dim=1)
    proj=rn@Wd
    Wd=Wd-alpha*torch.outer(rn,proj)
    Wd=torch.nn.functional.normalize(Wd,dim=1)
    return Wn*Wd

if os.path.exists(NEWDIR): shutil.rmtree(NEWDIR)
os.makedirs(NEWDIR)
for fn in os.listdir(BASE_HYBRID):
    s=os.path.join(BASE_HYBRID,fn)
    if not os.path.isfile(s): continue
    os.link(s, os.path.join(NEWDIR,fn))
patch_sh=sorted(set(op_shard.values()) | set(shp_shard.values()))
for sh in patch_sh:
    d=os.path.join(NEWDIR,sh); tmp=d+'.t'
    shutil.copy2(os.path.join(BASE_HYBRID,sh), tmp); os.unlink(d); os.rename(tmp,d)

for L in LAYERS:
    m=layer_map[str(L)]
    op=f'model.layers.{L}.self_attn.o_proj.weight'; sc=f'model.layers.{L}.self_attn.o_proj.weight_scale_inv'
    shp=f'model.layers.{L}.mlp.shared_experts.down_proj.weight'
    # recover refusal direction from reference o_proj delta
    fw,fs=load(os.path.join(BASE_FP8, m['base']), op, sc); bw,_=load(os.path.join(REF_ABLIT, m['ref']), op)
    delta=bw.float()-dequant(fw,fs)
    U,_,_=torch.svd_lowrank(delta, q=2); r=U[:,0]   # residual refusal dir (dim 6144)
    # self-compute NPBA at alpha=2.0 on OUR o_proj and shared
    ow,_=load(os.path.join(BASE_HYBRID, op_shard[L]), op)
    new_op=grimjim_npba(ow.float(), r, ALPHA).to(torch.bfloat16)
    shp_w,_=load(os.path.join(BASE_HYBRID, shp_shard[L]), shp)
    new_shp=grimjim_npba(shp_w.float(), r, ALPHA).to(torch.bfloat16)
    op_rel=float(torch.linalg.norm(new_op.float()-ow.float())/torch.linalg.norm(ow.float()))
    sh_rel=float(torch.linalg.norm(new_shp.float()-shp_w.float())/torch.linalg.norm(shp_w.float()))
    patch(os.path.join(NEWDIR, op_shard[L]), op, new_op)
    patch(os.path.join(NEWDIR, shp_shard[L]), shp, new_shp)
    rb_op,_=load(os.path.join(NEWDIR, op_shard[L]), op); rb_shp,_=load(os.path.join(NEWDIR, shp_shard[L]), shp)
    print(f"L{L}: o_proj Δ/||w||={op_rel:.6f} shared Δ/||w||={sh_rel:.6f} | rb={float((rb_op.float()-new_op.float()).abs().max()):.0e}/{float((rb_shp.float()-new_shp.float()).abs().max()):.0e}")
json.dump({'version':'v3','method':'grimjim NPBA alpha=2.0 on o_proj + shared_experts (60-77), directions from o_proj deltas (self-computed, not transplanted)'}, open(os.path.join(NEWDIR,'ABLATION_MANIFEST.json'),'w'), indent=2)
print("OK NEWDIR:",NEWDIR,"| files:",len(os.listdir(NEWDIR)))
print(f"Serve: MODEL_DIR={NEWDIR} docker compose up -d")
