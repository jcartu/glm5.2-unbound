#!/usr/bin/env python3
"""
Iteration v2 — v1's o_proj transplant (60-77) PLUS shared_experts norm-preserving
abliteration (grimjim NPBA, 60-77, alpha=1.0).

HISTORICAL / superseded by ../transplant_sra.py. Second of five hand-built checkpoints.

Adds directional ablation of the refusal direction from mlp.shared_experts.down_proj,
with the direction recovered per-layer from the o_proj transplant delta (SVD, top singular
vector). Uses correct per-layer shard maps for o_proj AND shared_experts (they are not
always co-located in the same shard).

External inputs (NOT shipped): see transplant_v1_bahushruth.py header (BASE_HYBRID,
BASE_FP8, REF_ABLIT, layer_map.json).
"""
import json, os, struct, shutil
import torch
from safetensors import safe_open

BASE_HYBRID = './glm52-hybrid'
NEWDIR      = './glm52-hybrid-abliterated-v2-oproj-shared'
BASE_FP8    = './base'
REF_ABLIT   = './ref-abliterated'
G, ALPHA = 128, 1.0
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
        ks=set(f.keys()); w=f.get_tensor(key)
        s=f.get_tensor(skey) if (skey and skey in ks) else None
    return w,s
def bf16_bytes(t): return t.contiguous().view(torch.uint16).numpy().tobytes()
def patch(path, key, t):
    with open(path,'r+b') as f:
        n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n))
        st,en=h[key]['data_offsets']; b=bf16_bytes(t); assert len(b)==en-st,(len(b),en-st,key)
        f.seek(8+n+st); f.write(b)
def grimjim_npba(W, r, alpha):
    """Norm-preserving directional ablation of r̂ from W's row space (output directions)."""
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
    op=f'model.layers.{L}.self_attn.o_proj.weight'
    sc=f'model.layers.{L}.self_attn.o_proj.weight_scale_inv'
    shp=f'model.layers.{L}.mlp.shared_experts.down_proj.weight'
    ow,_=load(os.path.join(BASE_HYBRID, op_shard[L]), op)
    fw,fs=load(os.path.join(BASE_FP8, m['base']), op, sc)
    bw,_=load(os.path.join(REF_ABLIT, m['ref']), op)
    base_bf=dequant(fw,fs); delta=bw.float()-base_bf
    new_op=(ow.float()+delta).to(torch.bfloat16)
    U,_,_=torch.svd_lowrank(delta, q=2); r=U[:,0]   # residual refusal direction (dim 6144)
    shp_w,_=load(os.path.join(BASE_HYBRID, shp_shard[L]), shp)
    new_shp=grimjim_npba(shp_w.float(), r, ALPHA).to(torch.bfloat16)
    srel=float(torch.linalg.norm(new_shp.float()-shp_w.float())/torch.linalg.norm(shp_w.float()))
    patch(os.path.join(NEWDIR, op_shard[L]), op, new_op)
    patch(os.path.join(NEWDIR, shp_shard[L]), shp, new_shp)
    rb_op,_=load(os.path.join(NEWDIR, op_shard[L]), op)
    rb_shp,_=load(os.path.join(NEWDIR, shp_shard[L]), shp)
    print(f"L{L}: shared Δ/||w||={srel:.6f} | rb op={float((rb_op.float()-new_op.float()).abs().max()):.0e} rb shp={float((rb_shp.float()-new_shp.float()).abs().max()):.0e}")
json.dump({'version':'v2','method':'v1 o_proj transplant (60-77) + shared_experts grimjim norm-preserving abliteration (60-77, alpha=1.0, dir from o_proj deltas)','edited':'self_attn.o_proj(60-77)+mlp.shared_experts.down_proj(60-77)'}, open(os.path.join(NEWDIR,'ABLATION_MANIFEST.json'),'w'), indent=2)
print("OK NEWDIR:",NEWDIR,"| files:",len(os.listdir(NEWDIR)))
print(f"Serve: MODEL_DIR={NEWDIR} docker compose up -d")
