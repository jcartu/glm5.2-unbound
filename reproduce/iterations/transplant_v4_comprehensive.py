#!/usr/bin/env python3
"""
Iteration v4-comprehensive — NPBA on ALL residual-stream components (layers 60-77, α=1.0).

HISTORICAL / superseded by ../transplant_sra.py. Fourth of five hand-built checkpoints.

  Output-side (remove r̂ from row space): o_proj, shared_experts.down_proj (as v2).
  Input-side  (remove r̂ from column space, NEW): q_a_proj, kv_a_proj_with_mqa, mlp.gate
              — makes those projections insensitive to the refusal signal on their input.
Direction r̂ recovered per layer from the reference abliteration's o_proj delta (SVD).
This was the first attempt to ablate the whole residual-stream footprint, not just o_proj.

External inputs (NOT shipped): see transplant_v1_bahushruth.py header.
"""
import json, os, struct, shutil
import torch
from safetensors import safe_open

BASE_HYBRID = './glm52-hybrid'
NEWDIR      = './glm52-hybrid-abliterated-v4-comprehensive'
BASE_FP8    = './base'
REF_ABLIT   = './ref-abliterated'
G, ALPHA = 128, 1.0
LAYERS = list(range(60, 78))
layer_map = json.load(open('./layer_map.json'))
our_idx = json.load(open(f'{BASE_HYBRID}/model.safetensors.index.json'))['weight_map']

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

def npba_output(W, r, alpha):
    """Output-side NPBA: remove r̂ from W's row space (W rows = output directions)."""
    Wn=torch.linalg.norm(W,dim=1,keepdim=True)
    Wd=torch.nn.functional.normalize(W,dim=1)
    rn=torch.nn.functional.normalize(r,dim=0)
    proj=rn@Wd
    Wd=Wd-alpha*torch.outer(rn,proj)
    Wd=torch.nn.functional.normalize(Wd,dim=1)
    return Wn*Wd

def npba_input(W, r, alpha):
    """Input-side NPBA: remove r̂ from W's column space (W columns = input weights).
    Makes W insensitive to the r̂ direction in the input (residual stream)."""
    Wn=torch.linalg.norm(W,dim=0,keepdim=True)
    Wd=torch.nn.functional.normalize(W,dim=0)
    rn=torch.nn.functional.normalize(r,dim=0)
    proj=Wd@rn
    Wd=Wd-alpha*torch.outer(proj,rn)
    Wd=torch.nn.functional.normalize(Wd,dim=0)
    return Wn*Wd

if os.path.exists(NEWDIR): shutil.rmtree(NEWDIR)
os.makedirs(NEWDIR)
for fn in os.listdir(BASE_HYBRID):
    s=os.path.join(BASE_HYBRID,fn)
    if os.path.isfile(s): os.link(s, os.path.join(NEWDIR,fn))
# Collect all shards we need to patch
all_patch_keys = set()
for L in LAYERS:
    for comp in ['self_attn.o_proj','self_attn.q_a_proj','self_attn.kv_a_proj_with_mqa',
                 'mlp.shared_experts.down_proj','mlp.gate']:
        k=f'model.layers.{L}.{comp}.weight'
        if k in our_idx: all_patch_keys.add(k)
patch_shards=sorted({our_idx[k] for k in all_patch_keys if k in our_idx})
for sh in patch_shards:
    d=os.path.join(NEWDIR,sh); tmp=d+'.t'
    shutil.copy2(os.path.join(BASE_HYBRID,sh),tmp); os.unlink(d); os.rename(tmp,d)

for L in LAYERS:
    m=layer_map[str(L)]
    # 1. Recover refusal direction r̂ from reference o_proj delta
    fw,fs=load(os.path.join(BASE_FP8,m['base']),f'model.layers.{L}.self_attn.o_proj.weight',
               f'model.layers.{L}.self_attn.o_proj.weight_scale_inv')
    bw,_=load(os.path.join(REF_ABLIT,m['ref']),f'model.layers.{L}.self_attn.o_proj.weight')
    delta=bw.float()-dequant(fw,fs)
    U,_,_=torch.svd_lowrank(delta,q=2); r=U[:,0]
    results=[]
    # 2. Output-side NPBA: o_proj + shared_experts.down_proj
    for comp,dim_check in [('self_attn.o_proj',0),('mlp.shared_experts.down_proj',0)]:
        k=f'model.layers.{L}.{comp}.weight'
        if k not in our_idx: continue
        w,_=load(os.path.join(BASE_HYBRID,our_idx[k]),k)
        if w.shape[0]!=6144: continue  # r̂ matches output dim
        new=npba_output(w.float(),r,ALPHA).to(torch.bfloat16)
        patch(os.path.join(NEWDIR,our_idx[k]),k,new)
        rel=float(torch.linalg.norm(new.float()-w.float())/torch.linalg.norm(w.float()))
        results.append(f'{comp.split(".")[-1]}:out:{rel:.4f}')
    # 3. Input-side NPBA: q_a_proj, kv_a_proj_with_mqa, mlp.gate
    for comp in ['self_attn.q_a_proj','self_attn.kv_a_proj_with_mqa','mlp.gate']:
        k=f'model.layers.{L}.{comp}.weight'
        if k not in our_idx: continue
        w,_=load(os.path.join(BASE_HYBRID,our_idx[k]),k)
        if w.shape[1]!=6144: continue  # r̂ matches input dim
        new=npba_input(w.float(),r,ALPHA).to(torch.bfloat16)
        patch(os.path.join(NEWDIR,our_idx[k]),k,new)
        rel=float(torch.linalg.norm(new.float()-w.float())/torch.linalg.norm(w.float()))
        results.append(f'{comp.split(".")[-1]}:in:{rel:.4f}')
    print(f'L{L}: {" | ".join(results)}')

man={'version':'v4-comprehensive',
     'method':'NPBA α=1.0 on o_proj(output)+shared(output)+q_a(input)+kv_a(input)+gate(input) layers 60-77. Direction from reference o_proj SVD.',
     'note':'First attempt ablating ALL residual-stream components, not just o_proj'}
json.dump(man,open(os.path.join(NEWDIR,'ABLATION_MANIFEST.json'),'w'),indent=2)
print(f'\nDONE: {NEWDIR}')
print(f'Serve: MODEL_DIR={NEWDIR} docker compose up -d')
