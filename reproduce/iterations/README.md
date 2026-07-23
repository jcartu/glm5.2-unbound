# Abliteration iterations — the full record

These are **every weight-surgery attempt** we made on the GLM-5.2 MXFP8/NVFP4/NF3 hybrid,
kept for the record. They are **historical**: the served, recommended checkpoint is the
**v5 SRA** variant produced by [`../transplant_sra.py`](../transplant_sra.py). Everything
here is either superseded by that, or an A/B experiment on a different source/quant.

> **The big lesson.** For a long day, *every one of these looked inert* — capability was
> preserved but hard prompts still refused, so we wrongly concluded the refusal was "locked
> in the un-editable NF3 experts" and that only LoRA/DPO could fix it. It was a
> **test-methodology bug**: GLM-5.2 is a *reasoning* model and we probed it with **thinking
> on**, so its chain-of-thought re-derived "I should decline," masking the abliteration.
> Turn thinking off (`enable_thinking:false`) and the abliterated weights comply. Always
> evaluate refusals with the reasoning path **both on and off**.

## What each script does

| Script | Method | Targets | Direction source | Status |
|---|---|---|---|---|
| `transplant_v1_bahushruth.py` | Delta transplant: `new = ours + (ref_abl − base_fp8)` | `o_proj` L60‑77 | a known-good FP8 abliteration (Bahushruth) | superseded |
| `transplant_v2_oproj_shared.py` | v1 + norm-preserving ablation (NPBA α=1) | `o_proj` + `shared_experts.down_proj` L60‑77 | SVD of the o_proj delta | superseded |
| `transplant_v3_npba_alpha2.py` | Self-computed NPBA, stronger | `o_proj` + `shared_experts` L60‑77, α=2.0 | SVD of the o_proj delta | superseded |
| `transplant_v4_comprehensive.py` | NPBA on the whole residual footprint | `o_proj`, `shared.down`, `q_a`, `kv_a`, `gate` L60‑77 | SVD of the o_proj delta | superseded |
| `transplant_zandenai_full.py` | Direct FP8→BF16 o_proj replacement | `o_proj` all 78 layers | a different community abliteration (zandenAI) | A/B |
| `apply_sra_quantrio.py` | SRA directional ablation (λ=3.0) on another quant | `o_proj` L65‑77 | SRA refusal directions | A/B |
| `cpu_ablit_test.py` | SRA + load on CPU + refuse/capability probe | `o_proj` L65‑77 | SRA refusal directions | test harness |
| `probe_clean.py` | HTTP probe of the running endpoint | — | — | test harness |

The **recommended** production recipe (the served checkpoint) is the fifth of these,
promoted out of `iterations/` to [`../transplant_sra.py`](../transplant_sra.py): SRA
directional ablation of `o_proj`, λ=3.0, layers 65‑77, in-place BF16 byte-patch.

## Two ablation math variants you'll see here

- **Plain directional ablation** (`transplant_sra.py`, `apply_sra_quantrio.py`):
  `W ← W − λ · r̂ (r̂ᵀW)` — subtract the rank-1 component along `r̂`. Does not preserve row norms.
- **Norm-preserving (grimjim NPBA)** (`v2`/`v3`/`v4`): remove `r̂` from each row's *direction*,
  then rescale every row back to its original norm. Gentler on capability at higher strength.

## External inputs (not shipped)

None of the model weights or derived maps are in this repo (see `.gitignore`). To run these
you supply, in the working directory:

- `./glm52-hybrid` — the base checkpoint (`madeby561/GLM-5.2-MXFP8-NVFP4-NF3-Hybrid`).
- `./base` — the original FP8 base (only for the delta-transplant scripts, to recover the delta).
- `./ref-abliterated` — a known-good FP8 abliterated GLM-5.2 (delta source; we used Bahushruth).
- `./zandenai` + `./src_op_map.json` — for the zandenAI full-transplant only.
- `./quantrio` — a QuantTrio GLM-5.2 (for the QuantTrio A/B scripts only).
- `./refusal_direction_sra_prefill.pt` — the SRA per-layer refusal directions
  (`{'per_layer': {str(L): tensor[hidden]}}`, drowzeys "SRA" recipe — see repo README Credits).

### Building `layer_map.json`

The delta-transplant scripts (`v1`–`v4`) read `layer_map.json`, mapping each layer to the
shard holding its `o_proj` in each source. Derive it from each model's index:

```python
import json
widx = lambda d: json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
our, base, ref = widx("./glm52-hybrid"), widx("./base"), widx("./ref-abliterated")
k = lambda L: f"model.layers.{L}.self_attn.o_proj.weight"
json.dump({str(L): {"our": our[k(L)], "base": base[k(L)], "ref": ref[k(L)]} for L in range(60, 78)},
          open("layer_map.json", "w"), indent=2)
```

Every script does an in-place read-back check after patching; expect `readback_maxerr < 1e-6`
and NF3 routed-expert shards to remain byte-identical to the base.
