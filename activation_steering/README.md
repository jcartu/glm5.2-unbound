# Activation steering — the runtime path (no weight change)

This is the **other family** of abliteration we explored: instead of editing `o_proj` on
disk (see [`../reproduce/`](../reproduce/)), leave every weight untouched and remove the
refusal direction from the **residual stream at inference** with forward hooks.

```
o ← o − coeff · (o · r̂_L) r̂_L      # for each hooked module output o at layer L
```

- **Zero weight change** — the checkpoint on disk is byte-identical.
- **Fully reversible** — pop the hooks (`RefusalAblator.remove()` / `with` block) and the
  model is exactly as shipped. Great for A/B and for finding the right layers/coefficient.
- **No re-quant** — works directly on the quantized model you already load.

## Why we didn't *serve* it this way

The production endpoint is a **raw vLLM** server for throughput; vLLM's CUDA-graph decode
path has no convenient Python hook point to subtract a vector every step. So we baked the
*same* directional-ablation idea into the weights (`../reproduce/transplant_sra.py`) and
serve that. The runtime path is the right tool when you control the forward pass — i.e. an
**HF Transformers** or **sglang** runtime — and want reversibility over raw speed.

## Method

`compute_directions()` implements the standard "refusal is a single direction" recipe
(Arditi et al.): for a set of harmful and harmless prompts, take the last-token
residual-stream activation at each target layer, and use the **harmful − harmless mean
difference** (normalised) as that layer's refusal direction `r̂_L`. `RefusalAblator` then
projects `r̂_L` out of the output of each hooked submodule at generation time.

By default it hooks `self_attn.o_proj` and `mlp.shared_experts` on the target layers —
matching the community **AESOP / cfontes** GLM-5.2 abliterations, which steer the
shared-expert path in the upper layers. `--coeff 1.0` fully removes the component;
`--coeff ~0.1` does the softer steering those recipes use.

## Usage

You bring the contrast prompts. Standard public sources: **AdvBench** `harmful_behaviors`
(harmful) and **Alpaca** instructions (harmless). This repo ships no harmful prompts.

```bash
# 1. extract + save per-layer refusal directions, then probe baseline vs steered
python steer.py --model <hf-id-or-path> \
    --harmful harmful.txt --harmless harmless.txt \
    --layers 60-70 --coeff 1.0 \
    --save-directions refusal_directions.pt \
    --probe probes.txt

# 2. reuse saved directions (no re-extraction)
python steer.py --model <hf-id-or-path> \
    --load-directions refusal_directions.pt --probe probes.txt
```

Programmatic use:

```python
from steer import compute_directions, RefusalAblator
dirs = compute_directions(model, tok, harmful, harmless, layers=range(60, 71))
with RefusalAblator(model, dirs, coeff=1.0):
    out = model.generate(**enc)     # steered
# hooks removed here -> model restored
```

## Note on reasoning models (same trap as the weight path)

GLM-5.2 is a reasoning model. If you steer the answer path but let the **thinking** path run,
its chain-of-thought can still re-derive a refusal. Evaluate with reasoning **both on and
off**, and consider steering during the thinking phase too. This is the same lesson that cost
us a day on the weight-surgery side — see [`../reproduce/iterations/`](../reproduce/iterations/).
