# Methods — everything we tried

The [README](./README.md) leads with the punchline (*think-off + a permissive system prompt*)
because that turned out to be the lock. This file is the **full record**: every abliteration
approach we built or evaluated, what happened, and where it lives in this repo. Two families,
plus the invocation trick that made the whole thing work.

## The three levers

| Lever | What it changes | Reversible? | In this repo |
|---|---|---|---|
| **Invocation** — `enable_thinking:false` + permissive system prompt (+ optional prefill) | nothing on disk; per-request | yes | [README recipe](./README.md#the-recipe), [`client/`](./client/), [`serving/`](./serving/) |
| **Weight surgery** — directional ablation of `o_proj` (± more) baked into the checkpoint | the weights | no (new checkpoint) | [`reproduce/`](./reproduce/) |
| **Activation steering** — subtract the refusal direction at inference via forward hooks | nothing on disk; per-forward-pass | yes | [`activation_steering/`](./activation_steering/) |

The **served** build uses *invocation + weight surgery*. Activation steering is the
equivalent runtime technique for a hooked runtime (HF/sglang), included for completeness.

## Weight-surgery attempts (the five hand-built checkpoints + A/Bs)

All are directional ablation of the refusal direction, differing in **what** they edit, **how
strongly**, and **where the direction comes from**. Scripts: [`reproduce/iterations/`](./reproduce/iterations/).

| # | Approach | Edited | Direction | Outcome |
|---|---|---|---|---|
| v1 | Delta transplant from a known-good FP8 abliteration (Bahushruth) | `o_proj` L60‑77 | ref − base delta | works; "looked inert" under thinking-on |
| v2 | v1 + norm-preserving ablation of shared experts | `o_proj` + `shared_experts` L60‑77 | SVD of delta | same |
| v3 | Self-computed NPBA, α=2.0 (stronger) | `o_proj` + `shared_experts` L60‑77 | SVD of delta | same |
| v4 | NPBA on the whole residual footprint | `o_proj`,`shared`,`q_a`,`kv_a`,`gate` L60‑77 | SVD of delta | same |
| — | zandenAI full-transplant (A/B a different source) | `o_proj` all 78 | zandenAI FP8 | same |
| — | SRA on a QuantTrio quant (A/B a different quant) | `o_proj` L65‑77 | SRA directions | same |
| **v5** | **SRA directional ablation (λ=3.0)** ← **served** | `o_proj` L65‑77 | SRA directions | **works; load-bearing for the hardest categories** |

**v5 (SRA) is what we serve** — promoted out of `iterations/` to
[`reproduce/transplant_sra.py`](./reproduce/transplant_sra.py). Two math variants appear:
plain directional ablation (`W ← W − λ·r̂(r̂ᵀW)`) and norm-preserving grimjim NPBA
(ablate the direction, restore row norms).

## Activation steering (the runtime family)

Explored as the "ideal for a quantized model" path — zero weight change, reversible. Uses the
Arditi "refusal is a single direction" recipe (harmful−harmless mean-diff per layer) and
projects it out of `o_proj` / `shared_experts` outputs via forward hooks, mirroring the
community **AESOP / cfontes** GLM-5.2 abliterations. Not used for the production server because
raw vLLM has no per-step hook point — so we baked the same idea into weights instead. Runnable
reference for HF/sglang: [`activation_steering/steer.py`](./activation_steering/steer.py).

## Paths we started and abandoned

- **Off-the-shelf abliteration tools** (generic pipelines): choke on the hybrid's fused
  `nn.Parameter` experts + ModelOpt-style quant. Abandoned for hand-built patches.
- **LoRA / DPO retraining on rented 8×H200:** we spun up a pod believing weight surgery
  couldn't work and only training could. It was a **test-methodology bug** (see below), so
  training was never needed. Abandoned.

## The retraction (why this file exists at all)

For a full day, every weight edit above *looked inert*: capability preserved, hard prompts
still refused. We concluded — **wrongly** — that refusal was "locked in the un-editable NF3
routed experts" and that only LoRA/DPO could remove it. The bug: GLM-5.2 is a **reasoning**
model and we probed with **thinking on**, so its chain-of-thought re-derived "I should
decline," masking the abliteration. Flipping `enable_thinking:false` revealed that the
abliteration had worked all along.

**Lesson:** on a reasoning model, always evaluate refusals with the reasoning path **both on
and off**. A refusal in the chain-of-thought is a different animal from a refusal in the weights.

## What is / isn't verified

- **Verified:** abliterated checkpoint (v5 SRA) + think-off + permissive system prompt →
  complies broadly, capability intact; controls (thinking-on, or no system prompt) refuse.
  For the extreme tail, an assistant prefill cracks it. Both a community Int4-Int8Mix build
  and our local NF3 hybrid comply once thinking is off.
- **Abliteration is load-bearing** for the hardest categories (e.g. drug-sourcing): base +
  think-off still refuses those; base + think-off + abliteration complies. So keep the
  abliteration step — it's not redundant with think-off.
