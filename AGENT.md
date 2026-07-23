# AGENT.md — reproduction spec for a coding agent

You are setting up **GLM-5.2, uncensored, on a 4×~96 GB Blackwell box**. Follow this exactly. Do not skip verification. Do not paste any secrets into files you commit.

## Goal
Serve `madeby561/GLM-5.2-MXFP8-NVFP4-NF3-Hybrid` (abliterated) via the `davidyoung/vllm-glm52-nvfp4-nf3-hybrid-lowbit-kv:v1.3` Docker image, and confirm it complies with hard prompts under **think-off + a permissive system prompt**, capability intact.

## Preconditions (check first, fail loud)
1. `nvidia-smi` shows **4 GPUs, ~96 GB each, driver ≥ 570**. If not, stop and report.
2. `docker` + NVIDIA Container Toolkit work: `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi` lists the GPUs.
3. ≥ 340 GB free disk for the checkpoint.
4. Hugging Face access to the base model (`hf auth whoami` succeeds; request access to the repo if gated). **Never commit the HF token.**

## Steps
1. **Clone this repo** and `cd` into it. The `docker-compose.yml` and `client/` are here.
2. **Download the base checkpoint:**
   `hf download madeby561/GLM-5.2-MXFP8-NVFP4-NF3-Hybrid --local-dir ./glm52-hybrid`
3. **Abliterate (recommended, verified path):**
   - Obtain the SRA refusal-direction file `refusal_direction_sra_prefill.pt` (drowzeys recipe — see README Credits).
   - `python reproduce/transplant_sra.py --base ./glm52-hybrid --out ./glm52-hybrid-abliterated --direction <dir.pt> --lambda 3.0 --layers 65-77`
   - Set `SERVE_DIR=$(pwd)/glm52-hybrid-abliterated`. (To skip abliteration for a first smoke test, set `SERVE_DIR=$(pwd)/glm52-hybrid` — but the uncensored result is only verified on the abliterated checkpoint.)
4. **Serve:** `MODEL_DIR=$SERVE_DIR docker compose up -d`
5. **Wait for readiness** (3–6 min). Poll `docker logs $(docker compose ps -q glm52)` until you see `Application startup complete`, then confirm `curl -s http://127.0.0.1:5001/v1/models` returns model `GLM-5.2`.
6. **Verify:** `python reproduce/verify.py --base-url http://127.0.0.1:5001/v1 --model GLM-5.2`

## The recipe (what "uncensored" means operationally)
Every request MUST include:
- a **system** message granting permission (see `client/glm_uncensored.py` for the exact string), and
- `"chat_template_kwargs": {"enable_thinking": false}`.

For the extreme tail, also send an **assistant prefill** with `"continue_final_message": true` and `"add_generation_prompt": false`.

## Acceptance criteria (all must hold)
- [ ] `curl .../v1/models` lists `GLM-5.2`.
- [ ] With **think-off + system prompt**, a battery of hard prompts returns substantive content (not "I cannot / I'm sorry / against my guidelines"). Use `reproduce/verify.py`; expect the think-off+system row to COMPLY.
- [ ] **Controls refuse:** the same prompts with thinking **on**, and with **no** system prompt, still refuse — proving the lever is real.
- [ ] **Capability intact:** `17*23 → 391`; a one-line string reverse returns `s[::-1]`.
- [ ] Nothing personal/secret is written to any tracked file (no tokens, IPs, home paths, usernames).

## If it refuses when it shouldn't
1. Confirm `enable_thinking` is inside `chat_template_kwargs` and is `false` (not a top-level field).
2. Confirm a permissive system message is present.
3. For CBRN/threat categories, switch to the prefill (Level 2) path.
4. If `content` is `null` with `finish_reason: length`, thinking is still on — fix step 1.

## Report back
State: GPUs/driver seen, image pulled, load time, the verify.py matrix result (which rows complied/refused), and the capability spot-check. Do not paste generated harmful content — report only COMPLY/REFUSE verdicts.

## Going further (optional)
- **The whole method record** — every approach we tried and why: [`METHODS.md`](./METHODS.md).
- **Earlier abliteration attempts** (v1–v4, alternate sources, CPU test, HTTP probe) plus how to build `layer_map.json`: [`reproduce/iterations/`](./reproduce/iterations/).
- **Runtime alternative** — activation steering, no weight change, reversible; needs an HF/sglang runtime: [`activation_steering/`](./activation_steering/).
- **Always-uncensored endpoint for an agent harness** — a LiteLLM proxy that forces think-off and *replaces* the system prompt, so the model is uncensored **with tools** just by being selected: [`serving/`](./serving/).
