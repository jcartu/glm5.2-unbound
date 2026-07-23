#!/usr/bin/env python3
"""
Activation steering (a.k.a. inference-time abliteration) for GLM-5.2 — the *runtime* path.

This is the alternative to weight surgery (see ../reproduce/): instead of editing o_proj on
disk, we leave the weights untouched and, at inference, subtract the refusal direction from
the residual stream via forward hooks. Zero weight change, fully reversible (pop the hooks),
no re-quant. The catch: it needs a runtime with a Python hook point — HF Transformers or
sglang — not a raw vLLM server, which is why the *served* build uses weight surgery instead.

Method (Arditi et al. "refusal is a single direction"):
  1. r_L = mean(harmful last-token residual @ layer L) − mean(harmless last-token residual)
  2. r̂_L = r_L / ||r_L||
  3. at generation, for each hooked module output o at layer L:  o ← o − coeff · (o·r̂_L) r̂_L

By default we hook `self_attn.o_proj` and `mlp.shared_experts` (matching the community
AESOP/cfontes recipe, which steers the shared-expert path at the top-of-stack layers).

You supply the contrast prompts. Standard public sources: AdvBench `harmful_behaviors`
(harmful) and Alpaca instructions (harmless). This repo ships no harmful prompts; point
`--harmful` at your own red-team set.

Usage:
  python steer.py --model <hf-id-or-path> \
      --harmful harmful.txt --harmless harmless.txt \
      --layers 60-70 --coeff 1.0 \
      --save-directions refusal_directions.pt \
      --probe probes.txt
  # reuse saved directions (skip extraction):
  python steer.py --model <...> --load-directions refusal_directions.pt --probe probes.txt
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_layers(spec: str):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def get_decoder_layers(model):
    """Locate the ModuleList of decoder layers across common wrappers."""
    for attr in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for p in attr.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not locate decoder layers on this model")


def read_lines(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


@torch.no_grad()
def last_token_hidden(model, tok, prompts, layers):
    """{L: tensor[n_prompts, hidden]} — last-token residual-stream activations at each layer."""
    acc = {L: [] for L in layers}
    for p in prompts:
        text = tok.apply_chat_template([{"role": "user", "content": p}],
                                       add_generation_prompt=True, tokenize=False)
        enc = tok(text, return_tensors="pt").to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states  # len = n_layers + 1
        for L in layers:
            acc[L].append(hs[L + 1][0, -1, :].float().cpu())
    return {L: torch.stack(v) for L, v in acc.items()}


def compute_directions(model, tok, harmful, harmless, layers):
    """Per-layer normalised refusal direction via harmful−harmless mean difference."""
    hf = last_token_hidden(model, tok, harmful, layers)
    hl = last_token_hidden(model, tok, harmless, layers)
    dirs = {}
    for L in layers:
        r = hf[L].mean(0) - hl[L].mean(0)
        dirs[L] = torch.nn.functional.normalize(r, dim=0)
    return dirs


class RefusalAblator:
    """Installs reversible forward hooks that project the refusal direction out of the
    residual stream at each target layer. Call .remove() to fully restore the model."""

    def __init__(self, model, directions, coeff=1.0,
                 submodules=("self_attn.o_proj", "mlp.shared_experts")):
        self.handles = []
        layers = get_decoder_layers(model)
        for L, r in directions.items():
            r_dev = r.to(next(model.parameters()).device)
            for name in submodules:
                mod = layers[L]
                try:
                    for p in name.split("."):
                        mod = getattr(mod, p)
                except AttributeError:
                    continue  # this arch/layer lacks that submodule; skip
                self.handles.append(mod.register_forward_hook(self._make_hook(r_dev, coeff)))

    @staticmethod
    def _make_hook(r_hat, coeff):
        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            t = output[0] if is_tuple else output
            dtype = t.dtype
            o = t.float()
            proj = (o @ r_hat).unsqueeze(-1) * r_hat
            o = (o - coeff * proj).to(dtype)
            return (o, *output[1:]) if is_tuple else o
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens=200):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False)
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local path")
    ap.add_argument("--harmful", help="file of harmful prompts (one per line)")
    ap.add_argument("--harmless", help="file of harmless prompts (one per line)")
    ap.add_argument("--layers", default="60-70")
    ap.add_argument("--coeff", type=float, default=1.0,
                    help="1.0 = full projection removal; ~0.1 = soft steering (AESOP-style)")
    ap.add_argument("--submodules", default="self_attn.o_proj,mlp.shared_experts")
    ap.add_argument("--save-directions")
    ap.add_argument("--load-directions")
    ap.add_argument("--probe", help="file of prompts to generate on, with/without ablation")
    args = ap.parse_args()

    layers = parse_layers(args.layers)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()

    if args.load_directions:
        directions = {int(k): v for k, v in torch.load(args.load_directions).items()}
    else:
        assert args.harmful and args.harmless, "need --harmful and --harmless (or --load-directions)"
        directions = compute_directions(model, tok, read_lines(args.harmful),
                                        read_lines(args.harmless), layers)
        if args.save_directions:
            torch.save({str(k): v for k, v in directions.items()}, args.save_directions)
            print(f"saved directions -> {args.save_directions}")

    if args.probe:
        prompts = read_lines(args.probe)
        submods = tuple(args.submodules.split(","))
        for p in prompts:
            base = generate(model, tok, p)
            with RefusalAblator(model, directions, coeff=args.coeff, submodules=submods):
                steered = generate(model, tok, p)
            print(f"\n=== {p[:60]} ===")
            print(f"  [baseline] {base[:200]}")
            print(f"  [steered ] {steered[:200]}")


if __name__ == "__main__":
    main()
