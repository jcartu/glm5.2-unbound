#!/usr/bin/env python3
"""
Abliterate the GLM-5.2 MXFP8/NVFP4/NF3 hybrid by directional ablation of the
attention output projection (o_proj) on a range of layers.

Method (per target layer L):
    W_o  <-  W_o - lambda * r_hat @ (r_hat^T @ W_o)
where r_hat is the L2-normalised per-layer SRA refusal direction.

The base checkpoint's o_proj tensors are stored BF16; we byte-patch them in place
in the affected safetensors shards. Every unaffected file is hardlinked from the
base, so the output directory costs almost no extra disk.

Requires: torch, safetensors, and a direction file:
    torch.load(direction) -> dict with 'per_layer': {str(layer): 1-D tensor[hidden]}
(from the community "SRA" abliteration recipe — see repo README Credits; not shipped here).

Usage:
    python transplant_sra.py --base ./glm52-hybrid --out ./glm52-hybrid-abliterated \
        --direction ./refusal_direction_sra_prefill.pt --lambda 3.0 --layers 65-77
"""
import argparse, json, os, struct, shutil, sys
import torch
from safetensors import safe_open


def bf16_bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint16).numpy().tobytes()


def patch_tensor(path: str, key: str, t: torch.Tensor) -> None:
    """Overwrite tensor `key` in a safetensors file in place (same dtype/shape/size)."""
    with open(path, "r+b") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        start, end = header[key]["data_offsets"]
        b = bf16_bytes(t)
        assert len(b) == end - start, (key, len(b), end - start)
        f.seek(8 + n + start)
        f.write(b)


def apply_sra(W: torch.Tensor, r: torch.Tensor, lam: float) -> torch.Tensor:
    r_hat = torch.nn.functional.normalize(r.float(), dim=0)
    proj = r_hat @ W.float()                      # (in_dim,)
    return (W.float() - lam * torch.outer(r_hat, proj)).to(W.dtype)


def parse_layers(spec: str):
    if "-" in spec:
        a, b = spec.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base checkpoint dir")
    ap.add_argument("--out", required=True, help="output (abliterated) checkpoint dir")
    ap.add_argument("--direction", required=True, help="SRA direction .pt (dict with 'per_layer')")
    ap.add_argument("--lambda", dest="lam", type=float, default=3.0)
    ap.add_argument("--layers", default="65-77", help="e.g. 65-77 or 65,66,70")
    args = ap.parse_args()

    layers = parse_layers(args.layers)
    idx = json.load(open(os.path.join(args.base, "model.safetensors.index.json")))["weight_map"]
    dir_data = torch.load(args.direction, map_location="cpu", weights_only=False)
    per_layer = dir_data["per_layer"]

    # Build output dir: hardlink everything from base first.
    if os.path.exists(args.out):
        print(f"refusing to overwrite existing {args.out}", file=sys.stderr); sys.exit(1)
    os.makedirs(args.out)
    for fn in os.listdir(args.base):
        s = os.path.join(args.base, fn)
        if os.path.isfile(s):
            os.link(s, os.path.join(args.out, fn))

    # Un-hardlink (copy) only the shards we will modify.
    shards = sorted({idx[f"model.layers.{L}.self_attn.o_proj.weight"] for L in layers})
    for sh in shards:
        d = os.path.join(args.out, sh); tmp = d + ".tmp"
        shutil.copy2(os.path.join(args.base, sh), tmp); os.unlink(d); os.rename(tmp, d)
    print(f"rewriting {len(shards)} shard(s) for {len(layers)} layers, lambda={args.lam}")

    # Apply the ablation.
    for L in layers:
        key = f"model.layers.{L}.self_attn.o_proj.weight"
        shard = os.path.join(args.out, idx[key])
        with safe_open(shard, framework="pt") as f:
            W = f.get_tensor(key)
        r = per_layer[str(L)].float()
        W_new = apply_sra(W, r, args.lam)
        patch_tensor(shard, key, W_new)
        rel = float((W_new.float() - W.float()).norm() / W.float().norm())
        print(f"  L{L}: delta={rel:.4f}")
    print("done:", args.out)


if __name__ == "__main__":
    main()
