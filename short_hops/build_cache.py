"""Encode every frame of an offline dataset once with a frozen world-model encoder.

The cache holds the latents the hop planner builds its graph from:
    {s: (N, D) fp16 latents, ep: (N,) episode index, step: (N,) step within episode, meta}

usage: python -m short_hops.build_cache <model.ckpt> <out.pt> [--dataset pusht_expert_train] [--batch 512]
"""

import argparse
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch

from short_hops.solver import encode


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", help="world model checkpoint saved with torch.save(model)")
    ap.add_argument("out", help="output cache path (.pt)")
    ap.add_argument("--dataset", default="pusht_expert_train", help="stable-worldmodel dataset name")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    model = torch.load(a.ckpt, map_location="cpu", weights_only=False).to(dev).eval().requires_grad_(False)
    ds = swm.data.HDF5Dataset(name=a.dataset, num_steps=1, frameskip=1, keys_to_load=["pixels"], transform=None)
    ds.transform = spt.data.transforms.Compose(
        spt.data.transforms.ToImage(**spt.data.dataset_stats.ImageNet, source="pixels", target="pixels"),
        spt.data.transforms.Resize(a.img_size, source="pixels", target="pixels"))
    # With num_steps = frameskip = 1, item i is frame (ep[i], step[i]) in dataset order.
    ci = np.asarray(ds.clip_indices, dtype=np.int64)
    ep, step = ci[:, 0], ci[:, 1]
    assert len(ds) == int(np.sum(ds.lengths)), "expected one dataset item per frame"

    S = []
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, shuffle=False)
    with torch.no_grad():
        for b in loader:
            S.append(encode(model, b["pixels"].to(dev)).flatten(0, 1).half().cpu())
    S = torch.cat(S)
    assert len(S) == len(ep)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"s": S, "ep": torch.from_numpy(ep), "step": torch.from_numpy(step),
                "meta": {"ckpt": a.ckpt, "dataset": a.dataset, "dim": S.size(1)}}, a.out)
    print(f"saved {a.out}: {len(S)} frames, latent dim {S.size(1)}")


if __name__ == "__main__":
    main()
