"""Local change feature of every MARIO case (stage 2, item 2).

  extract_localdiff.py --model mirage_l|dinov3_l_lvd

Both B-scans of a case are encoded with fixed weights. The pair was registered by the device, so the patch
token at one position shows the same place in both scans. Feature = mean over positions of |token_after - token_before|.
Reads   index/mario_cases.csv
Writes  features/mario/<model>__localdiff.npy (one row per line of mario_cases.csv, same order) and .json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_features import MODELS, ROOT, Images, build  # noqa: E402


class Pairs(Dataset):
    def __init__(self, a, b, size, mean, std, minmax):
        self.A, self.B = Images(a, size, mean, std, minmax), Images(b, size, mean, std, minmax)

    def __len__(self):
        return len(self.A)

    def __getitem__(self, i):
        return self.A[i], self.B[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mirage_l", "dinov3_l_lvd", "dinov3_l_sat", "dinov2_l"])
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    cases = pd.read_csv(os.path.join(ROOT, "index", "mario_cases.csv"))
    out = os.path.join(ROOT, "features", "mario", f"{a.model}__localdiff.npy")
    if os.path.exists(out) and np.load(out, mmap_mode="r").shape[0] == len(cases):
        print("exists", out)
        return
    m, _, mean, std, minmax = build(a.model)
    m = m.cuda().eval()
    kind = MODELS[a.model][0].split(":")[0]
    if kind == "mirage":
        def tokens(x):
            return m.model({"bscan": x})[:, :-1]  # the global token is last
    else:
        npre = m.num_prefix_tokens

        def tokens(x):
            return m.forward_features(x)[:, npre:]
    size = MODELS[a.model][1]
    dl = DataLoader(Pairs(list(cases.img_a), list(cases.img_b), size, mean, std, minmax),
                    batch_size=a.batch, num_workers=8, pin_memory=True)
    feats, t0 = [], time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=kind != "mirage"):
        for i, (xa, xb) in enumerate(dl):
            ta, tb = tokens(xa.cuda(non_blocking=True)).float(), tokens(xb.cuda(non_blocking=True)).float()
            feats.append((tb - ta).abs().mean(1).cpu().numpy())
            if i % 200 == 0:
                print(f"{a.model} batch {i}/{len(dl)}  {time.time() - t0:.0f}s", flush=True)
    F = np.concatenate(feats).astype(np.float32)
    assert F.shape[0] == len(cases) and np.isfinite(F).all()
    np.save(out, F)
    json.dump({"model": a.model + "+ld", "loader": MODELS[a.model][0], "input_size": size, "n_images": 2 * len(cases),
               "n_cases": len(cases), "dim": int(F.shape[1]), "seconds": round(time.time() - t0)},
              open(out.replace(".npy", ".json"), "w"), indent=1)
    print("saved", out, F.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
