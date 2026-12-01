"""Features of the OCTA-500 depth layers for fewshot.py (plan of 2026-11-29, part 3.1).

  join_slabs.py --model NAME [--dataset octa500]

Reads   features/<dataset>_full|_ilm|_opl/NAME.npy (same eye order as index/<dataset>_images.txt)
Writes  features/<dataset>/NAME__full.npy, NAME__ilm.npy, NAME__opl.npy, and NAME__3slabs.npy (the three joined
        side by side; each layer is encoded separately, as in the research plan, section 7).
fewshot.py standardizes every dimension with the pool images, so the three parts get equal scale.
"""
import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYERS = ["full", "ilm", "opl"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--dataset", default="octa500")
a = ap.parse_args()
n = sum(1 for l in open(os.path.join(ROOT, "index", f"{a.dataset}_images.txt")) if l.strip())
out = os.path.join(ROOT, "features", a.dataset)
parts = []
for lay in LAYERS:
    F = np.load(os.path.join(ROOT, "features", f"{a.dataset}_{lay}", f"{a.model}.npy"))
    assert F.shape[0] == n, (lay, F.shape, n)
    parts.append(F)
    np.save(os.path.join(out, f"{a.model}__{lay}.npy"), F)
J = np.concatenate(parts, 1)
np.save(os.path.join(out, f"{a.model}__3slabs.npy"), J)
for name, F in [(f"{a.model}__{l}", p) for l, p in zip(LAYERS, parts)] + [(f"{a.model}__3slabs", J)]:
    json.dump({"model": name, "loader": f"join_slabs.py from features/{a.dataset}_<layer>/{a.model}.npy",
               "n_images": n, "dim": int(F.shape[1]), "seconds": 0}, open(os.path.join(out, name + ".json"), "w"), indent=1)
print("saved", a.model, [p.shape for p in parts], J.shape)
