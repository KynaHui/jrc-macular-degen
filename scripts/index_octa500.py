"""Index of OCTA-500 (normal against disease from the en-face OCTA image).

  index_octa500.py              3 mm field, dataset octa500 (text below)
  index_octa500.py --field 6mm  6 mm field, dataset octa500_6m (see index_6mm below)

Writes index/octa500_cases.csv, index/octa500_images.txt and features/octa500/vessel.npy (+ .json).
Labels: "Text labels.xlsx" from OCTA_3mm_part3.zip on IEEE DataPort (password-protected zip; only this file was
extracted, into data/OCTA500_labels/text_labels/). It covers the 200 eyes of the 3 mm field (IDs 10301-10500):
NORMAL 160, DR 29, AMD 6, CNV 5. The 6 mm labels are in another part of the download and are not used yet.
Images: the 3 mm en-face images in ../vessel_segmentation/data/OCTA500_3M/images/*/<ID>.bmp.
Task two: 0 normal, 1 any disease (DR, AMD, CNV). Task three is not defined (only 11 AMD + CNV eyes).
One eye per ID; the spreadsheet has no patient number, so the split is by eye (assumed one eye per person).
Split per class with seed 0: 50% pool, 20% validation, 30% test (as for DRAC).
Feature "vessel": vessel_area, vessel_length, length_density, fractal_dim from results/vessel/octa500_measures.csv.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VS = os.path.join(os.path.dirname(ROOT), "vessel_segmentation")
XLSX = "/home/hoilam/eye/data/OCTA500_labels/text_labels/Text labels.xlsx"
VESSEL = ["vessel_area", "vessel_length", "length_density", "fractal_dim"]

DATA = "/home/hoilam/eye/data/OCTA500_labels"


def split_by(lab, col, seed=0):
    """50% pool, 20% validation, 30% test within each value of col."""
    rng = np.random.default_rng(seed)
    lab["split"] = ""
    for c, sub in lab.groupby(col):
        idx = sub.index[rng.permutation(len(sub))]
        n_pool, n_val = round(0.5 * len(idx)), round(0.2 * len(idx))
        lab.loc[idx[:n_pool], "split"] = "pool"
        lab.loc[idx[n_pool:n_pool + n_val], "split"] = "val"
        lab.loc[idx[n_pool + n_val:], "split"] = "test"


def save_vessel(lab, name, field):
    vm = pd.read_csv(os.path.join(ROOT, "results", "vessel", "octa500_measures.csv"))
    vm = vm[vm.dataset == field].set_index("id")
    F = vm.loc[lab.ID, VESSEL].values.astype(np.float32)
    assert np.isfinite(F).all()
    os.makedirs(os.path.join(ROOT, "features", name), exist_ok=True)
    np.save(os.path.join(ROOT, "features", name, "vessel.npy"), F)
    json.dump({"model": "vessel", "loader": "results/vessel/octa500_measures.csv", "columns": VESSEL, "n_images": len(F),
               "dim": F.shape[1], "seconds": 0}, open(os.path.join(ROOT, "features", name, "vessel.json"), "w"), indent=1)


def index_6mm():
    """6 mm field (plan of 2026-11-29, part 3.2), dataset octa500_6m.

    Labels: "Text labels.xlsx" from OCTA_6mm_part8.zip (password-protected; only this file and the Projection Maps
    were extracted). 300 eyes, IDs 10001-10300.
    Images: the OCTA(ILM_OPL) projection maps of the release (the 3 mm images used before match this layer,
    correlation 1.000). The depth layers OCTA(FULL), OCTA(ILM_OPL), OCTA(OPL_BM) give octa500_6m_<layer>.
    Task two: 0 normal, 1 any disease (AMD, CNV, CSC, DR, RVO, OTHERS).
    Task amd: 0 normal, 1 AMD or CNV; eyes with other diseases have no label for this task.
    Split by eye within each disease class, seed 0: 50% pool, 20% validation, 30% test.
    """
    pm = os.path.join(DATA, "unpacked_6mm", "OCTA_6mm", "Projection Maps")
    lab = pd.read_excel(os.path.join(DATA, "text_labels_6mm", "Text labels.xlsx"))
    assert len(lab) == 300 and lab.ID.is_unique and lab.ID.between(10001, 10300).all()
    for key, folder in LAYERS.items():
        ids = {int(os.path.splitext(f)[0]) for f in os.listdir(os.path.join(pm, folder))}
        assert ids == set(lab.ID), f"images and labels do not match: {folder}"
    lab["img_a"] = [os.path.join(pm, "OCTA(ILM_OPL)", f"{i}.bmp") for i in lab.ID]
    lab["label_two"] = (lab.Disease != "NORMAL").astype(int)
    lab["label_amd"] = lab.Disease.map({"NORMAL": 0, "AMD": 1, "CNV": 1})
    lab["label_three"] = np.nan
    split_by(lab, "Disease")
    for c in ("case_id", "patient", "group"):
        lab[c] = lab.ID
    lab["disease"] = lab.Disease
    name = "octa500_6m"
    lab[["case_id", "patient", "group", "split", "label_two", "label_amd", "label_three", "disease", "img_a"]].to_csv(
        os.path.join(ROOT, "index", f"{name}_cases.csv"), index=False)
    open(os.path.join(ROOT, "index", f"{name}_images.txt"), "w").write("\n".join(lab.img_a) + "\n")
    for key, folder in LAYERS.items():
        paths = [os.path.join(pm, folder, f"{i}.bmp") for i in lab.ID]
        open(os.path.join(ROOT, "index", f"{name}_{key}_images.txt"), "w").write("\n".join(paths) + "\n")
    save_vessel(lab, name, "OCTA500_6M")
    print(pd.crosstab(lab.split, lab.Disease, margins=True))


LAYERS = {"full": "OCTA(FULL)", "ilm": "OCTA(ILM_OPL)", "opl": "OCTA(OPL_BM)"}
ap = argparse.ArgumentParser()
ap.add_argument("--field", default="3mm", choices=["3mm", "6mm"])
if ap.parse_args().field == "6mm":
    index_6mm()
    raise SystemExit
lab = pd.read_excel(XLSX)
assert len(lab) == 200 and lab.ID.is_unique and lab.ID.between(10301, 10500).all()
img = {int(os.path.splitext(os.path.basename(p))[0]): p for p in glob.glob(os.path.join(VS, "data", "OCTA500_3[Mm]*", "images", "*", "*.bmp"))}
assert set(img) == set(lab.ID), "images and labels do not match"
lab["img_a"] = lab.ID.map(img)
lab["label_two"] = (lab.Disease != "NORMAL").astype(int)
rng = np.random.default_rng(0)
lab["split"] = ""
for c, sub in lab.groupby("label_two"):
    idx = sub.index[rng.permutation(len(sub))]
    n_pool, n_val = round(0.5 * len(idx)), round(0.2 * len(idx))
    lab.loc[idx[:n_pool], "split"] = "pool"
    lab.loc[idx[n_pool:n_pool + n_val], "split"] = "val"
    lab.loc[idx[n_pool + n_val:], "split"] = "test"
lab["case_id"] = lab.ID
lab["patient"] = lab.ID
lab["group"] = lab.ID
lab["label_three"] = np.nan
lab["disease"] = lab.Disease
os.makedirs(os.path.join(ROOT, "index"), exist_ok=True)
lab[["case_id", "patient", "group", "split", "label_two", "label_three", "disease", "img_a"]].to_csv(
    os.path.join(ROOT, "index", "octa500_cases.csv"), index=False)
open(os.path.join(ROOT, "index", "octa500_images.txt"), "w").write("\n".join(lab.img_a) + "\n")

# Depth layers (plan of 2026-11-29, part 3.1): the three OCTA projection maps of the release, same eye order.
# Feature files: features/octa500_<layer>/<model>.npy (extract_features.py --dataset octa500_<layer>).
PM = "/home/hoilam/eye/data/OCTA500_labels/unpacked_3mm/OCTA_3mm/Projection Maps"
if os.path.isdir(PM):
    from PIL import Image

    def arr(p, size=256):
        return np.asarray(Image.open(p).convert("L").resize((size, size)), dtype=np.float64).ravel()

    for key, folder in LAYERS.items():
        paths = [os.path.join(PM, folder, f"{i}.bmp") for i in lab.ID]
        assert all(os.path.exists(p) for p in paths), folder
        open(os.path.join(ROOT, "index", f"octa500_{key}_images.txt"), "w").write("\n".join(paths) + "\n")
    # which layer are the images used above? best correlation over the four 90-degree turns, 20 eyes
    for key, folder in LAYERS.items():
        cs = []
        for i, p in zip(lab.ID[:20], lab.img_a[:20]):
            a = np.asarray(Image.open(p).convert("L").resize((256, 256)), dtype=np.float64)
            b = arr(os.path.join(PM, folder, f"{i}.bmp"))
            cs.append(max(np.corrcoef(np.rot90(a, r).ravel(), b)[0, 1] for r in range(4)))
        print(f"images used above against {folder}: mean correlation {np.mean(cs):.3f}")

vm = pd.read_csv(os.path.join(ROOT, "results", "vessel", "octa500_measures.csv"))
vm = vm[vm.dataset == "OCTA500_3M"].set_index("id")
F = vm.loc[lab.ID, VESSEL].values.astype(np.float32)
assert np.isfinite(F).all()
os.makedirs(os.path.join(ROOT, "features", "octa500"), exist_ok=True)
np.save(os.path.join(ROOT, "features", "octa500", "vessel.npy"), F)
json.dump({"model": "vessel", "loader": "results/vessel/octa500_measures.csv", "columns": VESSEL, "n_images": len(F),
           "dim": F.shape[1], "seconds": 0}, open(os.path.join(ROOT, "features", "octa500", "vessel.json"), "w"), indent=1)
print(pd.crosstab(lab.split, lab.Disease, margins=True))
