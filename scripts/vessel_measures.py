"""Vessel measurements on OCTA en-face images (stage 3).

  ../vessel_segmentation/.venv/bin/python -I scripts/vessel_measures.py

Vessel map: the retrained network cf_octa of the vessel segmentation project
(../vessel_segmentation/results/student/cf_octa/model.pth), at its chosen working size, threshold 0.5
(the recommendation in ../vessel_segmentation/report.md, section with cf_octa).
Measurements per image:
  vessel_area    fraction of image pixels that are vessel
  vessel_length  length of the vessel centre lines (skeleton), in mm, using the field width (3 or 6 mm)
  length_density vessel_length / field area (mm per mm^2)
  fractal_dim    box-counting dimension of the vessel map (box sizes 2 to 128 pixels of a 512 x 512 map)
Images: OCTA-500, 3 mm (304 x 304 px) and 6 mm (400 x 400 px) en-face images in ../vessel_segmentation/data.
The vessel map is checked per image against the large-vessel labels (column dice_large_vessel_label).
Writes results/vessel/octa500_measures.csv and the vessel maps as PNG in results/vessel/maps/.
"""
import glob
import os
import sys

import cv2 as cv
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VS = os.path.join(os.path.dirname(ROOT), "vessel_segmentation")
sys.path.insert(0, os.path.join(VS, "scripts"))
import train_student as T  # noqa: E402

FIELD_MM = {"OCTA500_3M": 3.0, "OCTA500_6M": 6.0}
# Check against the large-vessel labels of the OCTA-FRNet copy of OCTA-500 (the labels used in the vessel project).
# The images in data/OCTA500_* are those images turned by 90 degrees (3 mm) or 270 degrees (6 mm); found 2026-11-28
# (pixel correlation 0.995-1.0 after the turn). The measurements below do not depend on the orientation.
FRNET = os.path.join(VS, "data", "OCTA_FRNet", "repo", "dataset")
TURN = {"OCTA500_3M": 1, "OCTA500_6M": 3}


def fractal_dim(b):
    b = cv.resize(b.astype(np.uint8), (512, 512), interpolation=cv.INTER_NEAREST) > 0
    sizes, counts = [], []
    for s in [2, 4, 8, 16, 32, 64, 128]:
        n = b.reshape(512 // s, s, 512 // s, s).any((1, 3)).sum()
        if n > 0:
            sizes.append(s); counts.append(n)
    return float(-np.polyfit(np.log(sizes), np.log(counts), 1)[0])


def main():
    model = T.load_trained("cf_octa")
    ws = T.working_size("cf_octa")
    out = os.path.join(ROOT, "results", "vessel")
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)
    rows = []
    for ds, mm in FIELD_MM.items():
        for p in sorted(glob.glob(os.path.join(VS, "data", ds, "images", "*", "*.bmp"))):
            g = cv.imread(p, cv.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            h, w = g.shape
            assert h == w, p
            prob = T.predict_ws(model, g, ws)
            prob = cv.resize(prob.cpu().numpy(), (w, h), interpolation=cv.INTER_AREA)
            b = prob > 0.5
            px_mm = mm / w
            length = float(skeletonize(b).sum()) * px_mm
            name = os.path.splitext(os.path.basename(p))[0]
            cv.imwrite(os.path.join(out, "maps", f"{ds}_{name}.png"), (b * 255).astype(np.uint8))
            lab = glob.glob(os.path.join(FRNET, ds, "*", "label", name + ".*"))
            dice = np.nan
            if lab:
                gt = np.rot90(cv.imread(lab[0], cv.IMREAD_GRAYSCALE) > 127, TURN[ds])
                dice = float(2 * (gt & b).sum() / (gt.sum() + b.sum()))
            rows.append({"dice_large_vessel_label": dice, "dataset": ds, "id": int(name), "split": os.path.basename(os.path.dirname(p)), "field_mm": mm,
                         "pixels": w, "vessel_area": float(b.mean()), "vessel_length": length,
                         "length_density": length / mm ** 2, "fractal_dim": fractal_dim(b)})
        print(ds, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "octa500_measures.csv"), index=False)
    print(df.groupby("dataset").dice_large_vessel_label.agg(["mean", "count"]).round(3).to_string())
    print(df.groupby("dataset")[["vessel_area", "vessel_length", "length_density", "fractal_dim"]].describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
