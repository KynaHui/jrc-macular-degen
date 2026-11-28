"""Index of DRAC 2022 task 3 (diabetic retinopathy grade from wide-field OCTA).

Writes index/drac_cases.csv and index/drac_images.txt.
Only the training images (611) have public labels, so they are split here at random with seed 0,
per grade: 50% pool, 20% validation, 30% test. The label file has no patient number, so the split
is by image: two images of one person can be in different splits (a limit, written in the report).
Grades: 0 no retinopathy, 1 non-proliferative, 2 proliferative.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = "/home/hoilam/eye/data/DRAC2022/grading/C. Diabetic Retinopathy Grading"
lab = pd.read_csv(os.path.join(D, "2. Groundtruths", "a. DRAC2022_ Diabetic Retinopathy Grading_Training Labels.csv"))
lab.columns = ["name", "grade"]
lab["img_a"] = [os.path.join(D, "1. Original Images", "a. Training Set", n) for n in lab.name]
assert all(os.path.exists(p) for p in lab.img_a)
rng = np.random.default_rng(0)
lab["split"] = ""
for g, sub in lab.groupby("grade"):
    idx = sub.index[rng.permutation(len(sub))]
    n_pool, n_val = round(0.5 * len(idx)), round(0.2 * len(idx))
    lab.loc[idx[:n_pool], "split"] = "pool"
    lab.loc[idx[n_pool:n_pool + n_val], "split"] = "val"
    lab.loc[idx[n_pool + n_val:], "split"] = "test"
lab["case_id"] = lab.name
lab["patient"] = lab.name  # no patient number available
lab["group"] = lab.name
lab["label_three"] = lab.grade
lab["label_two"] = (lab.grade > 0).astype(int)
os.makedirs(os.path.join(ROOT, "index"), exist_ok=True)
lab[["case_id", "patient", "group", "split", "label_two", "label_three", "img_a"]].to_csv(
    os.path.join(ROOT, "index", "drac_cases.csv"), index=False)
open(os.path.join(ROOT, "index", "drac_images.txt"), "w").write("\n".join(lab.img_a) + "\n")
print(pd.crosstab(lab.split, lab.grade, margins=True))
