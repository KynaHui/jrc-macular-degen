"""Index of MARIO task 1 (change between two consecutive OCT B-scans of one eye, wet AMD under anti-VEGF).

Writes index/mario_cases.csv and index/mario_images.txt.
Columns of the dataset CSVs (Task_1/readme.md): id_patient, side_eye, BScan, image_at_ti, image_at_ti+1,
label, split_type, LOCALIZER_at_ti(+1), sex, age_at_ti(+1), num_current_visit_at_i(+1), delta_t (days), case.
Label coding (challenge paper arXiv 2506.02976, Table 4; counts checked against it):
  0 reduced (4,280 pairs), 1 stable (20,141), 2 worsened (3,114), 3 other / not readable (2,312, left out).
All three official groups have labels, so: pool = train (68 patients), val = val (34), test = test (34).
Tasks: three = reduced / stable / worsened; two = reduced (1) against stable or worsened (0).
group = patient, eye and visit pair: the B-scans of one scan pair.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = "/home/hoilam/eye/data/MARIO/task1/Task_1"
SPLIT = {"train": "pool", "val": "val", "test": "test"}
rows = []
for s in ["train", "val", "test"]:
    d = pd.read_csv(os.path.join(D, f"df_task1_{s}.csv"))
    d["split"] = SPLIT[s]
    d["img_a"] = [os.path.join(D, s, f) for f in d["image_at_ti"]]
    d["img_b"] = [os.path.join(D, s, f) for f in d["image_at_ti+1"]]
    rows.append(d)
d = pd.concat(rows, ignore_index=True)
missing = [p for p in pd.concat([d.img_a, d.img_b]) if not os.path.exists(p)]
assert not missing, (len(missing), missing[:3])
assert d.groupby("id_patient").split.nunique().max() == 1, "a patient is in two splits"
d["case_id"] = d["case"]
d["patient"] = d["id_patient"]
d["group"] = d.id_patient.astype(str) + "_" + d.side_eye + "_" + d["num_current_visit_at_i"].astype(str)
d["label_three"] = d.label.where(d.label < 3)
d["label_two"] = (d.label == 0).astype(float).where(d.label < 3)
os.makedirs(os.path.join(ROOT, "index"), exist_ok=True)
d[["case_id", "patient", "group", "split", "label_two", "label_three", "img_a", "img_b", "BScan", "delta_t"]].to_csv(
    os.path.join(ROOT, "index", "mario_cases.csv"), index=False)
imgs = sorted(set(d.img_a) | set(d.img_b))
open(os.path.join(ROOT, "index", "mario_images.txt"), "w").write("\n".join(imgs) + "\n")
print(pd.crosstab(d.split, d.label, margins=True))
print("patients:", d.groupby("split").patient.nunique().to_dict(), "| groups:", d.groupby("split").group.nunique().to_dict())
print("unique images:", len(imgs))
