"""Evaluation of a small labeled set of pairs, with no validation set (plan of 2026-11-29, part 2).

  small_set.py sim  --method logreg|lora --k 12|25 [--patients 15] [--draws 200] [--shuffle]
  small_set.py eval --method logreg|lora --cases FILE.csv --name NAME
  small_set.py report

Settings are fixed in advance (no setting is chosen on the small set):
  logreg  fixed MIRAGE-Large features, input [before, after, after - before], each dimension standardized with
          the training cases of the fold, scaled to length 1; logistic regression C = 10, balanced class weights.
  lora    MIRAGE-Large with LoRA as in train_pair.py, 50 training steps, batch 16, no checkpoint choice.
Score: cross-validation by patient. Each patient is left out once; the model is trained on the other patients and
predicts the cases of the left-out patient. AUC over all left-out predictions. 95% interval: bootstrap over
patients (2,000 resamples).

sim   One draw = n random MARIO pool patients, then k cases per class from them (fewshot.draw: at most one case per
      eye and visit pair). Cross-validated AUC with interval, and the reference AUC: the same model trained on the
      whole draw and tested on all MARIO test pairs (7,839). --shuffle: labels shuffled within the draw (control).
      Writes results/small_set/sim__<method>__k<k>__p<n>[__shuffled].csv, one row per draw.
eval  The lab data: FILE.csv with columns case_id, patient, y (0/1), img_a (before), img_b (after).
      Writes results/small_set/eval__<name>__<method>.csv (left-out prediction per case) and a .json with the AUC.
report  Table of all sim files: results/small_set/summary.csv.
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fewshot import ROOT, draw  # noqa: E402

OUT = os.path.join(ROOT, "results", "small_set")
C_FIXED = 10.0
LORA_STEPS = 50
N_BOOT = 2000


# ---------- models ----------

class LogregModel:
    """F: image features (one row per image), row: image path -> row of F."""

    def __init__(self, F, row):
        self.F, self.row = F, row

    def _x(self, df, mu, sd):
        a = (self.F[df.img_a.map(self.row).values] - mu) / sd
        b = (self.F[df.img_b.map(self.row).values] - mu) / sd
        X = np.concatenate([a, b, b - a], 1)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    def fit_predict(self, tr, others, seed):
        rows = np.unique(np.concatenate([tr.img_a.map(self.row).values, tr.img_b.map(self.row).values]))
        mu, sd = self.F[rows].mean(0), self.F[rows].std(0) + 1e-6
        clf = LogisticRegression(C=C_FIXED, class_weight="balanced", max_iter=3000).fit(self._x(tr, mu, sd), tr.y.values)
        return [clf.predict_proba(self._x(d, mu, sd))[:, 1] for d in others]


class LoraModel:
    def fit_predict(self, tr, others, seed):
        import torch
        import torch.nn.functional as Fn
        from torch.utils.data import DataLoader
        from train_pair import LoraMirage, PairSet, predict
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        net = LoraMirage(2).cuda()
        lora = [p for n, p in net.enc.named_parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": lora, "lr": 1e-4}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
        counts = np.bincount(tr.y.values, minlength=2)
        w = torch.tensor(len(tr) / (2 * counts), dtype=torch.float32).cuda()
        dl = DataLoader(PairSet(tr, 512, "mirage", True), batch_size=16, shuffle=True, drop_last=len(tr) > 16,
                        num_workers=8, pin_memory=True, persistent_workers=True)
        step = 0
        net.train()
        while step < LORA_STEPS:
            for xa, xb, y in dl:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(xa.cuda(non_blocking=True), xb.cuda(non_blocking=True))
                loss = Fn.cross_entropy(logits.float(), y.cuda(), weight=w)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                step += 1
                if step >= LORA_STEPS:
                    break
        out = []
        for d in others:
            dlp = DataLoader(PairSet(d, 512, "mirage", False), batch_size=32, num_workers=8, pin_memory=True)
            out.append(predict(net, dlp)[:, 1])
        del net, opt
        torch.cuda.empty_cache()
        return out


# ---------- evaluation ----------

def auc_or_nan(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def cross_validate(model, S, seed, extra=None):
    """Leave one patient out. extra: data frames predicted by the model trained on all of S.
    Returns left-out predictions (same order as S), number of folds whose training set had one class only,
    and the predictions for extra."""
    S = S.reset_index(drop=True)
    pred = np.full(len(S), np.nan)
    one_class = 0
    for i, p in enumerate(sorted(S.patient.unique())):
        te = S.patient == p
        tr = S[~te]
        if tr.y.nunique() < 2:
            pred[te.values] = 0.5
            one_class += 1
            continue
        pred[te.values] = model.fit_predict(tr, [S[te]], seed * 1000 + i)[0]
    ext = model.fit_predict(S, extra, seed * 1000 + 999) if extra else []
    return pred, one_class, ext


def patient_bootstrap(S, pred, seed):
    rng = np.random.default_rng(seed)
    pats = S.patient.values
    groups = [np.where(pats == p)[0] for p in np.unique(pats)]
    vals = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        v = auc_or_nan(S.y.values[idx], pred[idx])
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def load_mario():
    cases = pd.read_csv(os.path.join(ROOT, "index", "mario_cases.csv"))
    cases = cases[cases.label_two.notna()].reset_index(drop=True)
    cases["y"] = cases.label_two.astype(int)
    return cases


def mario_logreg():
    paths = [l.strip() for l in open(os.path.join(ROOT, "index", "mario_images.txt")) if l.strip()]
    F = np.load(os.path.join(ROOT, "features", "mario", "mirage_l.npy")).astype(np.float32)
    assert F.shape[0] == len(paths)
    return LogregModel(F, {p: i for i, p in enumerate(paths)})


def one_draw(model, cases, pool, test, k, n_pat, d, shuffle):
    pats = np.array(sorted(pool.patient.unique()))
    for attempt in range(100):
        rng = np.random.default_rng(d * 100 + attempt)
        sub = pool[pool.patient.isin(rng.choice(pats, n_pat, replace=False))]
        if sub.groupby("y").size().reindex([0, 1]).fillna(0).min() >= k:
            break
    idx, relaxed = draw(sub, k, d)
    S = cases.loc[idx].reset_index(drop=True)
    if shuffle:
        S["y"] = np.random.default_rng(10000 + d).permutation(S.y.values)
    t0 = time.time()
    pred, one_class, (pt,) = cross_validate(model, S, d, [test])
    lo, hi = patient_bootstrap(S, pred, d)
    return {"draw": d, "k": k, "n_patients": S.patient.nunique(), "n_cases": len(S), "relaxed_groups": relaxed,
            "one_class_folds": one_class, "cv_auc": auc_or_nan(S.y.values, pred), "ci_lo": lo, "ci_hi": hi,
            "ref_auc": roc_auc_score(test.y.values, pt), "seconds": round(time.time() - t0, 1)}


def sim(a):
    cases = load_mario()
    pool, test = cases[cases.split == "pool"], cases[cases.split == "test"]
    tag = f"sim__{a.method}__k{a.k}__p{a.patients}" + ("__shuffled" if a.shuffle else "")
    os.makedirs(OUT, exist_ok=True)
    if a.method == "logreg":
        from joblib import Parallel, delayed
        model = mario_logreg()
        rows = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_draw)(model, cases, pool, test, a.k, a.patients, d, a.shuffle)
                                                  for d in range(a.draws))
    else:
        model, rows = LoraModel(), []
        for d in range(a.draws):
            rows.append(one_draw(model, cases, pool, test, a.k, a.patients, d, a.shuffle))
            r = rows[-1]
            print(time.strftime("%H:%M:%S"), f"{tag} draw {d}: cv AUC {r['cv_auc']:.3f} ({r['ci_lo']:.2f}-{r['ci_hi']:.2f}), "
                  f"reference {r['ref_auc']:.3f}, {r['seconds']:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, tag + ".csv"), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, tag + ".csv"), index=False)
    print(f"{tag}: {len(df)} draws, cv AUC {df.cv_auc.mean():.3f}, reference {df.ref_auc.mean():.3f}, "
          f"one-class folds {int(df.one_class_folds.sum())}", flush=True)


def evaluate(a):
    S = pd.read_csv(a.cases)
    assert {"case_id", "patient", "y", "img_a", "img_b"} <= set(S.columns)
    S["y"] = S.y.astype(int)
    if a.method == "logreg":
        import torch
        from torch.utils.data import DataLoader
        from extract_features import MODELS, Images, build
        paths = sorted(set(S.img_a) | set(S.img_b))
        m, f, mean, std, minmax = build("mirage_l")
        m = m.cuda().eval()
        dl = DataLoader(Images(paths, MODELS["mirage_l"][1], mean, std, minmax), batch_size=16, num_workers=4)
        with torch.no_grad():
            F = np.concatenate([f(x.cuda()).float().cpu().numpy() for x in dl])
        model = LogregModel(F, {p: i for i, p in enumerate(paths)})
    else:
        model = LoraModel()
    pred, one_class, _ = cross_validate(model, S, 0)
    lo, hi = patient_bootstrap(S.reset_index(drop=True), pred, 0)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"eval__{a.name}__{a.method}")
    pd.DataFrame({"case_id": S.case_id.values, "patient": S.patient.values, "y": S.y.values, "p1": pred}).to_csv(out + ".csv", index=False)
    res = {"cases": len(S), "patients": int(S.patient.nunique()), "per_class": np.bincount(S.y).tolist(), "method": a.method,
           "cv_auc": auc_or_nan(S.y.values, pred), "ci_lo": lo, "ci_hi": hi, "one_class_folds": one_class}
    json.dump(res, open(out + ".json", "w"), indent=1)
    print(res)


def report(a):
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "sim__*.csv"))):
        df = pd.read_csv(f)
        d = df.cv_auc - df.ref_auc
        rows.append({"file": os.path.basename(f)[5:-4], "draws": len(df), "patients": df.n_patients.mean(),
                     "ref_auc": df.ref_auc.mean(), "cv_auc": df.cv_auc.mean(), "diff_mean": d.mean(),
                     "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5),
                     "ci_width": (df.ci_hi - df.ci_lo).mean(),
                     "ci_has_ref": ((df.ci_lo <= df.ref_auc) & (df.ref_auc <= df.ci_hi)).mean(),
                     "ci_above_half": (df.ci_lo > 0.5).mean(), "one_class_folds": int(df.one_class_folds.sum())})
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(s.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sim", "eval", "report"])
    ap.add_argument("--method", choices=["logreg", "lora"], default="logreg")
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--patients", type=int, default=15)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--cases")
    ap.add_argument("--name", default="lab")
    a = ap.parse_args()
    {"sim": sim, "eval": evaluate, "report": report}[a.mode](a)


if __name__ == "__main__":
    main()
