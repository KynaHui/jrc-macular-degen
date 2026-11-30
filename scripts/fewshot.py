"""Training with few labels on fixed features.

  fewshot.py --dataset mario|drac --task two|three --model NAME[+ld] --method logreg|ncm|self

Reads   index/<dataset>_cases.csv   (case_id, patient, group, split, label_two, label_three, img_a, img_b)
        index/<dataset>_images.txt  and  features/<dataset>/<model>.npy
Writes  results/fewshot/<dataset>__<task>__<model>__<method>.csv, one row per draw.

Procedure (plan, stage 1, step 6):
  * every feature dimension is standardized with mean and std of the pool images (no labels used);
  * pair datasets: input = [before, after, after - before]; then scaled to length 1;
  * a draw takes k cases per class from the pool, at most one case per group (eye and visit pair);
  * logreg: C chosen per k on the validation split (20 draws), then 100 test draws;
  * ncm: cosine similarity to the class means, no setting;
  * self (stage 2): self-training with pseudo-labels on the unlabeled pool cases, C taken from the logreg file;
  * NAME+ld (stage 2): the local change feature of the pair is added to the input;
  * k = "all": logistic regression on all pool cases; "shuffled": the same with shuffled labels.
"""
import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KS = [1, 5, 12, 25, 50, 100]
CS = [0.01, 0.1, 1, 10, 100]
VAL_SEEDS = range(1000, 1020)
TEST_SEEDS = range(100)


def load(dataset, task, model):
    """model "NAME+ld" adds the local change feature (features/<dataset>/NAME__localdiff.npy) to the pair input."""
    local = model.endswith("+ld")
    model = model[:-3] if local else model
    cases = pd.read_csv(os.path.join(ROOT, "index", f"{dataset}_cases.csv"))
    cases["_row"] = np.arange(len(cases))
    cases = cases[cases[f"label_{task}"].notna()].reset_index(drop=True)
    cases["y"] = cases[f"label_{task}"].astype(int)
    assert not (set(cases[cases.split == "pool"].patient) & set(cases[cases.split != "pool"].patient))
    assert not (set(cases[cases.split == "val"].patient) & set(cases[cases.split == "test"].patient))
    paths = [l.strip() for l in open(os.path.join(ROOT, "index", f"{dataset}_images.txt")) if l.strip()]
    row = {p: i for i, p in enumerate(paths)}
    F = np.load(os.path.join(ROOT, "features", dataset, f"{model}.npy")).astype(np.float64)
    assert F.shape[0] == len(paths)
    pair = "img_b" in cases and cases.img_b.notna().all()
    ia = cases.img_a.map(row).values
    pool_rows = set(ia[cases.split.values == "pool"])
    if pair:
        ib = cases.img_b.map(row).values
        pool_rows |= set(ib[cases.split.values == "pool"])
    pr = np.array(sorted(pool_rows))
    mu, sd = F[pr].mean(0), F[pr].std(0) + 1e-6
    F = (F - mu) / sd
    X = np.concatenate([F[ia], F[ib], F[ib] - F[ia]], 1) if pair else F[ia]
    if local:
        L = np.load(os.path.join(ROOT, "features", dataset, f"{model}__localdiff.npy")).astype(np.float64)[cases._row.values]
        lp = L[cases.split.values == "pool"]
        X = np.concatenate([X, (L - lp.mean(0)) / (lp.std(0) + 1e-6)], 1)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return cases, X


def draw(pool, k, seed):
    """k cases per class, at most one per group when possible. Returns indices and a flag."""
    rng = np.random.default_rng(seed)
    idx, relaxed = [], False
    for c in sorted(pool.y.unique()):
        sub = pool[pool.y == c]
        sub = sub.iloc[rng.permutation(len(sub))]
        first = sub.drop_duplicates("group")
        if len(first) >= k:
            take = first.index[:k]
        else:
            relaxed = True
            rest = sub.index.difference(first.index)
            take = list(first.index) + list(rest[: k - len(first)])
        idx += list(take)
    return np.array(idx), relaxed


def scores(method, Xtr, ytr, Xte, C=None, Xu=None):
    classes = np.unique(ytr)
    if method == "self":
        # self-training (stage 2, item 1): fit on the labeled cases; every unlabeled pool case with predicted
        # probability >= 0.9 gets that class as label; fit again on both. Three rounds.
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
        for _ in range(3):
            P = clf.predict_proba(Xu)
            sel = P.max(1) >= 0.9
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(
                np.concatenate([Xtr, Xu[sel]]), np.concatenate([ytr, clf.classes_[P[sel].argmax(1)]]))
        return clf.predict_proba(Xte)
    if method == "logreg":
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xte)
    means = np.stack([Xtr[ytr == c].mean(0) for c in classes])
    means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-12
    s = Xte @ means.T / 0.1
    s = np.exp(s - s.max(1, keepdims=True))
    return s / s.sum(1, keepdims=True)


def metrics(y, P):
    pred = P.argmax(1)
    auc = roc_auc_score(y, P[:, 1]) if P.shape[1] == 2 else roc_auc_score(y, P, multi_class="ovr", average="macro")
    return {"auc": auc, "bacc": balanced_accuracy_score(y, pred), "f1": f1_score(y, pred, average="macro")}


def one(method, X, cases, pool, ev, k, seed, C):
    idx, relaxed = draw(pool, k, seed)
    Xu = X[pool.index.difference(idx)] if method == "self" else None
    P = scores(method, X[idx], cases.y.values[idx], X[ev.index], C, Xu)
    return {"k": k, "seed": seed, "C": C, "relaxed_groups": relaxed, "n_train": len(idx), **metrics(ev.y.values, P)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True, choices=["two", "three", "amd"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True, choices=["logreg", "ncm", "self"])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--shuffles", type=int, default=10, help="number of label shuffles for the control")
    a = ap.parse_args()
    cases, X = load(a.dataset, a.task, a.model)
    pool, val, test = (cases[cases.split == s] for s in ("pool", "val", "test"))
    ncls = cases.y.nunique()
    rows = []
    if a.method == "self":  # same C as logistic regression for each k (chosen there on the validation split)
        lr = pd.read_csv(os.path.join(ROOT, "results", "fewshot", f"{a.dataset}__{a.task}__{a.model}__logreg.csv"))
        lr = lr[lr.phase == "test"]
        C_self = {str(k): float(c) for k, c in lr.groupby("k").C.first().items()}
    for k in KS:
        if pool.groupby("y").size().min() < k:
            print(f"skip k={k}: a class has fewer than {k} pool cases")
            continue
        C = C_self[str(k)] if a.method == "self" else None
        if a.method == "logreg":
            res = {c: np.mean([r["auc"] for r in Parallel(n_jobs=a.jobs)(
                delayed(one)(a.method, X, cases, pool, val, k, s, c) for s in VAL_SEEDS)]) for c in CS}
            C = max(res, key=res.get)
            rows += [{"phase": "val", "k": k, "C": c, "auc": v} for c, v in res.items()]
        rs = Parallel(n_jobs=a.jobs)(delayed(one)(a.method, X, cases, pool, test, k, s, C) for s in TEST_SEEDS)
        rows += [{"phase": "test", **r} for r in rs]
        m = np.mean([r["auc"] for r in rs])
        print(f"{a.dataset} {a.task} {a.model} {a.method} k={k} C={C} test AUC {m:.3f}", flush=True)
    if a.method == "logreg":
        ytr = pool.y.values
        Xp, Xv, Xt = X[pool.index], X[val.index], X[test.index]
        vals = Parallel(n_jobs=5)(delayed(lambda c: metrics(val.y.values, scores("logreg", Xp, ytr, Xv, c))["auc"])(c) for c in CS)
        res = dict(zip(CS, vals))
        rows += [{"phase": "val", "k": "all", "C": c, "auc": v} for c, v in res.items()]
        C = max(res, key=res.get)
        r = metrics(test.y.values, scores("logreg", Xp, ytr, Xt, C))
        rows.append({"phase": "test", "k": "all", "seed": -1, "C": C, "n_train": len(pool), **r})
        # control: shuffles of the pool labels (10 by default; small test sets need more)
        sh = Parallel(n_jobs=a.jobs)(delayed(lambda s: metrics(test.y.values, scores(
            "logreg", Xp, np.random.default_rng(s).permutation(ytr), Xt, C)))(s) for s in range(a.shuffles))
        rows += [{"phase": "test", "k": "shuffled", "seed": s, "C": C, "n_train": len(pool), **m} for s, m in enumerate(sh)]
        r2 = {"auc": float(np.mean([m["auc"] for m in sh]))}
        print(f"all labels: C={C} AUC {r['auc']:.3f} F1 {r['f1']:.3f}; shuffled AUC {r2['auc']:.3f}", flush=True)
    out = os.path.join(ROOT, "results", "fewshot")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.insert(0, "dataset", a.dataset); df.insert(1, "task", a.task); df.insert(2, "model", a.model)
    df.insert(3, "method", a.method); df.insert(4, "n_classes", ncls)
    df.to_csv(os.path.join(out, f"{a.dataset}__{a.task}__{a.model}__{a.method}.csv"), index=False)


if __name__ == "__main__":
    main()
