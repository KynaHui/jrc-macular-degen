"""Trained networks on MARIO B-scan pairs (stage 2, items 3 and 4).

  train_pair.py --arch lora_mirage|lab_scratch|lab_imnet --k 12|25|100|all --seed S [--size 512] [--every 1]

arch
  lora_mirage  MIRAGE-Large, one encoder for both scans, LoRA rank 8 on the attention layers (qkv, proj).
               Input of the head: [before, after, after - before] (global token and mean of patch tokens),
               as in stage 1, then LayerNorm and a linear layer. AdamW, 1e-4 for LoRA, 1e-3 for the head.
  lab_scratch  The lab's 2026 network: two EfficientNet-B5 with separate weights, feature maps joined,
               1 x 1 convolution (to 512 channels), ReLU, average pooling, linear layer. Random start (version A).
  lab_imnet    The same with ImageNet weights (version B, as in the lab's 2023 paper).
               Adam 1e-4, weight decay 1e-5, batch 8, learning rate halved every 20 epochs, 60 epochs.

Task: two classes (reduced against stable or worsened). k labeled cases per class are drawn with
fewshot.draw(pool, k, seed), so seed s gives the same cases as stage 1 draw s. k = all: all pool cases.
Loss: cross-entropy with balanced class weights. Augmentation: horizontal flip and rotation up to 10 degrees,
the same for both scans of a pair (the pair is registered).
The checkpoint with the best AUC on a fixed set of 1,000 validation cases is kept, then evaluated on all test cases.
--fixed-steps 50,100 (lora_mirage): no validation set and no checkpoint choice; the network is tested on all test
cases at each listed step. Rows: results/trained/lora_mirage_fix<step>__k<k>__s<seed>.csv (model lora_mirage_fix<step>).
Writes results/trained/<tag>/{log.txt, val.csv, test_pred.csv, result.json} and results/trained/<tag>.csv
(same columns as results/fewshot/*.csv). Exit code 3: time rule (estimated time over --max-hours after epoch 1).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from extract_features import ROOT, build  # noqa: E402
from fewshot import draw, metrics  # noqa: E402

IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class PairSet(Dataset):
    def __init__(self, df, size, mode, train):
        self.a, self.b, self.y = list(df.img_a), list(df.img_b), df.y.values
        self.size, self.mode, self.train = size, mode, train

    def __len__(self):
        return len(self.a)

    def prep(self, path, flip, ang):
        img = Image.open(path).convert("L").resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None]
        if flip:
            x = x.flip(-1)
        if ang:
            x = TF.rotate(x, ang, interpolation=TF.InterpolationMode.BILINEAR)
        if self.mode == "mirage":
            return (x - x.min()) / (x.max() - x.min() + 1e-6)
        x = x.repeat(3, 1, 1)
        return (x - torch.tensor(IMNET[0]).view(3, 1, 1)) / torch.tensor(IMNET[1]).view(3, 1, 1)

    def __getitem__(self, i):
        flip, ang = (random.random() < 0.5, random.uniform(-10, 10)) if self.train else (False, 0.0)
        return self.prep(self.a[i], flip, ang), self.prep(self.b[i], flip, ang), int(self.y[i])


class LoraMirage(nn.Module):
    def __init__(self, ncls):
        super().__init__()
        from peft import LoraConfig, inject_adapter_in_model
        m, *_ = build("mirage_l")
        enc = m.model
        for p in enc.parameters():
            p.requires_grad = False
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=r".*encoder\.\d+\.attn\.(qkv|proj)")
        self.enc = inject_adapter_in_model(cfg, enc)
        for n, p in self.enc.named_parameters():
            p.requires_grad = "lora_" in n
        self.head = nn.Sequential(nn.LayerNorm(6144), nn.Dropout(0.1), nn.Linear(6144, ncls))

    def feat(self, x):
        t = self.enc({"bscan": x})
        return torch.cat([t[:, -1], t[:, :-1].mean(1)], 1)

    def forward(self, a, b):
        fa, fb = self.feat(a), self.feat(b)
        return self.head(torch.cat([fa, fb, fb - fa], 1))


class LabNet(nn.Module):
    def __init__(self, ncls, pretrained):
        super().__init__()
        import timm
        mk = lambda: timm.create_model("tf_efficientnet_b5.in1k", pretrained=pretrained, num_classes=0, global_pool="")
        self.ea, self.eb = mk(), mk()
        self.mix = nn.Sequential(nn.Conv2d(2 * self.ea.num_features, 512, 1), nn.ReLU(inplace=True))
        self.fc = nn.Linear(512, ncls)

    def forward(self, a, b):
        z = self.mix(torch.cat([self.ea.forward_features(a), self.eb.forward_features(b)], 1))
        return self.fc(z.mean((2, 3)))


@torch.no_grad()
def predict(net, dl):
    net.eval()
    P = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for a, b, _ in dl:
            P.append(torch.softmax(net(a.cuda(non_blocking=True), b.cuda(non_blocking=True)).float(), 1).cpu().numpy())
    net.train()
    return np.concatenate(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["lora_mirage", "lab_scratch", "lab_imnet"])
    ap.add_argument("--k", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--every", type=int, default=1, help="use every n-th pool case (k = all only)")
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing (used after an out-of-memory error)")
    ap.add_argument("--fixed-steps", default="", help="e.g. 50,100: no validation set; test at these steps (lora_mirage only)")
    a = ap.parse_args()
    fixed = sorted(int(s) for s in a.fixed_steps.split(",")) if a.fixed_steps else []
    assert not fixed or a.arch == "lora_mirage", "--fixed-steps is for lora_mirage only"
    tag = f"{a.arch}{'_fixed' if fixed else ''}__k{a.k}__s{a.seed}" + (f"__px{a.size}" if a.size != 512 else "") + (f"__every{a.every}" if a.every > 1 else "")
    out = os.path.join(ROOT, "results", "trained", tag)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def say(s):
        line = time.strftime("%H:%M:%S ") + s
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    cases = pd.read_csv(os.path.join(ROOT, "index", "mario_cases.csv"))
    cases = cases[cases.label_two.notna()].reset_index(drop=True)
    cases["y"] = cases.label_two.astype(int)
    pool, val, test = (cases[cases.split == s] for s in ("pool", "val", "test"))
    assert not (set(pool.patient) & set(val.patient)) and not (set(pool.patient) & set(test.patient))
    assert not (set(val.patient) & set(test.patient))
    if a.k == "all":
        tr = pool.iloc[:: a.every]
    else:
        idx, relaxed = draw(pool, int(a.k), a.seed)
        tr = cases.loc[idx]
    vsub = pd.concat([val[val.y == c].sample(n=int(round(1000 * (val.y == c).mean())), random_state=0) for c in (0, 1)])
    ncls = 2
    counts = np.bincount(tr.y.values, minlength=ncls)
    w = torch.tensor(len(tr) / (ncls * counts), dtype=torch.float32).cuda()
    say(f"{tag}: train {len(tr)} cases {counts.tolist()}, val subset {len(vsub)}, test {len(test)}, size {a.size}, every {a.every}")

    mode = "mirage" if a.arch == "lora_mirage" else "imnet"
    if a.arch == "lora_mirage":
        net = LoraMirage(ncls).cuda()
        lora = [p for n, p in net.enc.named_parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": lora, "lr": 1e-4}, {"params": net.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
        bs = 16
        steps_per_epoch = math.ceil(len(tr) / bs)
        total = 3 * steps_per_epoch if a.k == "all" else 300
        eval_every = 250 if a.k == "all" else 25
        sched = None
    else:
        net = LabNet(ncls, pretrained=a.arch == "lab_imnet").cuda()
        if a.ckpt:
            net.ea.set_grad_checkpointing(True); net.eb.set_grad_checkpointing(True)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-5)
        bs = 8
        steps_per_epoch = math.ceil(len(tr) / bs)
        total = 60 * steps_per_epoch
        eval_every = steps_per_epoch if a.k == "all" else 5 * steps_per_epoch
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20 * steps_per_epoch, gamma=0.5)
    if fixed:
        total = max(fixed)
    ntrain = sum(p.numel() for p in net.parameters() if p.requires_grad)
    say(f"trainable parameters {ntrain:,}; batch {bs}; steps {total} ({steps_per_epoch} per epoch); validation every {eval_every}")

    dl_tr = DataLoader(PairSet(tr, a.size, mode, True), batch_size=bs, shuffle=True, drop_last=len(tr) > bs,
                       num_workers=a.workers, pin_memory=True, persistent_workers=True)
    dl_v = DataLoader(PairSet(vsub, a.size, mode, False), batch_size=32, num_workers=a.workers, pin_memory=True)
    dl_te = DataLoader(PairSet(test, a.size, mode, False), batch_size=32, num_workers=a.workers, pin_memory=True)

    best, step, t0, vrows = -1.0, 0, time.time(), []
    ck = os.path.join(out, "best.pt")
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    net.train()
    while step < total:
        for xa, xb, y in dl_tr:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(xa.cuda(non_blocking=True), xb.cuda(non_blocking=True))
            loss = Fn.cross_entropy(logits.float(), y.cuda(), weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            step += 1
            if fixed:
                # no validation set and no checkpoint choice (procedure for a small labeled set)
                if step in fixed:
                    P = predict(net, dl_te)
                    r = metrics(test.y.values, P)
                    pd.DataFrame({"case_id": test.case_id.values, "y": test.y.values, "p1": P[:, 1]}).to_csv(
                        os.path.join(out, f"test_pred_step{step}.csv"), index=False)
                    pd.DataFrame([{"dataset": "mario", "task": "two", "model": f"lora_mirage_fix{step}", "method": "finetune",
                                   "n_classes": ncls, "phase": "test", "k": a.k, "seed": a.seed, "C": None,
                                   "relaxed_groups": relaxed if a.k != "all" else None, "n_train": len(tr), **r}]
                                 ).to_csv(os.path.join(ROOT, "results", "trained", f"lora_mirage_fix{step}__k{a.k}__s{a.seed}.csv"), index=False)
                    say(f"step {step}/{total} loss {float(loss):.3f} test AUC {r['auc']:.3f} balanced accuracy {r['bacc']:.3f} "
                        f"{time.time() - t0:.0f}s")
                if step >= total:
                    break
                continue
            if step % eval_every == 0 or step == total:
                P = predict(net, dl_v)
                r = metrics(vsub.y.values, P)
                vrows.append({"step": step, "epoch": step / steps_per_epoch, "loss": float(loss), **r})
                pd.DataFrame(vrows).to_csv(os.path.join(out, "val.csv"), index=False)
                if r["auc"] > best:
                    best = r["auc"]
                    torch.save({n: p.detach().cpu() for n, p in net.state_dict().items()
                                if n in trainable or a.arch != "lora_mirage"}, ck)
                el = time.time() - t0
                say(f"step {step}/{total} epoch {step / steps_per_epoch:.2f} loss {float(loss):.3f} val AUC {r['auc']:.3f} "
                    f"(best {best:.3f}) {el:.0f}s")
                if a.k == "all" and a.arch != "lora_mirage" and len(vrows) == 1:
                    est = el / step * total / 3600
                    say(f"time rule: estimated {est:.1f} h for {total} steps (limit {a.max_hours} h)")
                    if est > a.max_hours:
                        sys.exit(3)
            if step >= total:
                break
    if fixed:
        say("done (fixed steps)")
        return
    sd = torch.load(ck)
    net.load_state_dict(sd, strict=False)
    P = predict(net, dl_te)
    r = metrics(test.y.values, P)
    pd.DataFrame({"case_id": test.case_id.values, "y": test.y.values, "p1": P[:, 1]}).to_csv(os.path.join(out, "test_pred.csv"), index=False)
    best_row = max(vrows, key=lambda v: v["auc"])
    res = {"tag": tag, "arch": a.arch, "k": a.k, "seed": a.seed, "size": a.size, "every": a.every, "n_train": len(tr),
           "best_step": best_row["step"], "val_auc": best_row["auc"], **{f"test_{k}": v for k, v in r.items()},
           "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    pd.DataFrame([{"dataset": "mario", "task": "two", "model": a.arch, "method": "finetune", "n_classes": ncls,
                   "phase": "test", "k": a.k, "seed": a.seed, "C": None, "relaxed_groups": None, "n_train": len(tr), **r}]
                 ).to_csv(os.path.join(ROOT, "results", "trained", f"{tag}.csv"), index=False)
    os.remove(ck)
    say(f"done: test AUC {r['auc']:.3f}, balanced accuracy {r['bacc']:.3f}, macro-F1 {r['f1']:.3f}")


if __name__ == "__main__":
    main()
