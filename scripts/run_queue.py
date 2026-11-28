"""Runs the GPU part of stage 2 one job after another, applying the plan's rules.

  run_queue.py

Queue: local change features (MIRAGE, DINOv3) -> LoRA on MIRAGE (k = 12, 25, 100 with seeds 0-4, then all labels)
       -> lab network version A and B (k = 25, 100 with seeds 0-4) -> version A and B with all labels.
Rules:
  * a job whose result file exists is skipped (the queue can be started again after a stop);
  * out of memory: run again with gradient checkpointing;
  * time rule (lab network, all labels): if the estimate after epoch 1 is over 12 h, run again at input 384;
    if still over 12 h, at input 384 with every second pool case.
Progress: results/trained/queue.log.
"""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TR = os.path.join(ROOT, "results", "trained")
PY = [sys.executable, "-I"]
QLOG = os.path.join(TR, "queue.log")
ENV = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def say(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    open(QLOG, "a").write(line + "\n")


def run(cmd, logname):
    say("start " + " ".join(cmd[2:]))
    with open(os.path.join(TR, logname), "w") as out:
        r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
    txt = open(os.path.join(TR, logname)).read()
    status = "ok" if r.returncode == 0 else "slow" if r.returncode == 3 else "oom" if "OutOfMemoryError" in txt else "error"
    say(f"end {status} ({logname})")
    return status


def train(arch, k, seed):
    if glob.glob(os.path.join(TR, f"{arch}__k{k}__s{seed}*.csv")):
        return
    tries = [[]]
    extra, ck = [], []
    while True:
        st = run(PY + [os.path.join(HERE, "train_pair.py"), "--arch", arch, "--k", str(k), "--seed", str(seed)] + extra + ck,
                 f"stdout_{arch}__k{k}__s{seed}.log")
        if st == "oom" and not ck:
            ck = ["--ckpt"]
        elif st == "slow" and not extra:
            extra = ["--size", "384"]
        elif st == "slow" and extra == ["--size", "384"]:
            extra = ["--size", "384", "--every", "2"]
        else:
            if st != "ok":
                say(f"{arch} k={k} seed={seed}: {st}, left for the person running the queue")
            return


def main():
    os.makedirs(TR, exist_ok=True)
    for m in ["mirage_l", "dinov3_l_lvd"]:
        if not os.path.exists(os.path.join(ROOT, "features", "mario", f"{m}__localdiff.npy")):
            run(PY + [os.path.join(HERE, "extract_localdiff.py"), "--model", m], f"stdout_localdiff_{m}.log")
    for k in [12, 25, 100]:
        for s in range(5):
            train("lora_mirage", k, s)
    train("lora_mirage", "all", 0)
    for arch in ["lab_scratch", "lab_imnet"]:
        for k in [25, 100]:
            for s in range(5):
                train(arch, k, s)
    for arch in ["lab_scratch", "lab_imnet"]:
        train(arch, "all", 0)
    subprocess.run(PY + [os.path.join(HERE, "summarize.py")], cwd=ROOT, stdout=subprocess.DEVNULL)
    say("QUEUE DONE")


if __name__ == "__main__":
    main()
