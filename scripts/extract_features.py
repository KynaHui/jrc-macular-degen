"""Computes fixed features of every image of a dataset with one pretrained model.

  extract_features.py --dataset mario|drac --model NAME

Reads   index/<dataset>_images.txt   (one image path per line, written by the index script)
Writes  features/<dataset>/<model>.npy   (float32, one row per line of the image list, same order)
        features/<dataset>/<model>.json  (settings and the image count)
Weights stay fixed. The gray image is copied into three channels (MIRAGE takes one channel).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    # name: (loader, input size)
    "dinov3_l_lvd": ("timm:vit_large_patch16_dinov3.lvd1689m", 512),
    "dinov3_l_sat": ("timm:vit_large_patch16_dinov3.sat493m", 512),
    "dinov2_l": ("timm:vit_large_patch14_dinov2.lvd142m", 518),
    "effb5_in1k": ("timm:tf_efficientnet_b5.in1k", 456),
    "biomedclip": ("openclip:hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", 224),
    "mirage_l": ("mirage:j-morano/MIRAGE-Large", 512),
    # stage 3: RETFound (gated on Hugging Face; needs a login with access). Native input size 224.
    "retfound_oct": ("retfound:YukunZhou/RETFound_mae_natureOCT", 224),
    "retfound_cfp": ("retfound:YukunZhou/RETFound_mae_natureCFP", 224),
    "retfound_dinov2": ("retfound:YukunZhou/RETFound_dinov2_meh", 224),
}


def load_retfound(ref):
    """RETFound weights into a timm ViT-L. RETFound's own loader (main_finetune.py) uses strict=False,
    so here every encoder tensor must be found in the file with the same shape."""
    import timm
    from huggingface_hub import hf_hub_download
    name = ref.split("/")[1]
    ck = torch.load(hf_hub_download(ref, name + ".pth"), map_location="cpu", weights_only=False)
    if "teacher" in ck:  # DINOv2 version
        sd = {k.replace("backbone.", ""): v for k, v in ck["teacher"].items() if k.startswith("backbone.")}
        m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False, num_classes=0, img_size=224)
    else:  # MAE version
        sd = ck["model"]
        m = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0)
    sd = {k.replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2."): v for k, v in sd.items()}
    own = m.state_dict()
    if sd["pos_embed"].shape != own["pos_embed"].shape:
        from timm.layers import resample_abs_pos_embed
        g = int(round((own["pos_embed"].shape[1] - 1) ** 0.5))
        sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], (g, g), num_prefix_tokens=1)
    sd = {k: v for k, v in sd.items() if k in own}
    missing = [k for k in own if k not in sd or sd[k].shape != own[k].shape]
    assert not missing, ("RETFound weights not found", missing[:10])
    m.load_state_dict(sd, strict=True)
    return m


class Images(Dataset):
    def __init__(self, paths, size, mean, std, minmax):
        self.paths, self.size, self.minmax = paths, size, minmax
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("L").resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None]
        if self.minmax:  # MIRAGE: one channel, scaled to [0, 1] per image
            x = (x - x.min()) / (x.max() - x.min() + 1e-6)
            return x
        x = x.repeat(3, 1, 1)
        return (x - self.mean) / self.std


def build(name):
    kind, ref = MODELS[name][0].split(":", 1)
    size = MODELS[name][1]
    if kind == "timm":
        import timm
        kw = {"img_size": size} if "vit" in ref else {}
        m = timm.create_model(ref, pretrained=True, num_classes=0, **kw)
        cfg = timm.data.resolve_model_data_config(m)
        if "vit" in ref:
            npre = m.num_prefix_tokens

            def f(x):
                t = m.forward_features(x)
                return torch.cat([t[:, 0], t[:, npre:].mean(1)], 1)
        else:
            f = m
        return m, f, cfg["mean"], cfg["std"], False
    if kind == "retfound":
        m = load_retfound(ref)
        npre = m.num_prefix_tokens

        def f(x):
            t = m.forward_features(x)
            return torch.cat([t[:, 0], t[:, npre:].mean(1)], 1)
        return m, f, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), False
    if kind == "openclip":
        import open_clip
        m, _, pre = open_clip.create_model_and_transforms(ref)
        norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
        return m, (lambda x: m.encode_image(x)), norm.mean, norm.std, False
    if kind == "mirage":
        sys.path.insert(0, os.path.join(ROOT, "third_party", "MIRAGE", "hf"))
        from huggingface_hub import PyTorchModelHubMixin
        from mirage_hf import MIRAGEWrapper

        class MIRAGEhf(MIRAGEWrapper, PyTorchModelHubMixin):
            def __init__(self, input_size=512, patch_size=32, modalities="bscan-slo", size="base"):
                super().__init__(input_size=input_size, patch_size=patch_size, modalities=modalities, size=size)

        m = MIRAGEhf.from_pretrained(ref)
        # from_pretrained loads nothing here: MIRAGEWrapper.load_state_dict passes the file's "model."-prefixed
        # keys to the inner model, and the loader is not strict (found 2026-11-27: 2 of 295 tensors matched).
        # So the weights are loaded directly, with a strict check.
        import glob as _g
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        sd = load_file(_g.glob(os.path.join(snapshot_download(ref), "model.safetensors"))[0])
        torch.nn.Module.load_state_dict(m, sd, strict=True)
        m.model.output_adapters = None
        ng = m.model.num_global_tokens if hasattr(m.model, "num_global_tokens") else 1

        def f(x):
            out = m.model({"bscan": x})
            if isinstance(out, (tuple, list)):
                out = out[0]
            return torch.cat([out[:, -ng:].mean(1), out[:, :-ng].mean(1)], 1)
        return m, f, (0.0,), (1.0,), True
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    paths = [l.strip() for l in open(os.path.join(ROOT, "index", f"{a.dataset}_images.txt")) if l.strip()]
    out_dir = os.path.join(ROOT, "features", a.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{a.model}.npy")
    if os.path.exists(out) and np.load(out, mmap_mode="r").shape[0] == len(paths):
        print("exists", out)
        return
    m, f, mean, std, minmax = build(a.model)
    m = m.cuda().eval()
    size = MODELS[a.model][1]
    dl = DataLoader(Images(paths, size, mean, std, minmax), batch_size=a.batch, num_workers=10, pin_memory=True)
    feats, t0 = [], time.time()
    # MIRAGE runs in full precision. With unloaded (random) weights its half-precision output was wrong;
    # with the loaded weights both agree (cosine 1.000), as for all other models. Kept for safety.
    amp = MODELS[a.model][0].split(":")[0] != "mirage"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for i, x in enumerate(dl):
            feats.append(f(x.cuda(non_blocking=True)).float().cpu().numpy())
            if i % 100 == 0:
                print(f"{a.model} batch {i}/{len(dl)}  {time.time() - t0:.0f}s", flush=True)
    F = np.concatenate(feats).astype(np.float32)
    assert F.shape[0] == len(paths) and np.isfinite(F).all(), (F.shape, len(paths))
    np.save(out, F)
    json.dump({"model": a.model, "loader": MODELS[a.model][0], "input_size": size, "n_images": len(paths),
               "dim": int(F.shape[1]), "half_precision": amp, "seconds": round(time.time() - t0)}, open(out.replace(".npy", ".json"), "w"), indent=1)
    print("saved", out, F.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
