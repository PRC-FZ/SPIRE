#!/usr/bin/env python3
"""Evaluate a SPIRE-Net checkpoint on the official test split.

Metrics follow the paper protocol exactly:
    ImageNet normalisation · 512/512/256 · threshold logits > 0 · batch = 1
    mIoU  : dataset-level intersection / union
    nIoU  : mean of per-image IoU
    Pd    : matched targets / all targets (8-connected components, centroid distance < 3 px)
    Fa    : unmatched predicted-component pixels per 1e6 evaluated pixels

Usage
-----
python evaluate.py --dataset IRSTD-1k --root datasets
python evaluate.py --dataset NUDT-SIRST --root datasets --weights weights/NUDT-SIRST.pth.tar
"""
import argparse
import importlib
import json
import os

import numpy as np
import torch
from PIL import Image

from model.load_param_data import load_param
from model.metric import mIoU, PD_FA

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZES = {"IRSTD-1k": 512, "NUAA-SIRST": 512, "NUDT-SIRST": 256}


def build_model(name, num_blocks, nb_filter):
    module = importlib.import_module(f"model.{name}")
    cls = getattr(module, name)
    return cls(num_classes=1, input_channels=3, num_blocks=num_blocks, nb_filter=nb_filter)


def load_ids(root, dataset):
    path = os.path.join(root, dataset, "test.txt")
    with open(path, encoding="utf-8-sig") as fh:
        ids = [line.strip() for line in fh if line.strip()]
    if not ids:
        raise RuntimeError(f"empty test list: {path}")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="IRSTD-1k",
                    choices=["IRSTD-1k", "NUAA-SIRST", "NUDT-SIRST"])
    ap.add_argument("--root", default="datasets",
                    help="dataset root, expects <root>/<dataset>/{images,masks,test.txt}")
    ap.add_argument("--model", choices=["SPIRENet_CF"], default="SPIRENet_CF")
    ap.add_argument("--weights", default=None,
                    help="checkpoint path (default: weights/<dataset>.pth.tar)")
    ap.add_argument("--base-size", type=int, default=None,
                    help="input size (default: 512 for IRSTD-1k/NUAA-SIRST, 256 for NUDT-SIRST)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json", default=None, help="optional path to dump metrics as JSON")
    args = ap.parse_args()

    size = args.base_size or SIZES[args.dataset]
    weights = args.weights or os.path.join("weights", f"{args.dataset}.pth.tar")
    ds_dir = os.path.join(args.root, args.dataset)

    if not os.path.isfile(weights):
        raise FileNotFoundError(f"checkpoint not found: {weights}")
    if not os.path.isdir(ds_dir):
        raise FileNotFoundError(
            f"dataset directory not found: {ds_dir}\n"
            f"expected <root>/<dataset>/images, <root>/<dataset>/masks, <root>/<dataset>/test.txt")

    # ---------------- model ----------------
    nb_filter, num_blocks = load_param("three", "resnet_34")
    net = build_model(args.model, num_blocks, nb_filter)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    net.load_state_dict(state, strict=True)
    net.to(args.device).eval()
    print(f"model   : {args.model}")
    print(f"weights : {weights}")
    print(f"data    : {ds_dir}  (size {size})")

    # ---------------- evaluation ----------------
    ids = load_ids(args.root, args.dataset)

    # 友好的缺图提示：数据集骨架随仓库提供，但图片需自行下载
    probe = ids[0]
    missing = [p for p in (os.path.join(ds_dir, "images", probe + ".png"),
                           os.path.join(ds_dir, "masks", probe + ".png"))
               if not os.path.isfile(p)]
    if missing:
        raise SystemExit(
            "\n[evaluate] 找不到图片文件：\n  " + "\n  ".join(missing) + "\n\n"
            f"数据集骨架和划分文件已随仓库提供（{ds_dir}），但图片需要自行下载后放入：\n"
            f"  {os.path.join(ds_dir, 'images')}/<id>.png\n"
            f"  {os.path.join(ds_dir, 'masks')}/<id>.png\n"
            "来源、命名规则与划分统计见 datasets/README.md。")

    miou_m, pd_fa = mIoU(1), PD_FA(size)
    ious = []

    with torch.no_grad():
        for i, name in enumerate(ids, 1):
            img = Image.open(os.path.join(ds_dir, "images", name + ".png")).convert("RGB")
            msk = Image.open(os.path.join(ds_dir, "masks", name + ".png"))
            img = img.resize((size, size), Image.BILINEAR)
            msk = msk.resize((size, size), Image.NEAREST)

            arr = np.asarray(img, dtype=np.float32) / 255.0
            ten = torch.from_numpy(
                np.ascontiguousarray(((arr - MEAN) / STD).transpose(2, 0, 1))
            ).float()[None].to(args.device)
            lab = torch.from_numpy(
                (np.asarray(msk, dtype=np.float32) > 127).astype(np.float32)
            )[None, None].to(args.device)

            pred = net(ten)
            if isinstance(pred, (list, tuple)):
                pred = pred[-1]

            miou_m.update(pred, lab)
            pd_fa.update(pred, lab)

            p = (pred > 0).float().view(-1)
            l = lab.view(-1)
            inter = (p * l).sum().item()
            union = (p + l - p * l).sum().item()
            ious.append(inter / union if union > 0 else 0.0)

            if i % 100 == 0:
                print(f"  {i}/{len(ids)}", flush=True)

    _, miou = miou_m.get()
    fa1e5, pd = pd_fa.get(len(ids))
    result = {
        "model": args.model,
        "dataset": args.dataset,
        "size": size,
        "n_images": len(ids),
        "mIoU": round(float(miou) * 100, 2),
        "nIoU": round(float(np.mean(ious)) * 100, 2),
        "Pd": round(float(pd), 2),
        "Fa": round(float(fa1e5) * 10, 2),
    }

    print("\n" + "-" * 52)
    print(f"  mIoU {result['mIoU']:.2f}   nIoU {result['nIoU']:.2f}   "
          f"Pd {result['Pd']:.2f}   Fa {result['Fa']:.2f}")
    print("-" * 52)

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        print("saved:", args.json)


if __name__ == "__main__":
    main()
