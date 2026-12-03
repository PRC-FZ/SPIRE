# SPIRE-Net

Official PyTorch implementation of **SPIRE-Net** for infrared small-target detection.

SPIRE-Net augments a Res-CBAM U-Net with two lightweight, physically motivated modules:

| Module | Prior | Where | What it does |
|--------|-------|-------|--------------|
| **CrossConv_C0** | spatial / directional | stem, on the raw IR image | four 1-D ramp kernels derived from a single learnable template (LR/RL/TB/BT); a softmax-entropy consensus map modulates the backbone features. **36 learnable parameters.** |
| **FSTE** | frequency | bottleneck (1/4 resolution) | DCT-domain difference-of-Gaussians band-pass with per-image offsets and a learned channel gate. |

---

## Installation

```bash
git clone <this-repo>
cd SPIRE-Net
pip install -r requirements.txt
```

A single CUDA GPU with ≥ 8 GB is sufficient (everything runs at batch = 1 for evaluation).

---

## Data preparation

The repository includes the **directory layout, exact split lists and one example image/mask pair per dataset**.

```
datasets/
├── README.md
├── IRSTD-1k/
│   ├── images/          # ← put the images here  (*.png)
│   ├── masks/           # ← put the masks here   (*.png, same stem)
│   ├── trainval.txt     # 800 ids  (already included)
│   └── test.txt         # 201 ids  (already included)
├── NUAA-SIRST/ ...
└── NUDT-SIRST/ ...
```

For training or benchmark evaluation, download each complete dataset from its official release
and place the files in the matching `images/` and `masks/` folders.
See [`datasets/README.md`](datasets/README.md) for the examples, sources and naming rules.

**Naming rule:** image and mask must share the same stem as the id in the split file.

```
images/XDU0.png   ↔   masks/XDU0.png      (id "XDU0" in trainval.txt)
```

Use the original grayscale masks. Evaluation treats values `> 127` as foreground.

---

## Quick start

```bash
python evaluate.py --dataset IRSTD-1k   --root datasets
python evaluate.py --dataset NUAA-SIRST --root datasets
python evaluate.py --dataset NUDT-SIRST --root datasets
```

Expected:

```
----------------------------------------------------
  mIoU 74.33   nIoU 69.12   Pd 93.94   Fa 8.62
----------------------------------------------------
```

(±0.01 rounding vs. the table above is normal for CUDA non-determinism.)

---

## Training

```bash
# IRSTD-1k / NUAA-SIRST
python train.py --model SPIRENet_CF --dataset IRSTD-1k --root datasets \
                --base_size 512 --crop_size 512 --epochs 1500

# NUDT-SIRST
python train.py --model SPIRENet_CF --dataset NUDT-SIRST --root datasets \
                --base_size 256 --crop_size 256 --epochs 1500
```

Default optimiser is Adan with cosine annealing (`lr = 1e-3`, batch = 4).
Checkpoints and logs are written to `result/<model>/<dataset>/<dataset>_<model>_<timestamp>/`.
If `EXP_BATCH_ID` is set, the path is `result/<EXP_BATCH_ID>/<model>/<dataset>/<dataset>_<model>_<timestamp>/`.

---

## Released checkpoints

| File | Dataset | Input size | mIoU |
|------|---------|-----------:|-----:|
| `weights/IRSTD-1k.pth.tar` | IRSTD-1k | 512 | 74.32 |
| `weights/NUAA-SIRST.pth.tar` | NUAA-SIRST | 512 | 78.07 |
| `weights/NUDT-SIRST.pth.tar` | NUDT-SIRST | 256 | 94.44 |

Each checkpoint is a dict with `state_dict`, `epoch`, and optimiser state.

> The reported value is the **best single run**. Repeated training is not perfectly stable;
> across 8 runs on IRSTD-1k the mean is 72.91 ± 0.79 (best 74.32). See `docs/` for details.

---

## Citation

```bibtex
@article{spirenet,
  title   = {SPIRE-Net: ...},
  author  = {...},
  journal = {...},
  year    = {2026}
}
```

*(to be filled in after publication)*

---

## License

Please add a license file before publishing (e.g. MIT or Apache-2.0).
Third-party datasets are governed by their own licences.
