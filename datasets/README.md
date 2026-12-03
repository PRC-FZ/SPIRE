# Datasets

This folder contains the directory layout, the exact `trainval.txt` and `test.txt` lists used in
the paper, and the first numbered image and its mask from each dataset.
For training or benchmark evaluation, download each complete dataset and place it in the matching
`images/` and `masks/` folders.

---

## Layout

```
datasets/
├── IRSTD-1k/
│   ├── images/          ← put IRSTD-1k images here   (*.png)
│   ├── masks/           ← put the matching masks here (*.png, same stem)
│   ├── trainval.txt     ← 800 image ids
│   └── test.txt         ← 201 image ids
├── NUAA-SIRST/
│   ├── images/
│   ├── masks/
│   ├── trainval.txt     ← 213 image ids
│   └── test.txt         ← 214 image ids
└── NUDT-SIRST/
    ├── images/
    ├── masks/
    ├── trainval.txt     ← 663 image ids
    └── test.txt         ← 664 image ids
```

| Dataset | Example image | Matching mask |
|---|---|---|
| IRSTD-1k | [XDU0.png](IRSTD-1k/images/XDU0.png) | [XDU0.png](IRSTD-1k/masks/XDU0.png) |
| NUAA-SIRST | [Misc_1.png](NUAA-SIRST/images/Misc_1.png) | [Misc_1.png](NUAA-SIRST/masks/Misc_1.png) |
| NUDT-SIRST | [000001.png](NUDT-SIRST/images/000001.png) | [000001.png](NUDT-SIRST/masks/000001.png) |

Git ignores additional image and mask files placed in these folders.

---

## Split summary

| Dataset | Total images | trainval | test | Input size used | Image size |
|---------|-------------:|---------:|-----:|----------------:|-----------:|
| IRSTD-1k | 1001 | 800 | 201 | 512 | 512 × 512 |
| NUAA-SIRST | 427 | 213 | 214 | 512 | 256 × 256 |
| NUDT-SIRST | 1327 | 663 | 664 | 256 | 256 × 256 |

All images are resized to the "input size" with bilinear interpolation; masks with nearest-neighbour.
Normalisation is always ImageNet mean/std.

> **Do not re-split.** Every number in the paper (and in `README.md`) was produced with these exact
> `trainval.txt` / `test.txt` files. Changing the split makes the results incomparable.

---

## File naming

- One `.png` per sample in `images/`, one corresponding `.png` in `masks/`.
- Both files must share the **same stem** as the id listed in `trainval.txt` / `test.txt`.
- Example: id `XDU0` → `images/XDU0.png` and `masks/XDU0.png`.
- Keep the original grayscale masks. Evaluation treats values `> 127` as foreground.

If your copy of the data uses a different mask suffix (e.g. `XDU0_mask.png`),
rename the files or create symbolic links so that the stems match.

---

## Where to download

| Dataset | Images | Released with | Reference |
|---------|-------:|---------------|-----------|
| **IRSTD-1k** | 1001 | DNANet — *Dense Nested Attention Network for Infrared Small Target Detection* (TIP 2023) | <https://github.com/XinyiYing/DNANet> |
| **NUAA-SIRST** | 427 | ACM — *Asymmetric Contextual Modulation for Infrared Small Target Detection* (WACV 2021) | <https://github.com/YimianDai/sirst> |
| **NUDT-SIRST** | 1327 | NUDT synthetic benchmark, widely distributed with IRSTD toolboxes | see the release page of the corresponding paper |

> Links are provided for convenience; please follow each dataset's own licence and citation
> requirements.

---

## Sanity check

After copying the images in, verify the layout:

```bash
python evaluate.py --dataset IRSTD-1k --root datasets
```

Expected for the released checkpoint:

```
  mIoU 74.33   nIoU 69.12   Pd 93.94   Fa 8.62
```

If you see a `FileNotFoundError` naming `images/...` or `masks/...`, the stem or the folder
name does not match the split file.
