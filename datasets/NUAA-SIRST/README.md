# NUAA-SIRST

| | |
|---|---|
| Total images | 427 |
| `trainval.txt` | 213 ids |
| `test.txt` | 214 ids |
| Input size | 512 × 512 |
| Normalisation | ImageNet |

Source: released with **ACM** — *Asymmetric Contextual Modulation for Infrared Small Target
Detection*, WACV 2021. Reference repo: <https://github.com/YimianDai/sirst>

## What to put here

```
NUAA-SIRST/
├── images/       ← 427 × *.png
├── masks/        ← 427 × *.png, same stems
├── trainval.txt
└── test.txt
```

Included example (id `Misc_1` in `test.txt`):

```
images/Misc_1.png  ↔  masks/Misc_1.png
```

> The original NUAA-SIRST release sometimes ships masks as `Misc_422_mask.png`.
> Rename to `Misc_422.png` (or symlink) so the stems match.

Masks are binary (`0` / `255`). Any value `> 127` counts as foreground.

## Check

```bash
python evaluate.py --dataset NUAA-SIRST --root datasets
# mIoU 78.07  nIoU 75.19  Pd 96.20  Fa 10.12
```
