# NUDT-SIRST

| | |
|---|---|
| Total images | 1327 |
| `trainval.txt` | 663 ids |
| `test.txt` | 664 ids |
| Input size | 256 × 256 |
| Normalisation | ImageNet |

Source: synthetic infrared small-target benchmark released by NUDT; distributed with the
corresponding IRSTD paper. Please follow that release's licence when downloading.

## What to put here

```
NUDT-SIRST/
├── images/       ← 1327 × *.png
├── masks/        ← 1327 × *.png, same stems
├── trainval.txt
└── test.txt
```

Included example (id `000001` in `test.txt`):

```
images/000001.png  ↔  masks/000001.png
```

Masks are binary (`0` / `255`). Any value `> 127` counts as foreground.

## Check

```bash
python evaluate.py --dataset NUDT-SIRST --root datasets
# mIoU 94.44  nIoU 94.45  Pd 98.84  Fa 1.26
```
