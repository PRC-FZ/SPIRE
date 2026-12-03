# IRSTD-1k

| | |
|---|---|
| Total images | 1001 |
| `trainval.txt` | 800 ids |
| `test.txt` | 201 ids |
| Input size | 512 × 512 |
| Normalisation | ImageNet |

Source: released with **DNANet** — *Dense Nested Attention Network for Infrared Small Target
Detection*, IEEE TIP 2023. Reference repo: <https://github.com/XinyiYing/DNANet>

## What to put here

```
IRSTD-1k/
├── images/       ← 1001 × *.png
├── masks/        ← 1001 × *.png, same stems
├── trainval.txt
└── test.txt
```

Included example (id `XDU0` in `trainval.txt`):

```
images/XDU0.png   ↔  masks/XDU0.png
```

Use the original grayscale masks. Evaluation treats values `> 127` as foreground.

## Check

```bash
python evaluate.py --dataset IRSTD-1k --root datasets
# mIoU 74.33  nIoU 69.12  Pd 93.94  Fa 8.62
```
