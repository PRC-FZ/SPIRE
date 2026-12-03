# Released checkpoints

Three final checkpoints, one per benchmark. All were trained with the same protocol
(ImageNet normalisation, `resize` preprocessing, Adan + cosine, 1500 epochs).

| File | Dataset | Input size | mIoU | nIoU | Pd (%) | Fa (×10⁻⁶) |
|------|---------|-----------:|-----:|-----:|-------:|-----------:|
| `IRSTD-1k.pth.tar` | IRSTD-1k | 512 | 74.32 | 69.11 | 93.94 | 8.62 |
| `NUAA-SIRST.pth.tar` | NUAA-SIRST | 512 | 78.07 | 75.19 | 96.20 | 10.12 |
| `NUDT-SIRST.pth.tar` | NUDT-SIRST | 256 | 94.44 | 94.45 | 98.84 | 1.26 |

Each file is a Python dict:

```python
{
  "epoch": int,
  "state_dict": {...},          # model weights
  "optimizer": ...,             # optimiser state (present but not needed for inference)
  ...
}
```

Load with:

```python
import torch
ckpt = torch.load("weights/IRSTD-1k.pth.tar", map_location="cpu", weights_only=False)
net.load_state_dict(ckpt["state_dict"], strict=True)
```

or simply run `python evaluate.py --dataset IRSTD-1k --root datasets`.

**Note on reproducibility.** The reported numbers are the best single run.
Training is not perfectly stable: over 8 runs on IRSTD-1k the mean is 72.91 ± 0.79
(best 74.32, worst 71.32). See the paper for the full repeat statistics.
