| Model | Params | Wall IoU | Ground IoU | Openings found | CPU s / photo | Training step peak | CPU s / step |
|---|---|---|---|---|---|---|---|
| SegFormer-B0 | 3.7M | 0.370 | 0.875 | 6% | 1.04 | 1.0 GB | 1.8 |
| SegFormer-B1 | 13.7M | 0.371 | 0.840 | 6% | 1.33 | 1.3 GB | 3.0 |
| SegFormer-B2 | 27.4M | 0.378 | 0.854 | 6% | 2.56 | 2.8 GB | 9.2 |
| Mask2Former Swin-T | 47.4M | 0.379 | 0.849 | 6% | 2.13 | 4.0 GB | 13.7 |

| Model | House | Surface | IoU | Openings found |
|---|---|---|---|---|
| SegFormer-B0 | Brick house | Walls | 0.406 | 13% |
| SegFormer-B0 | Brick house | Path | 0.843 |  |
| SegFormer-B0 | Old rectory | Walls | 0.457 | 1% |
| SegFormer-B0 | New cottage | Walls | 0.381 | 10% |
| SegFormer-B0 | New cottage | Path | 0.907 |  |
| SegFormer-B0 | Prairie house | Lower walls | 0.235 | 0% |
| SegFormer-B1 | Brick house | Walls | 0.401 | 13% |
| SegFormer-B1 | Brick house | Path | 0.805 |  |
| SegFormer-B1 | Old rectory | Walls | 0.470 | 0% |
| SegFormer-B1 | New cottage | Walls | 0.377 | 12% |
| SegFormer-B1 | New cottage | Path | 0.874 |  |
| SegFormer-B1 | Prairie house | Lower walls | 0.238 | 0% |
| SegFormer-B2 | Brick house | Walls | 0.405 | 12% |
| SegFormer-B2 | Brick house | Path | 0.876 |  |
| SegFormer-B2 | Old rectory | Walls | 0.494 | 0% |
| SegFormer-B2 | New cottage | Walls | 0.378 | 13% |
| SegFormer-B2 | New cottage | Path | 0.832 |  |
| SegFormer-B2 | Prairie house | Lower walls | 0.235 | 0% |
| Mask2Former Swin-T | Brick house | Walls | 0.394 | 10% |
| Mask2Former Swin-T | Brick house | Path | 0.871 |  |
| Mask2Former Swin-T | Old rectory | Walls | 0.504 | 1% |
| Mask2Former Swin-T | New cottage | Walls | 0.385 | 12% |
| Mask2Former Swin-T | New cottage | Path | 0.827 |  |
| Mask2Former Swin-T | Prairie house | Lower walls | 0.235 | 0% |
