# PropTech Auto-HDR Benchmark Report

## 1. PyTorch vs. ONNX Runtime Latency (SegFormer-B0 512x512, CPU)
| Runtime | p50 (ms) | p95 (ms) | Throughput (img/s) | Speedup |
|---|---:|---:|---:|---:|
| PyTorch | 194.18 | 197.94 | 5.14 | 1.00x |
| ONNX Runtime | 131.36 | 135.0 | 7.63 | **1.48x** |

## 2. HDR Enhancement Quality (Underexposed Property Scenes)
| Method | PSNR (dB) | SSIM | RMS Contrast |
|---|---:|---:|---:|
| raw_baseline | 14.71 | 0.6527 | 23.58 |
| exposure_fusion | 16.17 | 0.8247 | 22.23 |
| neural_zerodce | 21.67 | 0.8955 | 26.23 |

## 3. Segmentation & Straightening Accuracy
- **ADE20K Real-Estate mIoU** (2 scenes): `0.5596`
- **Straightening MAE** (-6° to +6°): `0.015°` (max `0.021°`)
