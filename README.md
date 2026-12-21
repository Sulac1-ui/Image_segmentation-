# PropTech Auto-HDR Photo Studio

End-to-end, production-ready Computer Vision studio for **Real Estate photography** (Airbnb / Zillow style): transforms tilted, backlit property photos into straight, balanced HDR images with **authentic halo-free sky refinishing**—served in a slim **ONNX-only Docker container** (no PyTorch in production).

```mermaid
flowchart LR
    In["Property Photo"] --> S1["1. SegFormer-B0 (ONNX)\nADE20K Masks: sky, window, wall, building"]
    S1 --> S2["2. Mask-Guided Straightening\nLSD + Structural Filter + Zero-Border Crop"]
    S1 --> S3["3. Hybrid HDR + Authentic Sky Refinishing\nExposure Fusion / Zero-DCE++ ONNX\n+ RGB-Guided Filter Sky Matting"]
    S2 --> S3
    S3 --> Out["FastAPI + Built-in Studio UI\nBefore/After Slider · Mask Overlay · Latency"]
```

## Key Engineering Highlights
* **Vision Transformer Segmentation (`SegFormer-B0`, ADE20K):** Exported from Hugging Face PyTorch to a self-contained **14.6 MB ONNX** model (`max_diff = 3.4e-5` vs. PyTorch).
* **Authentic Sky Refinishing (MLS-Compliant):** Keeps the **real original sky** (clouds & lighting direction) instead of fake replacement. Refines SegFormer's coarse `128×128` sky logits with a vectorized **3-channel RGB-Guided Filter** to eliminate roofline/tree halos and guarantee zero building spill.
* **Mask-Guided Straightening:** Filters OpenCV LSD line segments to SegFormer's `wall`/`building`/`windowpane`/`door` mask (so diagonal furniture/trees don't bias the horizon), estimates length-weighted median tilt, and crops to the exact largest inscribed rectangle (zero black borders).
* **Hybrid HDR Enhancement:** Supports both **Mask-Guided Mertens Exposure Fusion** and **Zero-DCE++ Neural Curve Estimation** (`48.2 KB` ONNX), protecting `sky`/`windowpane` highlights from clipping.
* **Slim Multi-Stage ONNX Docker:** Excludes PyTorch from the runtime image so it builds fast and deploys cleanly to Render, Hugging Face Spaces, or Docker Desktop.

## Measured Benchmarks (Apple M4 CPU, `scripts/run_benchmarks.py`)

### 1. PyTorch vs. ONNX Runtime Latency (`SegFormer-B0`, 512×512)
| Runtime | p50 (ms) | p95 (ms) | Throughput (img/s) | Speedup |
|---|---:|---:|---:|---:|
| PyTorch (CPU) | 194.18 | 197.94 | 5.14 | 1.00× |
| **ONNX Runtime (CPU)** | **131.36** | **135.00** | **7.63** | **1.48×** |

### 2. HDR Enhancement Quality (Underexposed ADE20K Property Scenes)
| Method | PSNR (dB) | SSIM | RMS Contrast |
|---|---:|---:|---:|
| Raw Underexposed Baseline | 14.71 | 0.6527 | 23.58 |
| Mask-Guided Exposure Fusion | 16.17 | 0.8247 | 22.23 |
| **Zero-DCE++ Neural (ONNX)** | **21.67** | **0.8955** | **26.23** |

### 3. Segmentation & Straightening Accuracy
* **ADE20K Real-Estate Semantic mIoU** (`wall`, `building`, `sky`, `floor`, `ceiling`, `windowpane`): **`0.5596`**
* **Known-Tilt Straightening MAE** (`-6.0°` to `+6.0°` stress test): **`0.015°`** (max error **`0.021°`**, zero black border pixels)

All benchmark runs and artifacts are logged to local **MLflow** (`sqlite:///mlflow.db`).

## Exploratory Data Analysis & Error Analysis Notebooks
Pre-executed, GitHub-rendered notebooks (importing directly from `src/proptech_hdr/` with 100% public Hugging Face ADE20K slices):
* **[01_dataset_eda.ipynb](notebooks/01_dataset_eda.ipynb)** — Aspect-ratio profiling, real-estate semantic class imbalance (motivating `2.5×` weighted Cross-Entropy), luminance & sky-vs-interior highlight-clipping audit, and visual ground-truth grid.
* **[02_model_error_analysis.ipynb](notebooks/02_model_error_analysis.ipynb)** — 10-epoch MLflow fine-tuning convergence curve, per-class validation IoU & worst-scene error map, RGB-Guided Filter sky-halo ablation, HDR highlight-protection comparison, straightening tilt & wide-angle `MAD > 2.5°` failure-mode tests, and ONNX `512px`/`384px` latency trade-offs.

```bash
pip install -e ".[dev,export,notebooks]"
jupyter nbconvert --to notebook --execute --inplace notebooks/01_dataset_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_model_error_analysis.ipynb
```

## Quick Start

### Local Development (Python 3.11)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,export]"

# 1. Export SegFormer-B0 & Zero-DCE++ to ONNX + verify numerical parity
python scripts/export_onnx.py

# 2. Run offline unit tests & integration tests
ruff check src tests scripts
pytest -v

# 3. Run Dual Benchmark Suite (writes artifacts/benchmarks/ + logs to MLflow)
python scripts/run_benchmarks.py

# 4. Start Studio UI & FastAPI server
uvicorn proptech_hdr.api.main:app --reload --port 8000
```
Open `http://localhost:8000` for the interactive Before/After Studio UI (or `/docs` for Swagger API docs).

### Docker (Local or Render Deployment)
Make sure `.onnx` models exist in `artifacts/models/` first (`python scripts/export_onnx.py`), then:
```bash
docker compose up --build
# Health check:
curl http://localhost:8000/api/v1/health
```
To deploy on **Render**, connect your repo as a **Docker Web Service**—the `Dockerfile` automatically respects Render's `$PORT` environment variable and exposes `/api/v1/health`.

## Interview Talking Points
1. **Why Guided-Filter Matting after SegFormer?** SegFormer outputs logits at `1/4` resolution (`128×128`), so bilinear upsampling produces visible glowing halos along rooflines and trees. A pure-OpenCV 3-channel RGB-Guided Filter aligns the soft sky alpha matte to full-resolution RGB edges in milliseconds with zero `opencv-contrib` dependency.
2. **Why Mask-Guided Straightening instead of naive Hough/LSD?** Real-estate interiors contain diagonal furniture, stairs, and curtains that corrupt global line-angle estimates. Filtering LSD lines through SegFormer's `structural` mask isolates walls, buildings, and window frames.
3. **Why ONNX-Only Multi-Stage Docker?** Shipping PyTorch in production bloats container images to 3–5 GB and causes OOM/timeouts on container hosts like Render. Isolating PyTorch to `[export]` keeps the runtime container lean and yields a measured `1.48×` CPU latency speedup with `3.4e-5` max output deviation.
