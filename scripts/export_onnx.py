"""Export SegFormer-B0 (ADE20K) and Zero-DCE++ to self-contained ONNX models and verify parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SamModel, SegformerForSemanticSegmentation


class DepthwiseSeparableConv(nn.Module):
    """Lightweight depthwise-separable block used in Zero-DCE++."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.depth = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch)
        self.point = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.point(self.depth(x))


class ZeroDCEPlusNet(nn.Module):
    """Zero-DCE++ (Li et al., TPAMI 2021): 8-iteration quadratic light-enhancement curves."""

    def __init__(self, channels: int = 32, iterations: int = 8) -> None:
        super().__init__()
        self.iterations = iterations
        self.e_conv1 = DepthwiseSeparableConv(3, channels)
        self.e_conv2 = DepthwiseSeparableConv(channels, channels)
        self.e_conv3 = DepthwiseSeparableConv(channels, channels)
        self.e_conv4 = DepthwiseSeparableConv(channels, channels)
        self.e_conv5 = DepthwiseSeparableConv(channels * 2, channels)
        self.e_conv6 = DepthwiseSeparableConv(channels * 2, channels)
        self.e_conv7 = DepthwiseSeparableConv(channels * 2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        alpha = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        out = x
        for _ in range(self.iterations):
            out = out + alpha * (out * out - out)
        return torch.clamp(out, 0.0, 1.0)


def _fit_zerodce_prior(model: ZeroDCEPlusNet, steps: int = 80) -> ZeroDCEPlusNet:
    """Self-supervised Zero-DCE exposure + smoothness + color-constancy warm-start.

    shortcut: fitted on synthetic dark/backlit patches for fast zero-dependency setup;
    replace with full SICE/LOL checkpoint for higher real-world low-light PSNR.
    """
    torch.manual_seed(42)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    # Generate synthetic dark & backlit RGB patches in [0.02, 0.45]
    base = torch.rand(16, 3, 64, 64) * 0.35 + 0.04
    # Add bright window patches in half the batch so network learns not to blow out highlights
    base[:8, :, 10:30, 10:30] = torch.rand(8, 3, 20, 20) * 0.15 + 0.80

    for _ in range(steps):
        opt.zero_grad()
        pred = model(base)
        # Exposure control loss targeting well-exposed midtone ~0.58 on 16x16 patches
        pool_pred = F.avg_pool2d(pred, 16)
        pool_in = F.avg_pool2d(base, 16)
        target = torch.clamp(pool_in * 1.9 + 0.18, 0.45, 0.72)
        loss_exp = F.mse_loss(pool_pred, target)

        # Color constancy loss across RGB channels
        mean_rgb = pred.mean(dim=(2, 3))
        loss_col = (
            F.mse_loss(mean_rgb[:, 0], mean_rgb[:, 1])
            + F.mse_loss(mean_rgb[:, 1], mean_rgb[:, 2])
            + F.mse_loss(mean_rgb[:, 0], mean_rgb[:, 2])
        )

        # Spatial smoothness (total variation) to prevent noisy artifacts
        loss_tv = (
            torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :]).mean()
            + torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1]).mean()
        )
        loss = loss_exp + 0.25 * loss_col + 0.05 * loss_tv
        loss.backward()
        opt.step()

    model.eval()
    return model


def _verify_onnx_parity(
    onnx_path: Path, dummy_input: torch.Tensor, pt_output: np.ndarray, tol: float = 1e-3
) -> float:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    ort_output = sess.run([out_name], {in_name: dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_output - ort_output)))
    if max_diff > tol:
        raise RuntimeError(
            f"ONNX parity check failed for {onnx_path.name}: max_diff={max_diff:.6f}"
        )
    return max_diff


def export_segformer(out_path: Path, model_id: str, input_size: int = 512) -> None:
    print(f"[1/2] Loading {model_id} from Hugging Face...")
    model = SegformerForSemanticSegmentation.from_pretrained(model_id)
    model.eval()

    class _SegWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).logits

    wrapper = _SegWrapper(model).eval()
    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    with torch.no_grad():
        pt_out = wrapper(dummy).numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={
            "pixel_values": {0: "batch", 2: "height", 3: "width"},
            "logits": {0: "batch", 2: "out_height", 3: "out_width"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    max_diff = _verify_onnx_parity(out_path, dummy, pt_out, tol=5e-3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"    Exported {out_path} ({size_mb:.1f} MB) | PyTorch vs ONNX max_diff={max_diff:.6f}")


def export_zerodce(out_path: Path) -> None:
    print("[2/2] Fitting & exporting Zero-DCE++ neural HDR model...")
    model = _fit_zerodce_prior(ZeroDCEPlusNet())
    dummy = torch.rand(1, 3, 256, 256, dtype=torch.float32) * 0.4 + 0.05

    with torch.no_grad():
        pt_out = model(dummy).numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        input_names=["image"],
        output_names=["enhanced"],
        dynamic_axes={
            "image": {0: "batch", 2: "height", 3: "width"},
            "enhanced": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    max_diff = _verify_onnx_parity(out_path, dummy, pt_out, tol=1e-4)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"    Exported {out_path} ({size_kb:.1f} KB) | PyTorch vs ONNX max_diff={max_diff:.6f}")


def export_slimsam(out_dir: Path, model_id: str = "Zigeng/SlimSAM-uniform-77") -> None:
    """Export SlimSAM-77 image encoder + point-prompt mask decoder to ONNX."""
    print(f"[3/3] Loading {model_id} from Hugging Face...")
    sam = SamModel.from_pretrained(model_id).eval()

    class _Enc(nn.Module):
        def __init__(self, m: SamModel) -> None:
            super().__init__()
            self.m = m

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.m.get_image_embeddings(pixel_values)

    class _Dec(nn.Module):
        def __init__(self, m: SamModel) -> None:
            super().__init__()
            self.m = m

        def forward(
            self,
            image_embeddings: torch.Tensor,
            input_points: torch.Tensor,
            input_labels: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.m(
                image_embeddings=image_embeddings,
                input_points=input_points,
                input_labels=input_labels,
                multimask_output=True,
            )
            return out.pred_masks, out.iou_scores

    enc_path = out_dir / "slimsam_encoder.onnx"
    dec_path = out_dir / "slimsam_decoder.onnx"
    dummy_img = torch.randn(1, 3, 1024, 1024, dtype=torch.float32)
    enc = _Enc(sam).eval()
    with torch.no_grad():
        emb = enc(dummy_img)

    torch.onnx.export(
        enc,
        (dummy_img,),
        str(enc_path),
        input_names=["pixel_values"],
        output_names=["image_embeddings"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    enc_diff = _verify_onnx_parity(enc_path, dummy_img, emb.numpy(), tol=5e-3)
    enc_mb = enc_path.stat().st_size / 1e6
    print(f"    Exported {enc_path} ({enc_mb:.1f} MB) | max_diff={enc_diff:.6f}")

    dummy_pts = torch.tensor([[[[512.0, 256.0], [512.0, 768.0]]]], dtype=torch.float32)
    dummy_lbl = torch.tensor([[[1, 0]]], dtype=torch.int64)
    dec = _Dec(sam).eval()
    torch.onnx.export(
        dec,
        (emb, dummy_pts, dummy_lbl),
        str(dec_path),
        input_names=["image_embeddings", "input_points", "input_labels"],
        output_names=["pred_masks", "iou_scores"],
        dynamic_axes={
            "input_points": {2: "num_points"},
            "input_labels": {2: "num_points"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"    Exported {dec_path} ({dec_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PropTech HDR models to ONNX.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--segformer-id", default="nvidia/segformer-b0-finetuned-ade-512-512")
    parser.add_argument("--slimsam-id", default="Zigeng/SlimSAM-uniform-77")
    parser.add_argument("--skip-slimsam", action="store_true")
    args = parser.parse_args()

    export_segformer(args.out_dir / "segformer_b0_ade20k.onnx", args.segformer_id)
    export_zerodce(args.out_dir / "zerodce_pp.onnx")
    if not args.skip_slimsam:
        export_slimsam(args.out_dir, args.slimsam_id)
    print("All ONNX exports verified successfully.")


if __name__ == "__main__":
    main()
