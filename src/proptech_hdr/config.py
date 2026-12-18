"""Typed application settings for the PropTech Auto-HDR Photo Studio."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(env_prefix="PROPTECH_", env_file=".env", extra="ignore")

    app_name: str = "PropTech Auto-HDR Photo Studio"
    app_version: str = "0.1.0"

    # Model artifact paths
    models_dir: Path = Field(default=Path("artifacts/models"))
    segformer_onnx_name: str = "segformer_b0_ade20k.onnx"
    zerodce_onnx_name: str = "zerodce_pp.onnx"
    slimsam_encoder_name: str = "slimsam_encoder.onnx"
    slimsam_decoder_name: str = "slimsam_decoder.onnx"
    benchmarks_report_path: Path = Field(default=Path("artifacts/benchmarks/benchmark_report.json"))

    # ONNX Runtime configuration
    onnx_providers: list[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])
    segformer_input_size: int = 512

    # Pipeline tuning bounds
    max_straighten_angle_deg: float = 12.0
    min_straighten_angle_deg: float = 0.25
    guided_filter_radius: int = 16
    guided_filter_eps: float = 1e-3
    default_hdr_mode: Literal["exposure_fusion", "neural_zerodce"] = "exposure_fusion"

    # API limits
    max_image_megapixels: float = 24.0
    max_upload_bytes: int = 20 * 1024 * 1024  # 20 MB

    @property
    def segformer_onnx_path(self) -> Path:
        return self.models_dir / self.segformer_onnx_name

    @property
    def zerodce_onnx_path(self) -> Path:
        return self.models_dir / self.zerodce_onnx_name

    @property
    def slimsam_encoder_path(self) -> Path:
        return self.models_dir / self.slimsam_encoder_name

    @property
    def slimsam_decoder_path(self) -> Path:
        return self.models_dir / self.slimsam_decoder_name


settings = Settings()
