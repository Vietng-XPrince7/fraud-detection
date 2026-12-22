"""Typed configuration loader for V2 Graph-Based AML."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

IBM_AML_TYPOLOGIES: tuple[str, ...] = (
    "FAN-OUT",
    "FAN-IN",
    "CYCLE",
    "SCATTER-GATHER",
    "GATHER-SCATTER",
    "BIPARTITE",
    "STACK",
    "RANDOM",
)
UNPATTERNED_TYPOLOGY = "UNPATTERNED"


def parse_utc_epoch(ts_str: str) -> int:
    """Parse ISO-like 'YYYY-MM-DD HH:MM:SS' or 'YYYY/MM/DD HH:MM' as UTC epoch seconds."""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(ts_str.strip(), fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            continue
    raise ValueError(f"Cannot parse UTC timestamp string: {ts_str!r}")


class DataConfig(BaseModel):
    trans_csv: str
    patterns_txt: str
    output_dir: str
    main_window_start: str = "2022-09-01 00:00:00"
    main_window_end: str = "2022-09-10 23:59:59"
    timestamp_format: str = "%Y/%m/%d %H:%M"
    typologies: List[str] = Field(default_factory=lambda: list(IBM_AML_TYPOLOGIES))
    unpatterned_label: str = UNPATTERNED_TYPOLOGY

    @property
    def window_start_epoch(self) -> int:
        return parse_utc_epoch(self.main_window_start)

    @property
    def window_end_epoch(self) -> int:
        return parse_utc_epoch(self.main_window_end)

    @model_validator(mode="after")
    def _validate_window(self) -> "DataConfig":
        if self.window_start_epoch >= self.window_end_epoch:
            raise ValueError("main_window_start must be strictly earlier than main_window_end.")
        return self


class SplitConfig(BaseModel):
    train_frac: float = 0.60
    val_frac: float = 0.20
    test_frac: float = 0.20

    @model_validator(mode="after")
    def _validate_fracs(self) -> "SplitConfig":
        total = self.train_frac + self.val_frac + self.test_frac
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"Split fractions must sum to 1.0, got {total:.4f}")
        if min(self.train_frac, self.val_frac, self.test_frac) <= 0:
            raise ValueError("All split fractions must be > 0.")
        return self


class FeaturesConfig(BaseModel):
    velocity_windows_sec: List[int] = Field(default_factory=lambda: [3600, 21600, 86400])
    base_currency: str = "US Dollar"


class XGBConfig(BaseModel):
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.05
    early_stopping_rounds: int = 30
    oof_n_splits: int = 5


class GNNConfig(BaseModel):
    arch: Literal["gine", "sage"] = "gine"
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 0.001
    epochs: int = 20
    batch_size: int = 2048
    num_neighbors: List[int] = Field(default_factory=lambda: [15, 10])
    use_bank_embedding: bool = True
    bank_embedding_dim: int = 8
    disjoint_sampling: bool = True


class TriageConfig(BaseModel):
    daily_budgets: List[int] = Field(default_factory=lambda: [25, 50, 100, 200])
    default_daily_budget: int = 100
    c_review_usd: float = 25.0


class ExplainerConfig(BaseModel):
    num_hops: int = 2
    top_m_edges: int = 20
    fidelity_k_list: List[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    random_seeds: int = 20


class CopilotConfig(BaseModel):
    provider: Literal["mock", "sandbox_api", "self_hosted"] = "mock"
    sandbox_model: str = "gemini-2.5-flash"
    self_hosted_model: str = "Qwen/Qwen2.5-7B-Instruct"
    temperature: float = 0.0
    amount_tolerance: float = 0.01
    max_retries: int = 1


class WandbConfig(BaseModel):
    enabled: bool = False
    project: str = "aml-graph-v2"
    mode: Literal["online", "offline", "disabled"] = "disabled"


class ModalConfig(BaseModel):
    volume_name: str = "aml-v2-vol"
    volume_mount: str = "/vol/aml_v2"
    secret_name: str = "aml-secrets"
    etl_timeout_sec: int = 1800
    xgb_timeout_sec: int = 1800
    gnn_timeout_sec: int = 3600
    explainer_timeout_sec: int = 3600


class V2Config(BaseModel):
    run_name: str = "aml_v2"
    seed: int = 42
    data: DataConfig
    split: SplitConfig = Field(default_factory=SplitConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    xgb: XGBConfig = Field(default_factory=XGBConfig)
    gnn: GNNConfig = Field(default_factory=GNNConfig)
    triage: TriageConfig = Field(default_factory=TriageConfig)
    explainer: ExplainerConfig = Field(default_factory=ExplainerConfig)
    copilot: CopilotConfig = Field(default_factory=CopilotConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    modal: ModalConfig = Field(default_factory=ModalConfig)


def load_config(path: str | Path) -> V2Config:
    """Load and validate a YAML configuration file into a V2Config."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return V2Config.model_validate(raw)

