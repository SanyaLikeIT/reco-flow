"""Validated, portable experiment configurations."""

from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class DataConfig(BaseModel):
    domains: list[str] = Field(min_length=2, max_length=3)
    raw_dir: Path = Path("data/raw")
    output_dir: Path = Path("data/processed")
    max_users: int = Field(default=3000, ge=2)
    min_user_interactions: int = Field(default=2, ge=2)
    min_item_interactions: int = Field(default=2, ge=1)
    train_before: datetime
    test_from: datetime
    chunk_size: int = Field(default=50000, ge=1)
    test_exclude_users_file: Path | None = None

    @model_validator(mode="after")
    def ordered_boundaries(self):
        if self.train_before >= self.test_from:
            raise ValueError("train_before must precede test_from")
        if len(set(self.domains)) != len(self.domains):
            raise ValueError("domains must be unique")
        return self


class TrainingConfig(BaseModel):
    output_dir: Path = Path("artifacts/dev")
    models: list[Literal["popular", "itemknn", "als", "causal", "masked"]]
    history_modes: list[Literal["cross", "single"]] = ["cross", "single"]
    k: int = Field(default=10, ge=1)
    max_eval_users: int = Field(default=300, ge=1)
    batch_size: int = Field(default=64, ge=1)
    epochs: int = Field(default=8, ge=1)
    patience: int = Field(default=2, ge=1)
    learning_rate: float = Field(default=0.001, gt=0)
    neural_learning_rates: list[float] = Field(default_factory=lambda: [0.001, 0.003])
    max_length: int = Field(default=32, ge=2)
    dimension: int = Field(default=32, ge=4)
    heads: int = Field(default=2, ge=1)
    layers: int = Field(default=1, ge=1)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    mask_probability: float = Field(default=0.2, gt=0, le=1)
    als_iterations: int = Field(default=8, ge=1)
    als_regularization: float = Field(default=0.1, gt=0)
    als_alpha: float = Field(default=20, gt=0)
    knn_neighbors: int = Field(default=50, ge=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"

    @model_validator(mode="after")
    def compatible_attention(self):
        if self.dimension % self.heads:
            raise ValueError("dimension must be divisible by heads")
        if not self.neural_learning_rates or any(rate <= 0 for rate in self.neural_learning_rates):
            raise ValueError("neural_learning_rates must contain positive values")
        return self


class Config(BaseModel):
    seed: int = Field(default=42, ge=0)
    data: DataConfig
    training: TrainingConfig


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
