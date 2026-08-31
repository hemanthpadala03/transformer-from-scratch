"""Typed config for a training run, loaded from a YAML file (see configs/)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    train_bin: str
    val_bin: str
    tokenizer_dir: str
    block_size: int = 256


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
    rope_theta: float = 10000.0
    label_smoothing: float = 0.1


@dataclass
class TrainingConfig:
    out_dir: str = "checkpoints"
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 100
    log_interval: int = 10

    batch_size: int = 64
    grad_accum_steps: int = 4

    optimizer: str = "adamw"
    learning_rate: float = 3.0e-4
    min_lr: float = 3.0e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    warmup_iters: int = 200
    lr_decay_iters: int = 5000

    dtype: str = "bf16"
    compile: bool = False
    seed: int = 1337


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            data=DataConfig(**raw["data"]),
            model=ModelConfig(**raw.get("model", {})),
            training=TrainingConfig(**raw.get("training", {})),
        )
