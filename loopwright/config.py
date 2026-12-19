"""Typed run configuration, loaded from YAML with dotted CLI overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class EnvCfg:
    kind: str = "reach"          # reach | remote
    url: str | None = None       # envd base URL when kind=remote
    transport: str = "binary"    # binary | json (remote only)
    envs_per_worker: int = 32


@dataclass
class RolloutCfg:
    workers: int = 2
    tasks_per_iter: int = 4      # each task = envs_per_worker envs x steps_per_task steps
    steps_per_task: int = 100
    task_timeout_s: float = 60.0
    max_attempts: int = 5
    spares: int = 1              # warm standby worker processes, swapped in instantly on failure
    # fault injection (chaos testing)
    kill_prob: float = 0.0       # worker process dies before returning a task
    hang_prob: float = 0.0       # worker hangs past task_timeout_s


@dataclass
class TeacherCfg:
    kind: str = "ik"             # ik | http | none
    url: str | None = None
    transport: str = "binary"    # binary | json (http only)
    std: float = 0.1             # teacher Gaussian std for the OPD reverse-KL


@dataclass
class ModelCfg:
    hidden: list[int] = field(default_factory=lambda: [64, 64])
    init_log_std: float = -0.5


@dataclass
class AlgoCfg:
    name: str = "opd"            # sft | opd | ppo
    reward: str = "env"
    lr: float = 3e-3
    epochs: int = 4
    minibatch: int = 1024
    max_grad_norm: float = 1.0
    # ppo
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0


@dataclass
class RunCfg:
    name: str = "run"
    out_dir: str = "runs"
    iters: int = 30
    seed: int = 0
    ckpt_every: int = 5
    keep_ckpts: int = 3
    eval_every: int = 5
    eval_tasks: int = 2
    init_from: str | None = None  # warm-start params from another run dir or checkpoint (e.g. SFT -> OPD)


@dataclass
class Config:
    run: RunCfg = field(default_factory=RunCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    rollout: RolloutCfg = field(default_factory=RolloutCfg)
    teacher: TeacherCfg = field(default_factory=TeacherCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    algo: AlgoCfg = field(default_factory=AlgoCfg)

    @property
    def run_dir(self) -> Path:
        return Path(self.run.out_dir) / self.run.name

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, data: dict):
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for k, v in data.items():
        sub = known[k].default_factory if known[k].default_factory is not dataclasses.MISSING else None
        if sub is not None and dataclasses.is_dataclass(sub) and isinstance(v, dict):
            kwargs[k] = _build(sub, v)
        else:
            kwargs[k] = v
    return cls(**kwargs)


def _apply_override(d: dict, dotted: str) -> None:
    key, _, raw = dotted.partition("=")
    if not _:
        raise ValueError(f"override must be key=value, got {dotted!r}")
    node = d
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(raw)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text()) or {}
    for o in overrides or []:
        _apply_override(data, o)
    return _build(Config, data)
