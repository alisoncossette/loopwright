"""Crash-safe checkpointing.

Write protocol: everything goes into a temp directory, files are fsynced,
the directory is atomically renamed to ``ckpt_<iter>``, and only then is the
``LATEST`` pointer atomically replaced. A crash at any point leaves either the
previous checkpoint or the new one, never a half-written one that ``LATEST``
points at. ``latest()`` also falls back to the newest *complete* checkpoint if
the pointer is missing or stale.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

COMPLETE = "COMPLETE"


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    try:
        _fsync_file(path)
    except OSError:
        pass  # some filesystems don't support directory fsync


def save(run_dir: Path, iteration: int, params: dict, optim: dict, meta: dict, keep: int = 3) -> Path:
    ck_root = Path(run_dir) / "checkpoints"
    ck_root.mkdir(parents=True, exist_ok=True)
    final = ck_root / f"ckpt_{iteration:06d}"
    tmp = ck_root / f".tmp_{iteration:06d}_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()

    np.savez(tmp / "params.npz", **params)
    np.savez(tmp / "optim.npz", **optim)
    (tmp / "meta.json").write_text(json.dumps({**meta, "iteration": iteration, "saved_at": time.time()}))
    (tmp / COMPLETE).write_text("ok")
    for f in tmp.iterdir():
        _fsync_file(f)
    _fsync_dir(tmp)

    if final.exists():  # re-saving the same iteration (e.g. after a resume)
        shutil.rmtree(final)
    os.rename(tmp, final)
    _fsync_dir(ck_root)

    ptr_tmp = ck_root / f".LATEST.{os.getpid()}"
    ptr_tmp.write_text(final.name)
    _fsync_file(ptr_tmp)
    os.replace(ptr_tmp, ck_root / "LATEST")
    _fsync_dir(ck_root)

    _prune(ck_root, keep)
    return final


def _complete(ck_root: Path) -> list[Path]:
    return sorted(p for p in ck_root.glob("ckpt_*") if (p / COMPLETE).exists())


def _prune(ck_root: Path, keep: int) -> None:
    for old in _complete(ck_root)[:-keep] if keep > 0 else []:
        shutil.rmtree(old, ignore_errors=True)
    for stray in ck_root.glob(".tmp_*"):
        shutil.rmtree(stray, ignore_errors=True)


def latest(run_dir: Path) -> Path | None:
    ck_root = Path(run_dir) / "checkpoints"
    if not ck_root.exists():
        return None
    ptr = ck_root / "LATEST"
    if ptr.exists():
        cand = ck_root / ptr.read_text().strip()
        if (cand / COMPLETE).exists():
            return cand
    done = _complete(ck_root)
    return done[-1] if done else None


def load(path: Path) -> tuple[dict, dict, dict]:
    path = Path(path)
    with np.load(path / "params.npz") as z:
        params = {k: z[k].copy() for k in z.files}
    with np.load(path / "optim.npz") as z:
        optim = {k: z[k].copy() for k in z.files}
    meta = json.loads((path / "meta.json").read_text())
    return params, optim, meta
