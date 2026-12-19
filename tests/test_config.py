import pytest

from loopwright.config import load_config


def test_overrides_and_types():
    cfg = load_config(None, ["rollout.workers=8", "model.hidden=[32, 32]", "env.url=http://x:1"])
    assert cfg.rollout.workers == 8 and cfg.model.hidden == [32, 32] and cfg.env.url == "http://x:1"


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(None, ["rollout.wokers=8"])


def test_shipped_configs_load():
    from pathlib import Path
    for p in Path(__file__).resolve().parents[1].glob("configs/*.yaml"):
        load_config(p)
