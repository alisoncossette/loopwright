import numpy as np

from loopwright import checkpoint
from loopwright.trainer import Trainer


def test_latest_ignores_incomplete_and_prunes(tmp_path):
    p = {"w": np.arange(3.0)}
    for it in range(5):
        checkpoint.save(tmp_path, it, p, {"t": np.array(it)}, {"rng_state": {}}, keep=2)
    ck_root = tmp_path / "checkpoints"
    assert sorted(x.name for x in ck_root.glob("ckpt_*")) == ["ckpt_000003", "ckpt_000004"]

    # simulate a crash mid-save of iteration 5: directory exists, no COMPLETE marker,
    # and a corrupted pointer
    (ck_root / "ckpt_000005").mkdir()
    (ck_root / "LATEST").write_text("ckpt_000005")
    assert checkpoint.latest(tmp_path).name == "ckpt_000004"
    params, optim, meta = checkpoint.load(checkpoint.latest(tmp_path))
    assert meta["iteration"] == 4 and np.array_equal(params["w"], p["w"])


def test_resume_is_bit_identical(small_cfg, tmp_path):
    for algo in ("ppo", "opd"):
        full = Trainer(small_cfg(f"algo.name={algo}", "run.name=full", "run.iters=4")).train()
        Trainer(small_cfg(f"algo.name={algo}", "run.name=split", "run.iters=2")).train()
        resumed = Trainer(small_cfg(f"algo.name={algo}", "run.name=split", "run.iters=4"), resume=True)
        assert resumed.start_iter == 2
        resumed.train()
        a, _, _ = checkpoint.load(checkpoint.latest(tmp_path / "full"))
        b, _, _ = checkpoint.load(checkpoint.latest(tmp_path / "split"))
        for k in a:
            assert np.array_equal(a[k], b[k]), (algo, k)


def test_warm_start(small_cfg, tmp_path):
    Trainer(small_cfg("algo.name=sft", "run.name=sft", "run.iters=2")).train()
    src, _, _ = checkpoint.load(checkpoint.latest(tmp_path / "sft"))
    t = Trainer(small_cfg("algo.name=ppo", "run.name=ppo", f"run.init_from={tmp_path / 'sft'}"))
    assert np.array_equal(t.params["pi.W0"], src["pi.W0"])
