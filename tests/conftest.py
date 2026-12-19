import os
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def envd_url(tmp_path_factory):
    """Build and start the Go envd server; skip if Go is unavailable."""
    if shutil.which("go") is None:
        pytest.skip("go toolchain not installed")
    binary = tmp_path_factory.mktemp("bin") / "envd"
    subprocess.run(["go", "build", "-o", str(binary), "./cmd/envd"], cwd=ROOT / "envd", check=True)
    port = _free_port()
    proc = subprocess.Popen([str(binary), "-addr", f"127.0.0.1:{port}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/healthz", timeout=0.2)
            break
        except OSError:
            time.sleep(0.05)
    else:
        proc.kill()
        pytest.fail("envd did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture
def small_cfg(tmp_path):
    from loopwright.config import load_config

    def make(*overrides):
        return load_config(None, [
            f"run.out_dir={tmp_path}", "run.name=t", "run.iters=3", "run.eval_every=0", "run.ckpt_every=1",
            "env.envs_per_worker=8", "rollout.workers=2", "rollout.tasks_per_iter=4", "rollout.steps_per_task=20",
            "algo.minibatch=64", "algo.epochs=2", *overrides,
        ])
    return make


os.environ.setdefault("PYTHONHASHSEED", "0")
