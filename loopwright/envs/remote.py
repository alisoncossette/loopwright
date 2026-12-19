"""Client for envd: steps environments hosted in a separate (Go) process."""
from __future__ import annotations

import http.client
import json
import time
from urllib.parse import urlparse

import numpy as np


class EnvdError(RuntimeError):
    pass


class _Conn:
    """Persistent HTTP/1.1 connection with one reconnect-and-retry for idempotent calls."""

    def __init__(self, url: str, timeout: float):
        u = urlparse(url)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout
        self.conn: http.client.HTTPConnection | None = None

    def request(self, method: str, path: str, body: dict | None = None, retry: bool = True):
        payload = json.dumps(body).encode() if body is not None else None
        for attempt in range(2 if retry else 1):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self.conn.request(method, path, body=payload, headers={"Content-Type": "application/json"})
                resp = self.conn.getresponse()
                data = resp.read()
                if resp.status >= 400:
                    raise EnvdError(f"{method} {path} -> {resp.status}: {data[:200]!r}")
                return json.loads(data) if data else {}
            except (ConnectionError, http.client.HTTPException, OSError) as e:
                self.close()
                if attempt == 1 or not retry:
                    raise EnvdError(f"{method} {path} failed: {e}") from e
                time.sleep(0.05)

    def request_raw(self, path: str, payload: bytes) -> bytes:
        """POST raw bytes, return raw bytes. Not retried (used for non-idempotent steps)."""
        try:
            if self.conn is None:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self.conn.request("POST", path, body=payload, headers={"Content-Type": "application/octet-stream"})
            resp = self.conn.getresponse()
            data = resp.read()
        except (ConnectionError, http.client.HTTPException, OSError) as e:
            self.close()
            raise EnvdError(f"POST {path} failed: {e}") from e
        if resp.status >= 400:
            raise EnvdError(f"POST {path} -> {resp.status}: {data[:200]!r}")
        return data

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


class RemoteVecEnv:
    """Environment batch hosted by envd.

    transport="binary" sends raw little-endian float64 buffers (see
    envd/internal/server/binary.go); "json" is slower but easy to debug.
    """

    def __init__(self, url: str, num_envs: int, seed: int = 0, timeout: float = 30.0, transport: str = "binary"):
        if transport not in ("binary", "json"):
            raise ValueError(f"unknown transport {transport!r}")
        self.num_envs = num_envs
        self.transport = transport
        self._c = _Conn(url, timeout)
        out = self._c.request("POST", "/v1/envs", {"n": num_envs, "seed": int(seed)}, retry=False)
        self.id = out["id"]
        self.obs_dim, self.act_dim, self.horizon = out["obs_dim"], out["act_dim"], out["horizon"]

    def reset(self, seed: int | None = None) -> np.ndarray:
        body = {} if seed is None else {"seed": int(seed)}
        return np.asarray(self._c.request("POST", f"/v1/envs/{self.id}/reset", body)["obs"])

    def set_state(self, q, target) -> np.ndarray:
        body = {"q": np.asarray(q).tolist(), "target": np.asarray(target).tolist()}
        return np.asarray(self._c.request("POST", f"/v1/envs/{self.id}/reset", body)["obs"])

    def step(self, actions: np.ndarray):
        if self.transport == "binary":
            return self._step_binary(actions)
        # step is NOT idempotent, so no transparent retry: the worker fails and
        # the pool re-runs the whole (idempotent, seeded) task instead.
        out = self._c.request("POST", f"/v1/envs/{self.id}/step",
                              {"actions": np.asarray(actions, dtype=np.float64).tolist()}, retry=False)
        info = {"success": np.asarray(out["success"]), "episode_return": np.asarray(out["episode_return"])}
        return np.asarray(out["obs"]), np.asarray(out["reward"]), np.asarray(out["done"]), info

    def _step_binary(self, actions: np.ndarray):
        n, d = self.num_envs, self.obs_dim
        payload = np.ascontiguousarray(actions, dtype="<f8").reshape(n, self.act_dim).tobytes()
        raw = self._c.request_raw(f"/v1/envs/{self.id}/step.bin", payload)
        want = 8 * n * (d + 2) + 2 * n
        if len(raw) != want:
            raise EnvdError(f"step.bin returned {len(raw)} bytes, want {want}")
        f = np.frombuffer(raw, dtype="<f8", count=n * (d + 2))
        flags = np.frombuffer(raw, dtype=np.uint8, offset=8 * n * (d + 2))
        obs = f[: n * d].reshape(n, d).copy()
        rew = f[n * d: n * d + n].copy()
        ep_ret = f[n * d + n:].copy()
        done, success = flags[:n].astype(bool), flags[n:].astype(bool)
        return obs, rew, done, {"success": success, "episode_return": ep_ret}

    def close(self) -> None:
        try:
            self._c.request("DELETE", f"/v1/envs/{self.id}", retry=False)
        except EnvdError:
            pass
        self._c.close()
