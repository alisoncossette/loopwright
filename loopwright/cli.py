"""Command line entry point: ``loopwright train|eval``."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import load_config


def _train(args) -> int:
    from .trainer import Trainer

    cfg = load_config(args.config, args.set)
    Trainer(cfg, resume=args.resume).train()
    return 0


def _eval(args) -> int:
    from .trainer import evaluate_run

    r = evaluate_run(Path(args.run), args.episodes, args.envs, args.seed)
    print(f"checkpoint iter {r['iteration']}: success {r['success']:.3f}, "
          f"return {r['return']:.2f} over {r['episodes']} episodes")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="loopwright")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a policy")
    t.add_argument("-c", "--config", required=True)
    t.add_argument("--resume", action="store_true", help="continue from the run's latest checkpoint")
    t.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set rollout.workers=4")
    t.set_defaults(fn=_train)

    e = sub.add_parser("eval", help="evaluate a run's latest checkpoint (deterministic actions)")
    e.add_argument("run", help="run directory, e.g. runs/opd_reach")
    e.add_argument("--episodes", type=int, default=500)
    e.add_argument("--envs", type=int, default=100)
    e.add_argument("--seed", type=int, default=12345)
    e.set_defaults(fn=_eval)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
