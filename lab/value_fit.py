"""Fit `lab/value.py`'s logistic win model on the self-play logs and compare
it with the hand-tuned evaluation on held-out games.

    uv run --no-project --python 3.14 --with numpy \
        python -m lab.value_fit lab/selfplay/p2-*.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lab import _env  # noqa: F401  (sys.path + torch stub)
from lab.value import _WEIGHTS, features
from meeple.games.kahuna.engine import KahunaGame
from meeple.games.kahuna.heuristic import evaluate


def _positions(paths):
    feats, heur, y, g = [], [], [], []
    game = 0
    for path in paths:
        with open(path) as f:
            records = [json.loads(line) for line in f]
        for rec in records:
            if rec.get("winner") is None:
                continue
            label = 1.0 if rec["winner"] == 0 else 0.0
            s = KahunaGame().new_initial_state()
            for a in rec["actions"]:
                if not s.pending and not s.is_terminal():
                    feats.append(features(s))
                    heur.append(evaluate(s, 0))
                    y.append(label)
                    g.append(game)
                s = s.apply_action(a)
            game += 1
    return np.array(feats), np.array(heur), np.array(y), np.array(g)


def _logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _fit(x, y, l2=1.0):
    """L2-penalized logistic regression by Newton's method, matching
    scikit-learn's default (C=1, intercept unpenalized)."""
    x = np.hstack([np.ones((len(x), 1)), x])
    w = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], l2)
    penalty[0] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ w))
        grad = x.T @ (p - y) + penalty * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _predict(w, x):
    return 1 / (1 + np.exp(-(w[0] + x @ w[1:])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+")
    args = parser.parse_args()
    feats, heur, y, g = _positions(args.logs)
    test = (np.random.default_rng(0).random(g.max() + 1) < 0.25)[g]
    train = ~test
    print(f"{len(y)} positions from {g.max() + 1} games; held-out log-loss:")
    print(f"  tanh(evaluate / 10)  {_logloss((1 + np.tanh(heur[test] / 10)) / 2, y[test]):.4f}")
    held_out = _logloss(_predict(_fit(feats[train], y[train]), feats[test]), y[test])
    print(f"  fitted model         {held_out:.4f}")
    w = _fit(feats, y)
    _WEIGHTS.write_text(
        json.dumps(
            {
                "coef": [round(float(c), 5) for c in w[1:]],
                "intercept": round(float(w[0]), 5),
                "held_out_logloss": round(held_out, 4),
                "logs": [Path(p).name for p in args.logs],
                "positions": len(y),
            },
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {_WEIGHTS}")


if __name__ == "__main__":
    main()
