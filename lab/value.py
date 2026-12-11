"""Leaf value fitted on logged self-play: a logistic model of player 0's win
probability. `lab/value_fit.py` writes the weights to `value_weights.json`."""

import json
from pathlib import Path

from lab import _env  # noqa: F401  (sys.path + torch stub)
from meeple.games.kahuna.engine import KahunaState
from meeple.games.kahuna.graph import ISLANDS, MAJORITY

_ISLAND_INFO = tuple((island, MAJORITY[island]) for island in ISLANDS)


def features(s: KahunaState) -> list[float]:
    """Player 0 minus player 1 terms. The scoring-stage interactions let the
    weight of island control depend on how soon and how much the next scoring
    pays."""
    ctrl, thr = [], []
    for island, m in _ISLAND_INFO:
        c0, c1 = s._bridge_count(0, island), s._bridge_count(1, island)
        ctrl.append((c0 >= m) - (c1 >= m))
        thr.append((c0 == m - 1) - (c1 == m - 1))
    cd, td = sum(ctrl), sum(thr)
    sgn = (cd > 0) - (cd < 0)
    pile = len(s.pile) / 24.0
    mover = 1 if s.to_move == 0 else -1
    stage = min(s.scoring_count, 2)
    f = [s.scores[0] - s.scores[1], cd, td, sgn, mover]
    for k in range(3):
        on = 1.0 if k == stage else 0.0
        f += [on * cd, on * sgn, on * td, on * cd * pile, on * sgn * pile]
    f += [
        s._total_bridges(0) - s._total_bridges(1),
        len(s.hands[0]) - len(s.hands[1]),
        mover * td,
        mover * sgn,
    ]
    return f + ctrl + thr


_WEIGHTS = Path(__file__).with_name("value_weights.json")
_coef: list[float] | None = None
_intercept = 0.0


def logit(s: KahunaState) -> float:
    """Log-odds that player 0 wins from `s`."""
    global _coef, _intercept
    if _coef is None:
        data = json.loads(_WEIGHTS.read_text())
        _coef, _intercept = data["coef"], data["intercept"]
    return _intercept + sum(w * x for w, x in zip(_coef, features(s), strict=True))
