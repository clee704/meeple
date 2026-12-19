"""Learn to reweight worlds drawn by the card-flow sampler.

For each logged decision, distinguish the actual hand from seven sampled
hands. All candidates use the same scorer, so minimizing this cross-entropy
estimates the log density ratio to the sampler, up to a per-position offset.
Repeated hands stay in the candidate set to preserve proposal probabilities.
"""

import argparse
import copy
import math
import os
import random
import tempfile
from pathlib import Path

import kahuna_rs
import numpy as np
import torch

from lab.nn_data import _games
from lab.nn_train import mlp, save_nn
from lab.policy_train import validation_game
from lab.rs_agent import load_nn

SIZES = [kahuna_rs.BELIEF_INPUTS, 32, 16, 1]


def examples(game, negatives):
    """Return feature rows and hand counts for at most 20 searches per game."""
    generator = random.Random(f"{game['seed']}:{game['index']}:belief")
    decisions = game["decisions"]
    if not decisions:
        raise ValueError("need logged searches")
    shape = (min(20, len(decisions)), negatives + 1)
    xs, hands = bytearray(), bytearray()
    for d in generator.sample(decisions, shape[0]):
        raw, counts = kahuna_rs.belief_inputs(
            game["actions"][: d["t"]], generator.getrandbits(64), negatives
        )
        xs.extend(raw)
        hands.extend(counts)
    x = torch.frombuffer(xs, dtype=torch.float32).view(*shape, -1, SIZES[0])
    return x, torch.frombuffer(hands, dtype=torch.uint8).view(*shape, -1)


def logits(model, x):
    # Columns start with the multiplicity of this island in the candidate
    # hand. Count a double once with multiplicity 2, and skip padded rows.
    return (model(x).squeeze(-1) * (x[..., 0] > 0)).sum(-1)


def loss(model, x):
    return -logits(model, x).log_softmax(-1)[:, 0].mean()


def fit(logs, out):
    groups = ([], [])
    for _, game in _games(logs):
        x, _ = examples(game, 7)
        valid = validation_game(game["actions"])
        groups[valid].append(x)
        if valid:
            prefix = game["actions"][: game["decisions"][0]["t"]]
    if not all(groups):
        raise ValueError("need training and validation games")
    train, val = map(torch.cat, groups)
    for name, games, x in zip(("train", "valid"), groups, (train, val), strict=True):
        print(f"{name} games={len(games)} positions={len(x)}", flush=True)
    model = mlp(SIZES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = math.inf
    for epoch in range(36):
        for indices in torch.randperm(len(train)).split(512):
            optimizer.zero_grad()
            loss(model, train[indices]).backward()
            optimizer.step()
        with torch.no_grad():
            score = loss(model, val).item()
        print(f"epoch {epoch + 1} validation loss {score:.6f}", flush=True)
        if score < best:
            best = score
            selected = copy.deepcopy(model)
    if not math.isfinite(best):
        raise ValueError("no finite validation loss")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        save_nn(path, selected, SIZES)
        raw, _ = kahuna_rs.belief_inputs(prefix, 0, 0)
        x = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).view(-1, SIZES[0])
        got = kahuna_rs.belief_logit(prefix, *load_nn(path))
        np.testing.assert_allclose(got, logits(selected, x).item(), atol=1e-5, equal_nan=False)
        os.replace(path, out)


def errors(scores, hands):
    """Squared error in expected card counts. Exclude the labeled hand from the estimate."""
    particles = hands[:, 1:].float()
    target = hands[:, 0]
    weights = scores[:, 1:].softmax(-1)
    estimate = (particles * weights.unsqueeze(-1)).sum(1)
    return torch.stack([(x - target).square().sum(1).mean() for x in (particles.mean(1), estimate)])


@torch.no_grad()
def evaluate(logs, path):
    sizes, weights = load_nn(path)
    model = mlp(sizes)
    torch.nn.utils.vector_to_parameters(torch.tensor(weights), model.parameters())
    rows = []
    for _, game in _games(logs):
        x, hands = examples(game, 32)
        scores = logits(model, x)
        rows.append(errors(scores, hands))
    if len(rows) < 2:
        raise ValueError("need at least two games")
    uniform, learned = torch.stack(rows).double().T
    diff = learned - uniform
    margin = 1.96 * diff.std().item() / math.sqrt(len(diff))
    print(f"games={len(rows)}  uniform={uniform.mean():.6f}  learned={learned.mean():.6f}")
    print(f"change {diff.mean():+.6f} ± {margin:.6f} (approximate paired 95% interval)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--out", type=Path)
    choice.add_argument("--evaluate", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(37)
    if args.out:
        fit(args.logs, args.out)
    else:
        evaluate(args.logs, args.evaluate)


if __name__ == "__main__":
    main()
