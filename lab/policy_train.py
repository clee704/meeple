"""Learn a distribution over legal replies from logged root searches."""

import argparse
import copy
import math
import os
import tempfile
import zlib
from pathlib import Path

import kahuna_rs
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from lab.nn_data import _games
from lab.nn_train import mlp, save_nn
from lab.rs_agent import load_nn


def validation_game(actions):
    return zlib.crc32(bytes(actions)) % 10 == 0


def inputs(prefix):
    legal, raw = kahuna_rs.policy_inputs(prefix)
    x = np.frombuffer(raw, dtype="<f4").reshape(len(legal), kahuna_rs.POLICY_INPUTS)
    return legal, x


def example(actions, decision):
    """Use the chosen move and normalized visits, in engine legal order."""
    t = decision["t"]
    legal, x = inputs(actions[:t])
    visits = {a: n for a, n, _ in decision["stats"]}
    if not visits.keys() <= set(legal) or not visits.get(actions[t]):
        raise ValueError(f"search stats disagree with replay at action {t}")
    y = np.array([visits.get(a, 0) for a in legal], dtype=np.float32)
    chosen = legal.index(actions[t])
    # Root visits include exploration. The target gives most weight to the
    # actual move while retaining alternatives the search considered close.
    y *= 0.25 / y.sum()
    y[chosen] += 0.75
    return x, y, chosen


def dataset(patterns):
    # Group by number of choices so the softmax never includes padding.
    groups = {}
    games = [0, 0]
    for _, rec in _games(patterns):
        actions = rec["actions"]
        val = validation_game(actions)
        games[val] += 1
        for d in rec["decisions"]:
            x, y, chosen = example(actions, d)
            groups.setdefault((val, len(y)), []).append((x, y, chosen))
    print(f"{games[0]} training and {games[1]} validation games", flush=True)
    train, valid = [], []
    for (val, _), rows in sorted(groups.items()):
        tensors = tuple(torch.from_numpy(np.stack(col)) for col in zip(*rows, strict=True))
        (valid if val else train).append(tensors)
    if not train or not valid:
        raise ValueError("need searches in both training and validation games")
    return train, valid


def batches(groups, shuffle=False):
    chunks = []
    for x, y, chosen in groups:
        order = torch.randperm(len(x)) if shuffle else torch.arange(len(x))
        for indices in order.split(2048):
            chunks.append((x, y, chosen, indices))
    for k in torch.randperm(len(chunks)) if shuffle else range(len(chunks)):
        x, y, chosen, indices = chunks[k]
        yield x[indices], y[indices], chosen[indices]


@torch.no_grad()
def validate(model, groups):
    loss = hits = count = 0
    for x, _, chosen in batches(groups):
        logits = model(x).squeeze(-1)
        loss += cross_entropy(logits, chosen, reduction="sum").item()
        best = logits == logits.amax(dim=1, keepdim=True)
        hits += (best.gather(1, chosen[:, None]).squeeze(1) / best.sum(1)).sum().item()
        count += len(chosen)
    return loss / count, hits / count


def train(groups, valid, sizes, epochs, parent=None):
    model = mlp(sizes)
    best = math.inf
    if parent is not None:
        widths, weights = load_nn(parent)
        if widths != sizes or len(weights) != sum(p.numel() for p in model.parameters()):
            raise ValueError("parent policy has incompatible dimensions")
        torch.nn.utils.vector_to_parameters(torch.tensor(weights), model.parameters())
        best, acc = validate(model, valid)
        print(f"parent   validation loss {best:.4f}  accuracy {acc:.4f}", flush=True)
        saved = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001 if parent is not None else 0.004)
    for epoch in range(epochs):
        for x, y, _ in batches(groups, shuffle=True):
            optimizer.zero_grad()
            cross_entropy(model(x).squeeze(-1), y).backward()
            optimizer.step()
        loss, acc = validate(model, valid)
        print(f"epoch {epoch + 1}  validation loss {loss:.4f}  accuracy {acc:.4f}", flush=True)
        if loss < best:
            best = loss
            saved = copy.deepcopy(model)
    if not math.isfinite(best):
        raise ValueError("no finite validation loss")
    return saved


def publish(model, sizes, out, patterns):
    """Compare the saved Rust probabilities with PyTorch before replacing the model."""
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError("non-finite weights")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        save_nn(path, model, sizes)
        params = load_nn(path)
        for _, rec in _games(patterns):
            actions = rec["actions"]
            if not validation_game(actions) or not rec["decisions"]:
                continue
            for d in rec["decisions"]:
                prefix = actions[: d["t"]]
                legal, x = inputs(prefix)
                logits = model(torch.from_numpy(x.copy())).squeeze(-1)
                expected = logits.softmax(0).detach().numpy()
                got = dict(kahuna_rs.policy_probs(prefix, *params))
                np.testing.assert_allclose(
                    [got[a] for a in legal], expected, atol=1e-5, equal_nan=False
                )
            os.replace(path, out)
            return
        raise ValueError("no validation game for the Rust parity check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--parent", type=Path, help="fine-tune this policy and include epoch zero")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(37)
    groups, valid = dataset(args.logs)
    sizes = [kahuna_rs.POLICY_INPUTS, 32, 16, 1]
    model = train(groups, valid, sizes, args.epochs, args.parent)
    publish(model, sizes, args.out, args.logs)


if __name__ == "__main__":
    main()
