"""Learn the opponent's hand and private discard pile from final-policy games.

Each island has two copies. Generate its (held, discarded) counts as one of
(0,0), (1,0), (2,0), (0,1), (1,1), (0,2), in island order. The draw pile
is then determined. At each step the card-flow filter supplies a conditional
prior given the mover's observations and the counts generated so far. The
network learns additive corrections to its log probabilities. Impossible
choices keep zero probability. The filter caps its largest tables, so it
can omit legal states on unusually discard-heavy histories.

Train with the true preceding counts and joint negative log likelihood.
During search the model generates the counts and the filter reconstructs
a compatible history, assuming random hidden discards for that last step.
"""

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import kahuna_rs
import numpy as np
import torch
from torch import nn

from lab.move_train import BOARD_END, INPUTS, MOVES, TOKENS, HistoryAttention

ISLANDS = TOKENS - 1
CLASSES = 6
TARGET_END = ISLANDS * (1 + CLASSES)


class BeliefNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(INPUTS, width)
        self.position = nn.Parameter(torch.randn(TOKENS, width) * 0.02)
        self.history = HistoryAttention(width)
        self.encoder = nn.TransformerEncoderLayer(
            width, 4, 4 * width, dropout=0, batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(width)
        self.previous = nn.Embedding(CLASSES + 1, width)
        self.prior = nn.Linear(CLASSES, width)
        self.decoder = nn.GRU(width, width, batch_first=True)
        self.head = nn.Linear(width, CLASSES)

    def encode(self, observations):
        tokens = observations[:, MOVES + 1 : BOARD_END].reshape(-1, TOKENS, INPUTS)
        board = self.project(tokens) + self.position
        x = self.history(board, observations[:, BOARD_END:].long())
        return self.norm(self.encoder(x)[:, 1:])

    def decode(self, islands, previous, log_prior, hidden=None):
        x = islands + self.previous(previous) + self.prior(log_prior.exp())
        y, hidden = self.decoder(x, hidden)
        return (log_prior + self.head(y)).log_softmax(-1), hidden

    def forward(self, observations, labels, log_prior):
        # The extra embedding starts the sequence. Island i never sees its own label.
        previous = nn.functional.pad(labels[:, :-1], (1, 0), value=CLASSES)
        logp, _ = self.decode(self.encode(observations), previous, log_prior)
        return logp


class BeliefSampler:
    def __init__(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.net = BeliefNet(checkpoint["width"]).eval()
        self.net.load_state_dict(checkpoint["model"])

    @torch.inference_mode()
    def sample(self, actions, count, rng):
        """Sample complete legal prefixes sharing the mover's exact observation."""
        if count < 1:
            raise ValueError("need at least one sample")
        flow = kahuna_rs.BeliefFlow(actions)
        raw = kahuna_rs.move_input(actions, True)
        row = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
        islands = self.net.encode(row[None]).expand(count, -1, -1)
        generator = torch.Generator().manual_seed(rng.getrandbits(63))
        prefixes = [[] for _ in range(count)]
        previous = torch.full((count, 1), CLASSES)
        hidden = None
        for i in range(ISLANDS):
            prior = torch.tensor(flow.log_priors(prefixes))[:, None, :]
            logp, hidden = self.net.decode(islands[:, i : i + 1], previous, prior, hidden)
            previous = torch.multinomial(logp[:, 0].exp(), 1, generator=generator)
            for prefix, choice in zip(prefixes, previous.flatten().tolist(), strict=True):
                prefix.append(choice)
        return flow.sample(prefixes, rng.getrandbits(64))


def load_games(path):
    with path.open() as f:
        games = [tuple(json.loads(line)["actions"]) for line in f]
    if not games:
        raise ValueError(f"empty file {path}")
    return games


def examples(games, device):
    """Keep all decisions from each game together for validation by game."""
    base = TARGET_END + BOARD_END
    width = base + max(map(len, games))
    # The number of actions including chance bounds the number of decisions.
    data = np.zeros((sum(map(len, games)), width), dtype=np.float32)
    lengths = []
    start = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for chunk in batched(games, 128):
            encoded = pool.map(kahuna_rs.belief_examples, chunk)
            for game, raw in zip(chunk, encoded, strict=True):
                rows = np.frombuffer(raw, dtype="<f4").reshape(-1, base + len(game))
                data[start : start + len(rows), : rows.shape[1]] = rows
                lengths.append(len(rows))
                start += len(rows)
    return torch.from_numpy(data[:start]).to(device), np.asarray(lengths)


def unpack(rows):
    labels = rows[:, :ISLANDS].long()
    log_prior = rows[:, ISLANDS:TARGET_END].reshape(-1, ISLANDS, CLASSES)
    return rows[:, TARGET_END:], labels, log_prior


def nll(logp, labels):
    return -logp.gather(-1, labels[..., None]).sum((1, 2))


@torch.inference_mode()
def evaluate(net, data, lengths, batch, split):
    """Average each game's losses first, then give each game equal weight."""
    net.eval()
    scores = []
    for rows in data.split(batch):
        x, labels, log_prior = unpack(rows)
        logp = net(x, labels, log_prior)
        target = nn.functional.one_hot(labels, CLASSES)
        scores.append(
            torch.stack(
                [
                    nll(logp, labels),
                    nll(log_prior, labels),
                    (logp.exp() - target).square().sum(-1).mean(-1),
                    (log_prior.exp() - target).square().sum(-1).mean(-1),
                ],
                dim=1,
            )
        )
    scores = torch.cat(scores).double().cpu().numpy()
    totals = np.add.reduceat(scores, np.cumsum(lengths) - lengths, axis=0)
    means = totals / lengths[:, None]
    names = (f"{split}_nll", "prior_nll", "conditional_brier", "prior_conditional_brier")
    result = dict(zip(names, means.mean(0).tolist(), strict=True))
    gain = means[:, 1] - means[:, 0]
    return dict(
        **result,
        nll_improvement=gain.mean().item(),
        nll_improvement_se=gain.std(ddof=1).item() / math.sqrt(len(gain))
        if len(gain) > 1
        else None,
    )


def train(train_path, valid, out, *, device, seed, epochs, batch, width, test=None):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(seed)
    start = time.perf_counter()
    games, validation = load_games(train_path), load_games(valid)
    held_out = load_games(test) if test else []
    if not set(games).isdisjoint(validation):
        raise ValueError("training and validation games overlap")
    if not set(held_out).isdisjoint(games + validation):
        raise ValueError("test games overlap training or validation")
    train_rows, _ = examples(games, device)
    valid_rows, lengths = examples(validation, device)
    model = BeliefNet(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    config = dict(
        seed=seed,
        width=width,
        device=device,
        epochs=epochs,
        batch=batch,
        games=len(games),
        valid_games=len(validation),
        decisions=len(train_rows),
        valid_decisions=len(valid_rows),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    print(json.dumps(dict(**config, prepare_s=time.perf_counter() - start)), flush=True)
    best = math.inf
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(train_rows), device=device).split(batch):
            x, labels, log_prior = unpack(train_rows[indices])
            optimizer.zero_grad(set_to_none=True)
            loss = nll(model(x, labels, log_prior), labels).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.detach() * len(indices)
        scores = evaluate(model, valid_rows, lengths, batch, "valid")
        train_nll = total.item() / len(train_rows)
        if not (math.isfinite(scores["valid_nll"]) and math.isfinite(train_nll)):
            raise ValueError("non-finite belief loss")
        row = dict(epoch=epoch, train_nll=train_nll, **scores, seconds=time.perf_counter() - start)
        print(json.dumps(row), flush=True)
        if scores["valid_nll"] < best:
            best = scores["valid_nll"]
            checkpoint = dict(**config, **row, model=copy.deepcopy(model.state_dict()))
    with out.open("xb") as f:
        torch.save(checkpoint, f)
    print(json.dumps(dict(selected_epoch=checkpoint["epoch"], valid_nll=best)), flush=True)
    if held_out:
        del train_rows, valid_rows
        model.load_state_dict(checkpoint["model"])
        rows, lengths = examples(held_out, device)
        report = dict(
            selected_epoch=checkpoint["epoch"],
            test_games=len(held_out),
            test_decisions=len(rows),
            **evaluate(model, rows, lengths, batch, "test"),
        )
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_path", type=Path)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--test", type=Path, help="evaluate once after selecting by validation NLL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    if min(args.batch, args.epochs, args.width) < 1 or args.width % 4:
        parser.error("positive sizes required, width must be divisible by four")
    train(**vars(args))


if __name__ == "__main__":
    main()
