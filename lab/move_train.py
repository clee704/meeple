"""Train an on-policy move network for Kahuna. See Ataraxos supplement §S3.4.

The acting seat sees the public board and its own hand. A shared transformer
predicts legal move logits and win/loss/draw logits. Spatial runs weight
legal sources equally. Earlier models weight legal actions equally.
"""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import kahuna_rs
import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy, scaled_dot_product_attention

TOKENS, INPUTS, MOVES = kahuna_rs.MOVE_SHAPE
BOARD_END = 1 + MOVES + TOKENS * INPUTS


class HistoryAttention(nn.Module):
    """Each board token attends to the mover's entire observed game, newest first."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32))
        self.event = nn.Embedding(kahuna_rs.HISTORY_VOCAB, 64, padding_idx=0)
        # Each of 3 decks of 24 cards bounds the deals, draws, cards spent
        # and skips before draws. Allow extra skips at the end of the game.
        self.age = nn.Parameter(torch.randn(4 * 3 * 24 + 4, 64) * 0.2)
        self.output = nn.Linear(32, width)

    def forward(self, board, ids):
        batch, length = ids.shape
        q = self.query(board).view(batch, TOKENS, 2, 16).transpose(1, 2)
        events = self.event(ids) + self.age[:length]
        k, v = events.view(batch, length, 2, 2, 16).permute(2, 0, 3, 1, 4).unbind()
        mask = ids[:, None, None, :] != 0
        x = scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return board + self.output(x.transpose(1, 2).reshape(batch, TOKENS, 32))


class MoveNet(nn.Module):
    def __init__(self, width, layers, history=False, expanded=False):
        super().__init__()
        inputs = kahuna_rs.EXPANDED_MOVE_SHAPE[1] if expanded else INPUTS
        self.board_end = 1 + MOVES + TOKENS * inputs
        self.project = nn.Linear(inputs, width)
        self.position = nn.Parameter(torch.randn(TOKENS, width) * 0.02)
        self.encoder = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    width, 4, 4 * width, dropout=0, batch_first=True, norm_first=True
                )
                for _ in range(layers)
            )
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, MOVES + 3))
        self.history = HistoryAttention(width) if history else None

    def forward(self, rows):
        legal = rows[:, 1 : MOVES + 1].bool()
        tokens = rows[:, MOVES + 1 : self.board_end].reshape(-1, TOKENS, self.project.in_features)
        x = self.project(tokens) + self.position
        if self.history is not None:
            x = self.history(x, rows[:, self.board_end :].long())
        x = self.encoder(x)
        logits = self.head(x[:, 0]).float()
        policy = logits[:, :MOVES].masked_fill(~legal, -1e9).log_softmax(-1)
        return policy, logits[:, MOVES:]


def move_network(config):
    if config.get("spatial"):
        from lab.spatial_move import SpatialMoveNet

        return SpatialMoveNet(history=not config["without_moves"])
    return MoveNet(
        config["width"],
        config["layers"],
        config.get("history", False),
        config.get("expanded", False),
    )


def targets(seats, results, values, *, ready=None):
    """Lambda returns over the same player's decisions, across game resets.

    When a chunk ends before that player acts again, bootstrap from their
    last prediction. That action gets zero advantage. If supplied, fill
    ready with the decisions that have a successor or terminal result.
    """
    n = seats.shape[1]
    indices = np.arange(n)
    future = np.full((2, n, 2, 3), np.nan, dtype=np.float32)
    lam = np.array([[0.5], [0.8]], dtype=np.float32)
    advantage = np.empty(seats.shape, dtype=np.float32)
    outcome = np.empty_like(values)
    labels = np.eye(3, dtype=np.float32)
    for t in reversed(range(len(seats))):
        done = results[t] != -2
        winner = results[t, done]
        for p in (0, 1):
            label = np.where(winner == -1, 2, winner != p)
            future[p, done] = labels[label, None, :]
        key = seats[t], indices
        v = values[t, :, None, :]
        ret = future[key]
        if ready is not None:
            ready[t] = ~np.isnan(ret[:, 0, 0])
        ret = np.where(np.isnan(ret), v, ret)
        delta = ret[:, 0] - values[t]
        advantage[t] = delta[:, 0] - delta[:, 1]
        outcome[t] = ret[:, 1]
        future[key] = (1 - lam) * v + lam * ret
    return advantage, outcome


def objective(net, x, old, actions, advantage, outcome, alpha):
    logp, logits = net(x)
    ratio = (logp - old).gather(1, actions[:, None]).squeeze(1).exp()
    gain = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    p = logp.exp()
    kl = (p * (logp - old)).sum(1)
    legal = x[:, 1 : MOVES + 1]
    if hasattr(net, "log_magnet"):
        magnet_kl = (p * (logp - net.log_magnet(legal.bool()))).sum(1)
    else:
        magnet_kl = (p * logp).sum(1) + legal.sum(1).log()
    return cross_entropy(logits, outcome) + (0.1 * kl + alpha * magnet_kl - gain).mean()


@torch.no_grad()
def collect(env, net, size, steps, device, *, carry=None):
    # Keep the original step batches so their histories need no extra padding.
    data = [batch for batch, _ in carry or ()]
    results = [[-2] * size] * len(data)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for _ in range(steps):
            obs = np.frombuffer(env.observe(), dtype="<f4").reshape(size, -1)
            x = torch.from_numpy(obs.copy()).to(device)
            old, logits = net(x)
            # Gumbel-max draw from the masked policy with one device-to-host copy.
            a = (old - torch.empty_like(old).exponential_().log()).argmax(1)
            results.append(env.step(a.tolist()))
            data.append((x, old, a, logits.softmax(1)))
    # History lengths vary across steps. Keep each batch at its own width.
    x, old, a, values = zip(*data, strict=True)
    results = np.asarray(results)
    seats = torch.stack([batch[:, 0] for batch in x]).long().cpu().numpy()
    ready = np.empty_like(results, dtype=bool) if carry is not None else None
    adv, outcome = targets(seats, results, torch.stack(values).cpu().numpy(), ready=ready)
    magnitude = np.abs(adv)
    if carry is not None:
        # Only one decision per seat and game can still need a successor.
        # Exclude other cells in retained batches from both sampling and the cutoff.
        pending = ~ready
        for t, (_, valid) in enumerate(carry):
            ready[t] &= valid
            pending[t] &= valid
        carry[:] = [(data[t], pending[t]) for t in np.flatnonzero(pending.any(1))]
    eligible = magnitude if ready is None else magnitude[ready]
    cutoff = max(0.01, np.quantile(eligible, 0.75)) if eligible.size else math.inf
    selected = magnitude >= cutoff
    if ready is not None:
        selected &= ready
    rows = []
    for t, mask in enumerate(selected):
        keep = np.flatnonzero(mask)
        if len(keep):
            rows.append((t, torch.as_tensor(keep, device=device)))
    tensors = (
        x,
        old,
        a,
        torch.as_tensor(adv, device=device),
        torch.as_tensor(outcome, device=device),
    )
    return tensors, rows, int((results != -2).sum())


def train(args):
    snapshots = set(args.snapshots)
    if snapshots and (not args.out or min(snapshots) < 1 or max(snapshots) >= args.iterations):
        raise ValueError("intermediate snapshots need --out and iterations before the final one")
    paths = {}
    if args.out:
        paths = {i: args.out.with_stem(f"{args.out.stem}-i{i}") for i in snapshots}
        paths[args.iterations] = args.out
        for path in paths.values():
            if path.exists():
                raise FileExistsError(path)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    spatial = getattr(args, "spatial", False)
    config = dict(
        width=args.width,
        layers=args.layers,
        history=spatial or args.history or args.recent,
        expanded=spatial or args.expanded,
        recent=spatial or args.recent,
    )
    if spatial:
        config.update(spatial=True, without_moves=args.without_moves)
    env = kahuna_rs.SelfPlay(
        args.batch, args.seed, config["history"], config["expanded"], config["recent"]
    )
    model = move_network(config).to(device)
    average = copy.deepcopy(model).requires_grad_(False)
    if spatial:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
        shuffle = random.Random(args.seed)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    carry = [] if spatial else None
    print(
        json.dumps(
            dict(
                device=str(device),
                batch=args.batch,
                steps=args.steps,
                **config,
                seed=args.seed,
                iterations=args.iterations,
                snapshots=sorted(snapshots),
                torch=torch.__version__,
                parameters=sum(p.numel() for p in model.parameters()),
            )
        ),
        flush=True,
    )
    for i in range(1, args.iterations + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        # The Stratego buffer reserves one decision per seat after the first iteration.
        steps = max(1, args.steps - 2) if spatial and i > 1 else args.steps
        tensors, rows, games = collect(env, model, args.batch, steps, device, carry=carry)
        if spatial:
            shuffle.shuffle(rows)
        if device.type == "cuda":
            torch.cuda.synchronize()
        collected = time.perf_counter()
        alpha = 0.05 / i**0.3
        if spatial:
            alpha = max(0.001, alpha)
        optimizer.param_groups[0]["lr"] = min(1e-4, max(5e-6, 0.5 / i**1.1))
        losses = []
        for t, keep in rows:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = objective(model, *(v[t][keep] for v in tensors), alpha)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.267)
            optimizer.step()
            losses.append(loss.detach())
        if not losses:
            raise ValueError("no advantages above the threshold, increase steps or batch size")
        with torch.no_grad():
            for ema, current in zip(average.parameters(), model.parameters(), strict=True):
                ema.lerp_(current, 0.001)
        loss = torch.stack(losses).mean().item()
        if not math.isfinite(loss):
            raise ValueError("non-finite training loss")
        end = time.perf_counter()
        del tensors
        report = dict(
            iteration=i,
            games=games,
            selected=sum(len(k) for _, k in rows),
            updates=len(rows),
            loss=loss,
            collect_s=collected - start,
            learn_s=end - collected,
            decisions_per_s=args.batch * steps / (end - start),
        )
        if spatial:
            report["steps"] = steps
        if device.type == "cuda":
            report.update(
                allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            )
        print(json.dumps(report), flush=True)
        if i in paths:
            with paths[i].open("xb") as f:
                torch.save(
                    dict(
                        **config,
                        iteration=i,
                        seed=args.seed,
                        model=average.state_dict(),
                        current=model.state_dict(),
                    ),
                    f,
                )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--steps", type=int, default=202)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument(
        "--expanded", action="store_true", help="retain both takes, discard types and scores"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--spatial", action="store_true", help="train the spatial model with the last 32 moves"
    )
    mode.add_argument("--history", action="store_true", help="attend to all observed events")
    mode.add_argument(
        "--recent",
        action="store_true",
        help="attend to the last 32 player actions and their outcomes",
    )
    parser.add_argument(
        "--without-moves", action="store_true", help="disable the move history in --spatial"
    )
    parser.add_argument(
        "--out", type=Path, help="save the final moving average and current weights for evaluation"
    )
    parser.add_argument(
        "--snapshots",
        type=int,
        nargs="+",
        default=(),
        help="save these earlier iterations next to --out",
    )
    args = parser.parse_args(argv)
    if args.spatial:
        from lab.spatial_move import LAYERS, WIDTH

        if args.expanded or args.width not in (None, WIDTH) or args.layers not in (None, LAYERS):
            parser.error(f"--spatial fixes the expanded input, width {WIDTH} and {LAYERS} layers")
        args.layers, args.width = LAYERS, WIDTH
    else:
        if args.without_moves:
            parser.error("--without-moves requires --spatial")
        if args.layers is None:
            args.layers = 3
        if args.width is None:
            args.width = 128
    if args.batch is None:
        args.batch = 1536 if args.spatial else 512
    if min(args.iterations, args.steps, args.batch, args.layers, args.width) < 1 or args.width % 4:
        parser.error("positive sizes required, width must be divisible by four")
    return args


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
