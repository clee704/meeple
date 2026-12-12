"""Train the `leaf="nn"` value net on a `lab/nn_data.py` dataset.

An MLP (ReLU hidden layers, sigmoid output) of the mover's win probability,
trained with AdamW and dropout on the training games and stopped on validation log-loss.
Prints validation log-loss and accuracy for a constant (the training mean),
the linear leaf (`lab/value.py`'s logit) and the net on the same positions,
checks that the Rust forward pass agrees with the model, and only then
writes the weights for `lab/rs_agent.py`. `--target` picks the training
label: `result` (the final result), `search` (the logged search value, else
the result) or
`mix` (their mean where a search value exists, else the result). Validation
always scores against the final result, and also reports the logged search
values themselves on the positions that have them.

    uv run --no-project --python 3.14 --with torch --with numpy --with $MAC \\
        python -m lab.nn_train lab/selfplay/nn-data.npz --hidden 64 64
"""

import argparse
import copy
import json
import math
import os
import random
import stat
import struct
import tempfile
import zlib

import kahuna_rs
import numpy as np
import torch
from torch import nn

from lab.nn_data import DEFAULT_GLOBS, _games
from lab.rs_agent import NN_WEIGHTS, load_nn
from meeple.games.kahuna.engine import KahunaGame

# Largest |torch - Rust| logit accepted; both run in f32.
PARITY = 1e-3


def mlp(sizes: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def save_nn(path, model: nn.Sequential, sizes: list[int]):
    """`KNN1`, the layer count, the widths (u32), then each layer's weight
    (row-major) and bias as little-endian f32."""
    flat = []
    for layer in model:
        if isinstance(layer, nn.Linear):
            flat.append(layer.weight.detach().cpu().numpy().ravel())
            flat.append(layer.bias.detach().cpu().numpy())
    flat = np.concatenate(flat).astype("<f4")
    with open(path, "wb") as f:
        f.write(b"KNN1" + struct.pack(f"<I{len(sizes)}I", len(sizes), *sizes) + flat.tobytes())


def metrics(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Log-loss over all positions; accuracy over positions not drawn."""
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    decided = y != 0.5
    acc = float(np.mean((p[decided] > 0.5) == (y[decided] == 1)))
    return loss, acc


def predict(model, x16: np.ndarray, batch=65536) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x16), batch):
            out.append(
                model(torch.from_numpy(x16[i : i + batch].astype(np.float32))).squeeze(1).numpy()
            )
    return np.concatenate(out)


def target(y: np.ndarray, search: np.ndarray, kind: str) -> np.ndarray:
    """Training labels: the result, the search value or their mean, falling
    back to the result where no search value was logged."""
    if kind == "result":
        return y
    has = np.isfinite(search)
    t = y.copy()
    t[has] = search[has] if kind == "search" else (y[has] + search[has]) / 2
    return t


def train(x, y, train_idx, val_idx, sizes, args, label=None):
    epochs, lr, batch, patience, seed = args.epochs, args.lr, args.batch, args.patience, args.seed
    torch.manual_seed(seed)
    model = mlp(sizes, args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=1)
    loss_fn = nn.BCEWithLogitsLoss()
    label = y if label is None else label
    xv, yv = x[val_idx], y[val_idx]
    best, best_state, bad = math.inf, None, 0
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        for i in range(0, len(order), batch):
            idx = np.sort(order[i : i + batch])
            xb = torch.from_numpy(x[idx].astype(np.float32))
            yb = torch.from_numpy(label[idx])
            opt.zero_grad()
            loss_fn(model(xb).squeeze(1), yb).backward()
            opt.step()
        val_loss, val_acc = metrics(1 / (1 + np.exp(-predict(model, xv))), yv)
        sched.step(val_loss)
        print(f"epoch {epoch + 1}: val log-loss {val_loss:.4f} acc {val_acc:.4f}", flush=True)
        if val_loss < best - 1e-4:
            best, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def check_rust(model, path, globs, count=40) -> float:
    """Max |torch - Rust| logit over the first `count` decision states of
    validation games, with the weights read back from `path`. Raises
    ValueError if Rust rejects the net or there is no state to compare."""
    sizes, weights = load_nn(path)
    worst, seen = 0.0, 0
    model.eval()
    for _, rec in _games(globs):
        actions = rec["actions"]
        if zlib.crc32(np.asarray(actions, dtype=np.int16).tobytes()) % 4:
            continue
        raw, *_ = kahuna_rs.encode_game(actions)
        x = np.frombuffer(raw, dtype="<f4").reshape(-1, kahuna_rs.NUM_INPUTS)
        with torch.no_grad():
            want = model(torch.from_numpy(x.copy())).squeeze(1).numpy()
        k = 0
        s = KahunaGame().new_initial_state()
        for i, action in enumerate(actions, 1):
            s = s.apply_action(action)
            # Rows of `x` are the states with a player to move, as here; any
            # error of Rust's on such a state is the net's, so it propagates.
            if s.is_terminal() or s.current_player() < 0:
                continue
            got = kahuna_rs.nn_logit(actions[:i], sizes, weights)
            # max() would keep `worst` over a NaN difference.
            if not (math.isfinite(got) and math.isfinite(want[k])):
                raise ValueError(f"non-finite logit: Rust {got}, torch {want[k]}")
            worst = max(worst, abs(got - float(want[k])))
            k += 1
            seen += 1
            if seen >= count:
                return worst
    if not seen:
        raise ValueError(f"no validation decision states in {globs} to check the net on")
    return worst


def publish(model, sizes, out, globs) -> float:
    """Write the net to `out` only once Rust loads and agrees with it; return
    the worst logit difference. Stages to a file of its own beside `out`, so
    concurrent runs never publish each other's unchecked weights."""
    # A non-finite weight can leave every checked logit finite.
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("non-finite weights")
    prefix, folder = os.path.basename(out) + ".", os.path.dirname(out) or "."
    fd, staged = tempfile.mkstemp(prefix=prefix, dir=folder)
    os.close(fd)
    try:
        save_nn(staged, model, sizes)
        worst = check_rust(model, staged, globs)
        if worst > PARITY:
            raise ValueError(f"Rust vs torch max |logit diff| {worst:.2e} > {PARITY}")
        # mkstemp makes the file 0600: keep the net's mode, or the umask's
        # default for a new one, so readers under other accounts keep access.
        try:
            mode = stat.S_IMODE(os.stat(out).st_mode)
        except FileNotFoundError:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
        os.chmod(staged, mode)
        os.replace(staged, out)
    finally:
        if os.path.exists(staged):
            os.remove(staged)
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", nargs="?", default="lab/selfplay/nn-data.npz")
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wd", type=float, default=0.02, help="AdamW weight decay")
    ap.add_argument("--dropout", type=float, default=0.6)
    ap.add_argument(
        "--target",
        choices=("result", "search", "mix"),
        default="result",
        help="training label; validation always uses the result",
    )
    ap.add_argument("--out", default=str(NN_WEIGHTS))
    ap.add_argument(
        "--globs", nargs="*", default=list(DEFAULT_GLOBS), help="logs for the Rust check"
    )
    args = ap.parse_args()
    torch.set_num_threads(4)
    random.seed(args.seed)

    d = np.load(args.data)
    x, y, val = d["x"], d["y"], d["val"]
    train_idx, val_idx = np.flatnonzero(~val), np.flatnonzero(val)
    # Datasets built before search values were logged have no `search`.
    search = d["search"] if "search" in d else np.full(len(y), np.nan, dtype=np.float32)
    has = np.isfinite(search)
    print(
        f"train {len(train_idx)} positions, validation {len(val_idx)}; "
        f"search values on {has[train_idx].sum()} train, {has[val_idx].sum()} validation; "
        f"target {args.target}"
    )
    sizes = [x.shape[1], *args.hidden, 1]
    label = target(y, search, args.target).astype(np.float32)
    model = train(x, y, train_idx, val_idx, sizes, args, label)

    yv = y[val_idx]
    preds = {
        "constant": np.full(len(val_idx), y[train_idx].mean()),
        "linear (value.py)": 1 / (1 + np.exp(-d["fit_logit"][val_idx])),
        f"net {'x'.join(map(str, args.hidden))}": 1 / (1 + np.exp(-predict(model, x[val_idx]))),
    }
    # The linear leaf was fitted on all games of some logs; `unseen` drops
    # those so it is held out too.
    unseen = ~d["fit_seen"][val_idx]
    rows = {name: (*metrics(p, yv), *metrics(p[unseen], yv[unseen])) for name, p in preds.items()}
    print(f"validation: all {len(yv)} positions | {unseen.sum()} unseen by the linear fit")
    print(
        "| leaf | log-loss | accuracy | unseen log-loss | unseen accuracy |\n|---|---|---|---|---|"
    )
    for name, r in rows.items():
        print(f"| {name} | " + " | ".join(f"{v:.4f}" for v in r) + " |")
    sv = has[val_idx]
    if sv.any():
        net = list(preds.values())[-1]
        print(
            f"validation positions with a search value ({sv.sum()}): "
            "search log-loss {:.4f} accuracy {:.4f}; net {:.4f} {:.4f}".format(
                *metrics(search[val_idx][sv], yv[sv]), *metrics(net[sv], yv[sv])
            )
        )
    worst = publish(model, sizes, args.out, args.globs)
    print(f"wrote {args.out}; Rust vs torch max |logit diff| {worst:.2e}")
    print(json.dumps({k: list(v) for k, v in rows.items()}))


if __name__ == "__main__":
    main()
