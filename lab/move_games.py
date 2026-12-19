"""Write complete Kahuna games from both seats sampling one frozen move policy.

Use a different seed for each data split. Repeat with the same checkpoint,
batch size, device and PyTorch environment to reproduce a stream.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lab.move_agent import MoveAgent


@torch.inference_mode()
def generate(path, out, *, games, batch, seed, device):
    if min(games, batch) < 1:
        raise ValueError("games and batch must be positive")
    batch = min(batch, games)
    agent = MoveAgent(path, weights="current")
    net = agent.net.to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    env = agent.env(batch, seed, record=True)

    # Assign indices before play so shorter games have no advantage at the cutoff.
    indices = list(range(batch))
    written = 0
    with out.open("x") as f:
        while written < games:
            rows = np.frombuffer(env.observe(), dtype="<f4").reshape(batch, -1)
            logp, _ = net(torch.from_numpy(rows.copy()).to(device))
            noise = torch.empty_like(logp).exponential_(generator=rng).log_()
            results = env.step((logp - noise).argmax(1).tolist())
            finished = (i for i, result in enumerate(results) if result != -2)
            for slot, actions in zip(finished, env.completed(), strict=True):
                index = indices[slot]
                if index >= games:
                    continue
                winner = results[slot] if results[slot] >= 0 else None
                game = dict(seed=seed, index=index, winner=winner, actions=actions)
                f.write(json.dumps(game, separators=(",", ":")) + "\n")
                indices[slot] += batch
                written += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=Path("lab/nn/mako-v1.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1536)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    generate(**vars(args))
    elapsed = time.perf_counter() - start
    print(json.dumps(dict(**vars(args), torch=torch.__version__, seconds=elapsed), default=str))


if __name__ == "__main__":
    main()
