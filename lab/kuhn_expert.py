"""Two-step Gravel expert iteration on Kuhn, with a learned public-belief leaf."""

import argparse
import json
import random
from collections import deque

import numpy as np
import torch
from torch import nn

from lab.gravel_kuhn import Kuhn

TRUNK = ("", "p", "b")


def belief(game, policy):
    """At check-bet, give both players' beliefs for every possible own card."""
    reach = game.reaches(policy)["pb"]
    weights = game.chance * np.stack([reach[p, game.cards[p]] for p in (1, 0)])
    indices = np.asarray(game.groups)
    pairs = weights[np.arange(2)[:, None, None], indices]
    return pairs / pairs.sum(-1, keepdims=True)


def payoffs(game):
    return np.stack([game.payoff["pb" + a] for a in ("p", "b")], axis=1)


def resolve(game, b, prior, alpha, eta, k):
    """Exact K-step sequence average at the one-action subgame."""
    q = (b[0, :, :, None] * payoffs(game)[game.groups[0]]).sum(1)
    decay = (1 + eta * alpha) ** -np.arange(1, k + 1, dtype=float)[:, None, None]
    logits = decay * np.log(prior.clip(1e-300)) + (1 - decay) * q / alpha
    mass = np.exp(logits - logits.max(-1, keepdims=True))
    return (mass / mass.sum(-1, keepdims=True)).mean(0)


def continuation(game, b, policy, alpha):
    """Compute regularized value targets for both card conditionings."""
    p = policy[game.cards[0]]
    v = (p * (payoffs(game) - alpha * np.log((2 * p).clip(1e-300)))).sum(1)
    return (b * v[np.asarray(game.groups)]).sum(-1)


class Network(nn.Module):
    def __init__(self, inputs, width=64):
        super().__init__()
        self.a = nn.Linear(inputs, width)
        self.b = nn.Linear(width + inputs, width)
        self.out = nn.Linear(width * 2 + inputs, 6)

    def forward(self, x):
        x = torch.cat([x, nn.functional.gelu(self.a(x))], -1)
        return self.out(torch.cat([x, nn.functional.gelu(self.b(x))], -1))


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


class Expert:
    def __init__(self, game, alpha, eta, k):
        self.game = game
        self.alpha, self.eta, self.k = alpha, eta, k
        self.policy, self.value = Network(16), Network(12)
        # The root deal is fixed. Its network input only varies by public
        # history. At a re-solve, the final flag identifies the new root.
        self.root = np.column_stack([np.eye(4)[:3], np.full((3, 12), 0.5)])

    @torch.no_grad()
    def initial(self, x):
        return self.policy(tensor(x)).double().view(-1, 3, 2).softmax(-1).numpy()

    def endgame(self, b):
        x = np.r_[0, 0, 0, 1, b.ravel()]
        prior = self.initial(x)[0]
        avg = resolve(self.game, b, prior, self.alpha, self.eta, self.k)
        return x, avg, continuation(self.game, b, avg, self.alpha)

    @torch.no_grad()
    def search(self, exact=False):
        policy = dict(zip(TRUNK, self.initial(self.root), strict=True))
        history = []
        for _ in range(self.k):
            b = belief(self.game, policy)
            if exact:
                leaf = self.endgame(b)[2]
            else:
                leaf = self.value(tensor(b.ravel())).double().numpy().reshape(2, 3)
            policy = self.game.update(policy, self.alpha, self.eta, True, leaf=leaf)
            history.append(policy)
        # Neither player has an earlier own action in this two-ply trunk.
        avg = {h: np.mean([p[h] for p in history], axis=0) for h in TRUNK}
        avg["pb"] = self.endgame(belief(self.game, avg))[1]
        return avg, history


def train(args, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    game = Kuhn()
    expert = Expert(game, args.alpha, args.eta, args.steps)
    optimizer = torch.optim.Adam(
        [*expert.policy.parameters(), *expert.value.parameters()], lr=args.lr
    )
    root, boundary = deque(maxlen=256), deque(maxlen=256)
    for epoch in range(args.epochs + 1):
        avg, history = expert.search()
        if epoch in (0, 10, 50, 100, 200, 500, 1000, 2000, args.epochs):
            exact, _ = expert.search(exact=True)
            b = belief(game, avg)
            truth = continuation(game, b, avg["pb"], args.alpha)
            with torch.no_grad():
                estimate = expert.value(tensor(b.ravel())).numpy().reshape(2, 3)
            metrics = dict(
                seed=seed, epoch=epoch, steps=args.steps, alpha=args.alpha, eta=args.eta, lr=args.lr
            )
            for name, pi in (("learned", avg), ("resolved", exact)):
                metrics[name] = game.evaluate(pi, args.oracle)
            metrics["boundary_rmse"] = float(np.sqrt(np.mean((estimate - truth) ** 2)))
            print(json.dumps(metrics), flush=True)
        if epoch == args.epochs:
            break
        root.extend((x, avg[h]) for x, h in zip(expert.root, TRUNK, strict=True))
        # Expose the networks to successors of both the final policy and
        # intermediate search iterates. Only check-bet needs a value target.
        for pi in (avg, rng.choice(history)):
            boundary.append(expert.endgame(belief(game, pi)))
        for _ in range(args.updates):
            x, target = zip(*rng.choices(root, k=32), strict=True)
            y, policy, value = zip(*rng.choices(boundary, k=32), strict=True)
            inputs = tensor(x + y)
            logp = expert.policy(inputs).view(-1, 3, 2).log_softmax(-1)
            policy_loss = -(tensor(target + policy) * logp).sum(-1).mean()
            value_loss = nn.functional.mse_loss(
                expert.value(inputs[32:, 4:]), tensor(value).flatten(1)
            )
            optimizer.zero_grad(set_to_none=True)
            loss = policy_loss + value_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            optimizer.step()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[37, 38, 39])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.03)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--oracle", action="store_true")
    args = p.parse_args()
    if min(args.steps, args.epochs, args.updates, args.alpha, args.eta, args.lr) <= 0:
        p.error("all training parameters must be positive")
    torch.set_num_threads(1)
    for seed in args.seeds:
        train(args, seed)


if __name__ == "__main__":
    main()
