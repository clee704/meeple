"""Validate Gravel on the complete Kuhn tree and with exact two-ply cutoffs."""

import argparse
import json
from itertools import product

import kahuna_rs
import numpy as np

from meeple.games import registry


class Kuhn:
    """Cache native terminal rewards and information sets in chance order."""

    def __init__(self):
        root = registry.make("kuhn").new_initial_state()
        deals, self.chance = map(np.array, zip(*root.chance_outcomes(), strict=True))
        states = [root.apply_action(int(d)) for d in deals]
        self.cards = np.array(
            [[int(s.information_state_key(p).split(":")[0]) for s in states] for p in (0, 1)]
        )
        self.actor = {}
        self.payoff = {}
        self._visit("", states)
        self.groups = [[np.flatnonzero(cards == c) for c in range(3)] for cards in self.cards]

    def _visit(self, h, states):
        if states[0].is_terminal():
            self.payoff[h] = np.array([s.returns()[0] for s in states], dtype=float)
            return
        self.actor[h] = states[0].current_player()
        for action, symbol in enumerate(("p", "b")):
            self._visit(h + symbol, [s.apply_action(action) for s in states])

    def uniform(self):
        return {h: np.full((3, 2), 0.5) for h in self.actor}

    def reaches(self, policy):
        """Per-seat realization weights indexed by public history and own card."""
        reach = {"": np.ones((2, 3))}
        for h, player in self.actor.items():
            for a, symbol in enumerate(("p", "b")):
                if h + symbol in self.actor:
                    child = reach[h].copy()
                    child[player] *= policy[h][:, a]
                    reach[h + symbol] = child
        return reach

    def update(self, policy, alpha, eta, cutoff, *, leaf=None):
        """Condition on the acting card before improving any strategy."""
        reach = self.reaches(policy)
        values = self.payoff.copy()
        new = {}
        for h, p in reversed(self.actor.items()):
            if leaf is not None and h == "pb":
                # Seat 1 acts immediately above the cutoff. The predictor
                # returns seat-zero utilities conditional on either hand.
                values[h] = leaf[1, self.cards[1]]
                continue
            sign = 1 - 2 * p
            rows = sign * np.stack([values[h + a] for a in ("p", "b")], axis=1)
            # A fixed private history makes the mover's own reach cancel.
            mass = self.chance * reach[h][1 - p, self.cards[1 - p]]
            new[h] = np.empty((3, 2))
            values[h] = np.empty_like(mass)
            for card, ids in enumerate(self.groups[p]):
                prior = policy[h][card]
                w, q = mass[ids], rows[ids]
                if cutoff and h == "pb":
                    # The only nonterminal boundary has one action left.
                    # Re-solve there on the current belief, including the
                    # regularization charge, without revealing the other card.
                    prior = leaf_policy(w, q, alpha)
                improved, backed = kahuna_rs.gravel_node(prior, q, w, eta, alpha)
                new[h][card] = prior if cutoff and h == "pb" else improved
                values[h][ids] = sign * np.array(backed)
            if leaf is not None and h == "p":
                # For the root backup, replace the bet branch by the value
                # conditional on seat zero's card. Keep seat one's KL term.
                values[h] += policy[h][self.cards[1], 1] * (leaf[0, self.cards[0]] - values["pb"])
        return new

    def expected(self, policy):
        """Expected chip return to seat zero, without regularization."""
        values = self.payoff.copy()
        for h, p in reversed(self.actor.items()):
            pass_p = policy[h][self.cards[p], 0]
            values[h] = pass_p * values[h + "p"] + (1 - pass_p) * values[h + "b"]
        return float(self.chance @ values[""])

    def best(self, policy, player):
        # A pure reply fixes one action per information set, shared across
        # hidden deals. Each seat has two public decisions and three cards.
        histories = [h for h, p in self.actor.items() if p == player]
        utilities = []
        for actions in product((0, 1), repeat=3 * len(histories)):
            reply = np.eye(2)[list(actions)].reshape(-1, 3, 2)
            both = policy | dict(zip(histories, reply, strict=True))
            utilities.append((1 - 2 * player) * self.expected(both))
        return max(utilities)

    def evaluate(self, policy, oracle=False):
        v = self.expected(policy)
        br0, br1 = self.best(policy, 0), self.best(policy, 1)
        result = dict(value=v, gains=[br0 - v, br1 + v], exploitability=(br0 + br1) / 2)
        if oracle:
            import pyspiel

            table = {
                f"{c}{h}": list(enumerate(row.tolist()))
                for h, probs in policy.items()
                for c, row in enumerate(probs)
            }
            check = pyspiel.exploitability(pyspiel.load_game("kuhn_poker"), table)
            result["oracle_error"] = abs(check - result["exploitability"])
            if not result["oracle_error"] < 1e-10:
                raise ValueError("best responses disagree with the OpenSpiel oracle")
        return result


def leaf_policy(weights, payoffs, alpha):
    q = weights @ payoffs / weights.sum()
    mass = np.exp((q - q.max()) / alpha)
    return mass / mass.sum()


def solve(game, alpha, eta, steps, cutoff=False):
    """Yield the sequence-form average at requested iterations, including zero."""
    if alpha <= 0 or eta <= 0 or not steps or min(steps) < 0:
        raise ValueError("need positive alpha and eta and nonnegative iteration counts")
    policy = game.uniform()
    total = {h: np.zeros_like(p) for h, p in policy.items()}
    if 0 in steps:
        yield 0, policy
    for k in range(1, max(steps) + 1):
        policy = game.update(policy, alpha, eta, cutoff)
        reach = game.reaches(policy)
        for h, p in game.actor.items():
            total[h] += reach[h][p, :, None] * policy[h]
        if k in steps:
            average = {h: mass / mass.sum(1, keepdims=True) for h, mass in total.items()}
            if cutoff:
                # The deployed boundary belief uses the averaged trunk.
                average["pb"] = game.update(average, alpha, eta, True)["pb"]
            yield k, average


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle", action="store_true", help="also check exploitability with OpenSpiel"
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 2, 16, 128, 1024, 8192])
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.1, 0.03, 0.01])
    parser.add_argument("--eta", type=float, default=0.05)
    args = parser.parse_args()
    game = Kuhn()
    for cutoff in (False, True):
        for alpha in args.alpha:
            for k, policy in solve(game, alpha, args.eta, args.steps, cutoff):
                print(
                    json.dumps(
                        dict(
                            depth=2 if cutoff else 3,
                            alpha=alpha,
                            eta=args.eta,
                            steps=k,
                            **game.evaluate(policy, args.oracle),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
