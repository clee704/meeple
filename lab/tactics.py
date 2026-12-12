"""Turn logged self-play games (`lab.tournament --log`) into a tactics report.

    python3 -m lab.tactics LOG.jsonl [LOG.jsonl ...] [--positions N] [--out PATH]

Replays every game, compares each searched decision with the 1-ply greedy
move (`HeuristicAgent(evaluate)`), and writes Markdown: how the search plays
(turn shape, card use, end-of-turn choices, island control and winning),
how its choices differ from greedy by action kind, and the N most confident
disagreements rendered as positions from the mover's point of view.
"""

import argparse
import json
import random
from collections import Counter, defaultdict

from lab import _env  # noqa: F401
from meeple.ai.heuristic import HeuristicAgent
from meeple.games.kahuna.engine import KahunaGame, KahunaState
from meeple.games.kahuna.graph import BRIDGES, ISLAND_BRIDGES, ISLANDS, MAJORITY
from meeple.games.kahuna.heuristic import evaluate
from meeple.games.kahuna.view import KahunaView

VIEW = KahunaView()
GREEDY = HeuristicAgent(evaluate)


def action_kind(action: int) -> str:
    meta = VIEW.action_metadata(action)
    if meta["kind"] == "remove":
        return "remove(2 same)" if meta["spend"][0] == meta["spend"][1] else "remove(pair)"
    return meta["kind"]


def action_name(action: int, s: KahunaState) -> str:
    meta = VIEW.action_metadata(action)
    k = meta["kind"]
    if k == "place":
        return f"place {'-'.join(meta['islands'])} paying {meta['spend'][0]}"
    if k == "remove":
        return f"remove opp {'-'.join(meta['islands'])} paying {'+'.join(meta['spend'])}"
    if k == "take_faceup":
        return f"end turn: take face-up {s.face_up[meta['slot']]}"
    if k == "discard":
        return f"discard {meta['island']} face-down"
    return {"draw_blind": "end turn: draw blind", "skip": "end turn: skip"}[k]


def render(s: KahunaState, me: int) -> list[str]:
    """The position as the mover sees it (no opponent hand, no pile order)."""
    opp = 1 - me
    lines = [
        f"- Round {s.scoring_count + 1} of 3; scores me {s.scores[me]:g}, opp {s.scores[opp]:g}; "
        f"pile {len(s.pile)}, face-up {[c or '-' for c in s.face_up]}, "
        f"discards {len(s.discard) + sum(len(h) for h in s.hidden_discards)}",
        f"- My hand: {' '.join(sorted(s.hands[me])) or '(empty)'}; opp holds "
        f"{len(s.hands[opp])}; already played a card this turn: {s.played_card_this_turn}; "
        f"opp skipped last turn: {s.previous_turn_was_skip}",
        f"- Islands controlled: me {s._controlled_islands(me)}, opp {s._controlled_islands(opp)}",
    ]
    rows = []
    for island in ISLANDS:
        mine = s._bridge_count(me, island)
        theirs = s._bridge_count(opp, island)
        if not (mine or theirs):
            continue
        owner = {me: " (mine)", opp: " (opp's)"}.get(s._controller(island), "")
        rows.append(
            f"{island} {mine}-{theirs}/{len(ISLAND_BRIDGES[island])} need {MAJORITY[island]}{owner}"
        )
    lines.append("- Bridges me-opp/lines: " + ("; ".join(rows) or "none"))
    for who, label in ((me, "My"), (opp, "Opp")):
        owned = ["-".join(BRIDGES[pos]) for pos, o in enumerate(s.bridges) if o == who]
        lines.append(f"- {label} bridges: {', '.join(owned) or 'none'}")
    return lines


class Report:
    def __init__(self):
        self.games = 0
        self.seat0_wins = 0
        self.premature = 0
        self.margins = Counter()
        self.decisions = 0
        self.agree = 0
        self.kind_pairs = Counter()  # (greedy kind, search kind) where they differ
        self.turn_end = defaultdict(Counter)  # round -> end-of-turn kind
        self.cards_per_turn = defaultdict(list)  # round -> cards spent in turn
        self.hand_after_turn = defaultdict(list)
        self.played_kinds = defaultdict(Counter)  # round -> place/remove counts
        self.discard_turns = Counter()  # number of face-down discards in a turn
        self.control_at_scoring = defaultdict(Counter)  # round -> island -> times controlled
        self.scorings = Counter()
        self.island_final = defaultdict(lambda: [0, 0])  # island -> [wins, games] when held
        self.lead_after_r1 = Counter()  # (led r1 control, won) counts
        # (next scoring, mover's island lead sign) -> {took the last card: count}
        self.last_card = defaultdict(Counter)
        self.positions = []

    def add_game(self, game: dict, positions_per_game: int):
        self.games += 1
        winner = game["winner"]
        self.seat0_wins += winner == 0
        self.margins[abs(game["scores"][0] - game["scores"][1])] += 1
        by_t = {d["t"]: d for d in game["decisions"]}
        s = KahunaGame().new_initial_state()
        turn_cards = 0
        turn_discards = 0
        candidates = []
        rng = random.Random(0)
        for t, a in enumerate(game["actions"]):
            p = s.current_player()
            d = by_t.get(t)
            if d is not None:
                candidates += self._decision(s, a, d, winner, game, rng)
            if p >= 0:
                kind = action_kind(a)
                rnd = s.scoring_count + 1
                if kind == "place":
                    turn_cards += 1
                    self.played_kinds[rnd][kind] += 1
                elif kind.startswith("remove"):
                    turn_cards += 2
                    self.played_kinds[rnd][kind] += 1
                elif kind == "discard":
                    turn_discards += 1
                else:
                    self.turn_end[rnd][kind] += 1
                    left = len(s.pile) + sum(f is not None for f in s.face_up)
                    if left == 1 and rnd <= 3:
                        lead = s._controlled_islands(p) - s._controlled_islands(1 - p)
                        self.last_card[(rnd, (lead > 0) - (lead < 0))][kind != "skip"] += 1
                    self.cards_per_turn[rnd].append(turn_cards)
                    # Hand size once the turn's draw (if any) lands.
                    self.hand_after_turn[rnd].append(len(s.hands[p]) + (kind != "skip"))
                    if turn_discards:
                        self.discard_turns[turn_discards] += 1
                    turn_cards = turn_discards = 0
            before = s.scoring_count
            s = s.apply_action(a)
            if s.scoring_count > before and s.scoring_count < 3:
                self._scoring(s, s.scoring_count, winner)
        if s.premature_winner is not None:
            self.premature += 1
        else:
            self._scoring(s, 3, winner)
        candidates.sort(key=lambda c: -c[0])
        self.positions += candidates[:positions_per_game]

    def _scoring(self, s: KahunaState, rnd: int, winner):
        self.scorings[rnd] += 1
        for island in ISLANDS:
            c = s._controller(island)
            if c is not None:
                self.control_at_scoring[rnd][island] += 1
                if rnd == 3:
                    self.island_final[island][0] += c == winner
                    self.island_final[island][1] += 1
        if rnd == 1:
            lead = s._controlled_islands(0) - s._controlled_islands(1)
            if lead and winner is not None:
                self.lead_after_r1[(lead > 0) == (winner == 0)] += 1

    def _decision(self, s, a, d, winner, game, rng):
        self.decisions += 1
        greedy = GREEDY.select_action(s, rng)
        if greedy == a:
            self.agree += 1
            return []
        self.kind_pairs[(action_kind(greedy), action_kind(a))] += 1
        stats = {act: (v, q) for act, v, q in d["stats"]}
        n = sum(v for v, _ in stats.values()) or 1
        top_v, top_q = stats[a]
        g_v, g_q = stats.get(greedy, (0, None))
        confidence = top_v / n - g_v / n
        if top_v / n < 0.4 or g_q is None:
            return []
        ranked = sorted(stats.items(), key=lambda kv: -kv[1][0])[:4]
        me = s.current_player()
        text = [
            f"### Game {game['index']} (seed {game['seed']}), action {d['t']}, "
            f"mover {'won' if winner == me else 'lost'}",
            "",
            *render(s, me),
            "- Search: "
            + "; ".join(f"{action_name(act, s)} {v / n:.0%} ({q:+.2f})" for act, (v, q) in ranked),
            f"- Greedy: {action_name(greedy, s)} {g_v / n:.0%} ({g_q:+.2f}); "
            f"value gap {top_q - g_q:+.2f}",
            "",
        ]
        return [(confidence, text)]

    def markdown(self, positions: int) -> str:
        out = ["# Kahuna self-play report", ""]
        g = self.games
        out += [
            f"- Games: {g}; seat 0 (first player) won {self.seat0_wins} "
            f"({self.seat0_wins / g:.0%}); premature ends {self.premature}",
            "- Final margin: " + ", ".join(f"{m:g}: {c}" for m, c in sorted(self.margins.items())),
            f"- Searched decisions: {self.decisions}; greedy picks the same action in "
            f"{self.agree / max(self.decisions, 1):.0%}",
        ]
        r1 = self.lead_after_r1
        if r1:
            out.append(
                f"- Leading in islands at scoring 1 wins the game "
                f"{r1[True] / (r1[True] + r1[False]):.0%} of the time "
                f"({r1[True] + r1[False]} games with a lead)"
            )
        out += ["", "## Turn shape by round", ""]
        out.append(
            "| Round | Turns | Cards spent/turn | Hand after turn | Draw blind | "
            "Take face-up | Skip | Places | Removes (2 same / pair) |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|")
        for rnd in sorted(self.turn_end):
            ends = self.turn_end[rnd]
            turns = sum(ends.values())
            kinds = self.played_kinds[rnd]
            label = "final turns" if rnd == 4 else rnd
            out.append(
                f"| {label} | {turns} | {_mean(self.cards_per_turn[rnd]):.2f} | "
                f"{_mean(self.hand_after_turn[rnd]):.2f} | {ends['draw_blind'] / turns:.0%} | "
                f"{ends['take_faceup'] / turns:.0%} | {ends['skip'] / turns:.0%} | "
                f"{kinds['place']} | {kinds['remove(2 same)']} / {kinds['remove(pair)']} |"
            )
        out.append("")
        out.append(
            "Face-down discard turns by number of cards discarded: "
            + (", ".join(f"{k}: {v}" for k, v in sorted(self.discard_turns.items())) or "none")
        )
        out += ["", "## Scoring timing", ""]
        out.append(
            "A scoring fires at the end of the turn whose draw takes the last card "
            "from the pile and face-up row (scoring 3 starts one final turn each). "
            "Turns ending with exactly one card left, by the mover's island lead: "
            "how often the mover took that card."
        )
        out.append("")
        out.append("| Next scoring | Ahead | Tied | Behind |")
        out.append("|---|---|---|---|")
        for rnd in (1, 2, 3):
            cells = []
            for lead in (1, 0, -1):
                c = self.last_card[(rnd, lead)]
                n = c[True] + c[False]
                cells.append(f"{c[True] / n:.0%} of {n}" if n else "-")
            out.append(f"| {rnd} | {' | '.join(cells)} |")
        out += ["", "## Island control", ""]
        out.append("| Island | Lines | Held at scoring 1 | 2 | 3 | Holder of it at the end won |")
        out.append("|---|---|---|---|---|---|")
        for island in sorted(
            ISLANDS, key=lambda i: -sum(self.control_at_scoring[r][i] for r in (1, 2, 3))
        ):
            row = [
                f"{self.control_at_scoring[r][island] / max(self.scorings[r], 1):.0%}"
                for r in (1, 2, 3)
            ]
            wins, held = self.island_final[island]
            won = f"{wins / held:.0%} of {held}" if held else "-"
            out.append(f"| {island} | {len(ISLAND_BRIDGES[island])} | {' | '.join(row)} | {won} |")
        out += ["", "## Where the search departs from greedy", ""]
        out.append("| Greedy would | Search did | Count |")
        out.append("|---|---|---|")
        for (gk, sk), c in self.kind_pairs.most_common(15):
            out.append(f"| {gk} | {sk} | {c} |")
        out += ["", f"## {positions} confident disagreements", ""]
        out.append(
            "Search share and mean value (+1 win, -1 loss) per option, from the "
            "mover's view; only the search's top 4 options are listed."
        )
        out.append("")
        self.positions.sort(key=lambda c: -c[0])
        for _, text in self.positions[:positions]:
            out += text
        return "\n".join(out) + "\n"


def _mean(xs: list) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--positions", type=int, default=30)
    ap.add_argument("--per-game", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = Report()
    for path in args.logs:
        with open(path) as f:
            for line in f:
                report.add_game(json.loads(line), args.per_game)
    text = report.markdown(args.positions)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
