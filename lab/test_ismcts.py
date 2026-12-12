"""Run from the repo root: python3 -m unittest discover -s lab"""

import os
import random
import subprocess
import unittest
from unittest import mock

from lab import (
    _env,  # noqa: F401
    value,
)
from lab.ismcts import ISMCTSAgent, _player_key
from lab.llm import SYSTEM_PROMPT, LLMAgent, _parse_move, describe_position
from lab.rules import RULES
from lab.tactics import Report
from lab.tournament import play_game
from meeple.games.kahuna.engine import DISCARD_BASE, KahunaGame


def _advance(seed: int, decisions: int):
    rng = random.Random(seed)
    s = KahunaGame().new_initial_state()
    n = 0
    while not s.is_terminal():
        if s.current_player() < 0:
            o, p = zip(*s.chance_outcomes(), strict=True)
            s = s.apply_action(rng.choices(o, p)[0])
        elif n >= decisions:
            return s
        else:
            s = s.apply_action(rng.choice(s.legal_actions()))
            n += 1
    return s


class ISMCTSTest(unittest.TestCase):
    def test_returns_legal_action(self):
        for seed in range(5):
            s = _advance(seed, 10 * seed + 3)
            if s.is_terminal():
                continue
            a = ISMCTSAgent(iterations=50).select_action(s, random.Random(seed))
            self.assertIn(a, s.legal_actions())

    def test_trees_sum_root_visits(self):
        s = _advance(1, 13)
        for parallel in (0, 1):
            agent = ISMCTSAgent(iterations=40, trees=2, parallel=parallel)
            a = agent.select_action(s, random.Random(0))
            self.assertIn(a, s.legal_actions())
            self.assertEqual(agent.last_iterations, 80)
            visits = sum(ch.visits for ch in agent.last_root.children.values())
            self.assertEqual(visits, 80)

    def test_fitted_leaf(self):
        s = _advance(1, 13)
        agent = ISMCTSAgent(iterations=60, leaf="fit")
        self.assertIn(agent.select_action(s, random.Random(0)), s.legal_actions())
        self.assertLess(abs(value.logit(s)), 10.0)

    def test_tree_keys_are_root_observations(self):
        s = _advance(2, 40)
        me = s.current_player()
        agent = ISMCTSAgent(iterations=200, rollout="trunc")
        agent.select_action(s, random.Random(0))
        root = agent.last_root
        legal_keys = {_player_key(me, a, me) for a in s.legal_actions()}
        self.assertTrue(set(root.children) <= legal_keys)
        # Below the root, opponent discards must be masked and opponent
        # blind draws must not reveal the card.
        stack = [root]
        while stack:
            node = stack.pop()
            for key, child in node.children.items():
                if key.startswith(f"{1 - me}:"):
                    self.assertFalse(
                        key.split(":")[1].isdigit() and int(key.split(":")[1]) >= DISCARD_BASE
                    )
                if key.startswith(f"chance:hand{1 - me}"):
                    self.assertNotIn("=", key)
                stack.append(child)

    def test_single_legal_action_skips_search(self):
        # Seed 1 after 113 random decisions is a known forced move.
        s = _advance(1, 113)
        legal = s.legal_actions()
        self.assertEqual(len(legal), 1)
        agent = ISMCTSAgent(iterations=10)
        agent.search = agent._search_trees = lambda *_: self.fail("searched a forced move")
        self.assertEqual(agent.select_action(s, random.Random(0)), legal[0])

    def test_full_games_run(self):
        for i, spec in enumerate(["ismcts:iterations=20", "ismcts:iterations=20,rollout=trunc"]):
            row = play_game((spec, "random", 7, i, False))
            self.assertIn(row["result"], {"win", "loss", "draw"})

    def test_rule_agent_plays_full_games(self):
        for name in RULES:
            for i in range(2):
                row = play_game((f"rules:{name}", "greedy", 11, i, False))
                self.assertIn(row["result"], {"win", "loss", "draw"})
        row = play_game(("rules:take3@ismcts:iterations=30", "greedy", 11, 0, False))
        self.assertIn(row["result"], {"win", "loss", "draw"})

    def test_game_log_replays(self):
        row = play_game(("ismcts:iterations=30", "greedy", 3, 1, True))
        game = row["game"]
        self.assertTrue(game["decisions"])
        by_t = {d["t"]: d for d in game["decisions"]}
        s = KahunaGame().new_initial_state()
        for t, a in enumerate(game["actions"]):
            d = by_t.get(t)
            if d is not None:
                self.assertEqual(s.current_player(), d["p"])
                self.assertEqual(s.current_player(), game["a_seat"])
                visits = {act: v for act, v, _ in d["stats"]}
                self.assertEqual(visits[a], max(visits.values()))
            s = s.apply_action(a)
        self.assertTrue(s.is_terminal())
        self.assertEqual(list(s.scores), game["scores"])
        self.assertEqual(s.winner(), game["winner"])

    def test_tactics_report(self):
        report = Report()
        for i in range(2):
            report.add_game(play_game(("ismcts:iterations=30", "greedy", 5, i, True))["game"], 2)
        text = report.markdown(positions=3)
        self.assertIn("- Games: 2;", text)
        self.assertIn("## Turn shape by round", text)

    def test_llm_prompt(self):
        self.assertIn("## Terminal conditions & scoring", SYSTEM_PROMPT)
        self.assertNotIn("```mermaid", SYSTEM_PROMPT)
        s = _advance(3, 30)
        text = describe_position(s, s.current_player())
        self.assertIn("Bridge lines:", text)
        self.assertIn("Opponent's last turn:", text)

    def test_llm_move_parse(self):
        self.assertEqual(_parse_move("Take the bridge.\nMOVE: 2\n\n", 3), 2)
        self.assertIsNone(_parse_move("MOVE: 2 looks good, but wait.", 3))
        self.assertIsNone(_parse_move("Hmm.\nMOVE: 1.5", 3))
        self.assertIsNone(_parse_move("MOVE: 3", 3))
        self.assertIsNone(_parse_move(None, 3))

    def test_llm_call_dirs_are_removed(self):
        dirs = []

        def run(cmd, **kwargs):
            dirs.append(kwargs.get("cwd") or cmd[cmd.index("-C") + 1])
            if "env" in kwargs:
                dirs.append(kwargs["env"]["CODEX_HOME"])
            raise subprocess.TimeoutExpired(cmd, 0)

        with mock.patch("lab.llm.subprocess.run", run):
            for cli in ("claude", "codex"):
                self.assertIsNone(LLMAgent(cli=cli)._ask("hi")[0])
        self.assertEqual(len(dirs), 3)  # claude cwd; codex cwd and home
        self.assertFalse(any(os.path.exists(d) for d in dirs))


if __name__ == "__main__":
    unittest.main()
