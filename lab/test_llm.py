"""Checks of the LLM agent in `lab/llm.py`.

python3 -m unittest lab.test_llm
"""

import os
import random
import subprocess
import unittest
from unittest import mock

from lab import _env  # noqa: F401
from lab.llm import SYSTEM_PROMPT, LLMAgent, _parse_move, describe_position
from meeple.games.kahuna.engine import KahunaGame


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


class LLMTest(unittest.TestCase):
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
