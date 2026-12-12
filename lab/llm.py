"""A Kahuna agent that asks an LLM (through the `claude` or `codex` CLI) for each move.

Tournament spec: `llm[:model=sonnet,cli=claude,effort=E,log=PATH]`. Each
non-forced decision is one `claude -p` call with no tools and no settings, or
with `cli=codex` one `codex exec` call (see `_codex_home`). The system prompt
is the rule sections of meeple/games/kahuna/RULES.md, and the message
describes the position from the player's own view, the opponent's last turn,
and the numbered legal actions. The reply must end with `MOVE: <number>`. An
unparseable or illegal reply is retried once; after that the greedy agent
moves, and the fallback is counted in the log. With `log`, every decision
(prompt, reply, chosen action, cost) is appended to PATH as one JSON line.
Codex runs on the user's subscription and reports no cost.
"""

import json
import os
import re
import subprocess
import tempfile
import time

from lab import _env  # noqa: F401
from meeple.ai.base import Agent
from meeple.ai.heuristic import HeuristicAgent
from meeple.framework.game import CHANCE
from meeple.games.kahuna.engine import KahunaGame
from meeple.games.kahuna.graph import BRIDGES, ISLANDS, MAJORITY
from meeple.games.kahuna.heuristic import evaluate
from meeple.games.kahuna.view import KahunaView

RULES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "meeple",
    "games",
    "kahuna",
    "RULES.md",
)
RULE_SECTIONS = (
    "Components & players",
    "Setup",
    "Turn structure",
    "State transitions & special mechanics (the core of the game)",
    "Terminal conditions & scoring",
    "Worked example",
)
INSTRUCTIONS = """You are playing the board game Kahuna against a computer opponent.
Each message shows the current position from your side and numbers your
legal actions. One turn can take several actions (play cards, then draw or
skip), and you will get one message per action. Think as long as you need,
then end your reply with a final line of the form `MOVE: <number>`.
In the worked example's bridge positions, ignore the numbers; this
interface names bridges by their two islands."""


def _rules_text() -> str:
    """The rule sections a player needs, without engine-only material."""
    with open(RULES_PATH) as f:
        text = f.read()
    sections = re.split(r"^## ", text, flags=re.MULTILINE)
    kept = []
    for section in sections:
        title = section.split("\n", 1)[0].strip()
        if title in RULE_SECTIONS:
            body = re.sub(r"```mermaid.*?```\n", "", section, flags=re.DOTALL)
            body = re.sub(r"^!\[.*\]\(.*\)\n", "", body, flags=re.MULTILINE)
            kept.append("## " + body.strip())
    return "\n\n".join(kept)


SYSTEM_PROMPT = INSTRUCTIONS + "\n\n# Rules\n\n" + _rules_text()
_VIEW = KahunaView()
_ACTION_NAMES = KahunaGame().spec().action_names


def _who(owner, me) -> str:
    if owner is None:
        return "free"
    return "you" if owner == me else "opponent"


def _describe(action: int, actor: int, me: int) -> str:
    meta = _VIEW.action_metadata(action)
    kind = meta["kind"]
    if kind == "place":
        return f"placed a bridge on {'-'.join(meta['islands'])} using {meta['spend'][0]}"
    if kind == "remove":
        whose = "your" if actor != me else "the opponent's"
        return (
            f"removed {whose} bridge {'-'.join(meta['islands'])} using {', '.join(meta['spend'])}"
        )
    if kind == "draw_blind":
        return "drew blind from the pile"
    if kind == "take_faceup":
        return f"took the face-up card in slot {meta['slot']}"
    if kind == "skip":
        return "skipped"
    if actor == me:
        return f"discarded {meta['island']} face-down"
    return "discarded a card face-down"


def _recent_turns(state, me: int) -> tuple[list[str], list[str]]:
    """The opponent's last turn and this turn so far, oldest action first."""
    mine, theirs = [], []
    node = state.log
    while node is not None and node.actor in (me, CHANCE):
        if node.actor == me:
            mine.append(_describe(node.action, me, me))
        node = node.parent
    while node is not None and node.actor in (1 - me, CHANCE):
        if node.actor != CHANCE:
            theirs.append(_describe(node.action, 1 - me, me))
        node = node.parent
    return theirs[::-1], mine[::-1]


def describe_position(state, me: int) -> str:
    obs = _VIEW.observation(state, me)
    opp = 1 - me
    color = ("Black", "White")[me]
    lines = [
        f"You are {color} (Black moves first).",
        f"Scorings done: {obs['scoring_count']} of 3. "
        f"Points: you {obs['scores'][me]:g}, opponent {obs['scores'][opp]:g}.",
    ]
    if obs["final_turns_remaining"] is not None:
        lines.append(f"Final scoring pending: turns left before it {obs['final_turns_remaining']}.")
    lines += ["", "Islands (lines, majority needed, your bridges, opponent bridges, controller):"]
    for island in ISLANDS:
        lines_here = [i for i, pair in enumerate(BRIDGES) if island in pair]
        mine = sum(obs["bridges"][i] == me for i in lines_here)
        theirs = sum(obs["bridges"][i] == opp for i in lines_here)
        ctrl = obs["control"][island]
        ctrl_name = "nobody" if ctrl is None else ("you" if ctrl == me else "opponent")
        lines.append(
            f"  {island}: {len(lines_here)} lines, majority {MAJORITY[island]}, "
            f"you {mine}, opponent {theirs}, controlled by {ctrl_name}"
        )
    lines += ["", "Bridge lines:"]
    for i, (a, b) in enumerate(BRIDGES):
        lines.append(f"  {a}-{b}: {_who(obs['bridges'][i], me)}")
    takes = state.faceup_takes[opp]
    taken = [f"{ISLANDS[i]} x{n}" for i, n in enumerate(takes) if n]
    face_up = ", ".join(f"slot {i}: {c or 'empty'}" for i, c in enumerate(obs["face_up"]))
    lines += [
        "",
        f"Your hand ({len(obs['hand'])} of 5): {', '.join(obs['hand']) or 'empty'}",
        f"Opponent's hand: {obs['opponent_hand_count']} cards"
        + (
            f"; face-up cards they took since the last reshuffle: {', '.join(taken)}"
            if taken
            else ""
        ),
        f"Face-up row: {face_up}",
        f"Draw pile: {obs['pile_count']} cards",
        f"Discard pile (face-up): {', '.join(obs['discard']) or 'empty'}",
        f"Your face-down discards: {', '.join(obs['my_hidden_discards']) or 'none'}; "
        f"opponent's: {obs['opponent_hidden_discard_count']}",
    ]
    if obs["previous_turn_was_skip"]:
        lines.append(
            "The opponent skipped last turn, so you may not skip unless nothing is left to draw."
        )
    theirs, mine = _recent_turns(state, me)
    if theirs:
        lines.append("Opponent's last turn: " + "; ".join(theirs) + ".")
    if mine:
        lines.append("Your actions so far this turn: " + "; ".join(mine) + ".")
    return "\n".join(lines)


_CODEX_FEATURES_OFF = (
    "shell_tool", "apps", "browser_use", "browser_use_external", "computer_use",
    "in_app_browser", "image_generation", "view_image", "plugins", "goals", "hooks",
    "skill_search",
)  # fmt: skip


def _codex_home(home: str) -> None:
    """Fill `home` as a CODEX_HOME holding only a link to the user's login and a game config.

    The user's own CODEX_HOME carries a global AGENTS.md (personal context) that
    must not reach the game prompts; `--ignore-user-config` does not skip it.
    """
    os.symlink(os.path.expanduser("~/.codex/auth.json"), os.path.join(home, "auth.json"))
    features = "\n".join(f"{name} = false" for name in _CODEX_FEATURES_OFF)
    with open(os.path.join(home, "config.toml"), "w") as f:
        f.write(
            'web_search = "disabled"\n'
            f"developer_instructions = {json.dumps(SYSTEM_PROMPT, ensure_ascii=False)}\n"
            f"\n[features]\n{features}\n"
        )


def _parse_move(reply: str | None, count: int) -> int | None:
    """The index on the reply's final nonempty line if it is exactly
    `MOVE: <int>` below `count`; a move mentioned earlier is not a choice."""
    lines = (reply or "").strip().splitlines()
    match = re.fullmatch(r"MOVE:\s*(\d+)", lines[-1].strip()) if lines else None
    if match and int(match[1]) < count:
        return int(match[1])
    return None


class LLMAgent(Agent):
    def __init__(
        self,
        model: str = "sonnet",
        log: str | None = None,
        timeout: float = 600,
        cli: str = "claude",
        effort: str | None = None,
    ):
        self.model = model
        self.log = log
        self.timeout = float(timeout)
        self.cli = cli
        self.effort = effort
        self._fallback = HeuristicAgent(evaluate)

    def select_action(self, state, rng):
        legal = list(state.legal_actions())
        if len(legal) == 1:
            return legal[0]
        me = state.current_player()
        prompt = (
            describe_position(state, me)
            + "\n\nLegal actions:\n"
            + "\n".join(f"  {i}: {_ACTION_NAMES[a]}" for i, a in enumerate(legal))
        )
        record = {"prompt": prompt, "replies": [], "cost": 0.0, "seconds": 0.0}
        action = None
        message = prompt
        for _ in range(2):
            reply, cost, seconds = self._ask(message)
            record["replies"].append(reply)
            record["cost"] += cost
            record["seconds"] += seconds
            index = _parse_move(reply, len(legal))
            if index is not None:
                action = legal[index]
                break
            message = prompt + "\n\nYour previous reply had no valid final `MOVE: <number>` line."
        record["fallback"] = action is None
        if action is None:
            action = self._fallback.select_action(state, rng)
        record["action"] = _ACTION_NAMES[action]
        if self.log:
            with open(self.log, "a") as f:
                f.write(json.dumps(record) + "\n")
        return action

    def _ask(self, message: str) -> tuple[str | None, float, float]:
        # A fresh empty working directory per call, removed even on errors,
        # so the CLI reads no project files and nothing outlives the call.
        with tempfile.TemporaryDirectory(prefix="kahuna-llm-") as cwd:
            if self.cli == "codex":
                return self._ask_codex(message, cwd)
            return self._ask_claude(message, cwd)

    def _ask_claude(self, message: str, cwd: str) -> tuple[str | None, float, float]:
        cmd = [
            "claude", "-p", "--model", self.model,
            "--system-prompt", SYSTEM_PROMPT,
            "--tools", "", "--setting-sources", "", "--strict-mcp-config",
            "--no-session-persistence", "--output-format", "json",
            message,
        ]  # fmt: skip
        t = time.perf_counter()
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=self.timeout)
            data = json.loads(out.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            return None, 0.0, time.perf_counter() - t
        return data.get("result"), data.get("total_cost_usd") or 0.0, time.perf_counter() - t

    def _ask_codex(self, message: str, cwd: str) -> tuple[str | None, float, float]:
        cmd = [
            "codex", "exec", "--strict-config", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "-C", cwd, "--json", "-m", self.model,
        ]  # fmt: skip
        if self.effort:
            cmd += ["-c", f'model_reasoning_effort="{self.effort}"']
        t = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="kahuna-codex-home-") as home:
            _codex_home(home)
            try:
                out = subprocess.run(
                    [*cmd, "-"],
                    input=message,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "CODEX_HOME": home},
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired:
                return None, 0.0, time.perf_counter() - t
        texts = []
        for line in out.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                texts.append(item.get("text", ""))
        return "\n".join(texts) or None, 0.0, time.perf_counter() - t
