"""Kahuna adaptation of the Ataraxos Stratego move network (supplement S2.2, S3.6).

Model each action as a directed pair. The second island bank distinguishes
two-card payments. Extra locations represent the row, deck, hand, discard
and turn. These conventions have no counterpart in Stratego.
"""

import math

import kahuna_rs
import torch
from torch import nn
from torch.nn.functional import pad

from meeple.games.kahuna.engine import (
    DISCARD_BASE,
    FACEUP_BASE,
    NUM_ACTIONS,
    NUM_FACEUP_SLOTS,
    NUM_ISLANDS,
)
from meeple.games.kahuna.graph import BRIDGES, ISLANDS

WIDTH = 384
LAYERS = 8
HEADS = 8
WINDOW = 32
SLOTS = NUM_ISLANDS * 2
DECK = SLOTS + NUM_FACEUP_SLOTS
HAND, DISCARD, TURN = DECK + 1, DECK + 2, DECK + 3
CELLS = TURN + 1
TOKENS, FEATURES, _ = kahuna_rs.EXPANDED_MOVE_SHAPE
END = 1 + NUM_ACTIONS + TOKENS * FEATURES
PER_SEAT = NUM_ACTIONS + NUM_FACEUP_SLOTS * NUM_ISLANDS
FIRST_CHANCE = 1 + 2 * PER_SEAT


def action_pairs():
    """One distinct source and destination pair per engine action, in ID order."""
    edges = [(ISLANDS.index(a), ISLANDS.index(b)) for a, b in BRIDGES]
    return (
        edges
        + [(b, a) for a, b in edges]
        + [(a + NUM_ISLANDS, b) for a, b in edges]
        + [(b + NUM_ISLANDS, a) for a, b in edges]
        + [(a + NUM_ISLANDS, b + NUM_ISLANDS) for a, b in edges]
        + [(DECK, HAND)]
        + [(SLOTS + i, HAND) for i in range(NUM_FACEUP_SLOTS)]
        + [(HAND, TURN)]
        + [(i, DISCARD) for i in range(NUM_ISLANDS)]
    )


def event_planes(pairs):
    """Encode the action itself. Chance outcomes appear only in the current position."""
    planes = torch.zeros(kahuna_rs.HISTORY_VOCAB, CELLS)
    for code in range(1, FIRST_CHANCE):
        opponent, action = divmod(code - 1, PER_SEAT)
        if action >= NUM_ACTIONS:
            slot = (action - NUM_ACTIONS) // NUM_ISLANDS
            action = FACEUP_BASE + slot
        src, dst = pairs[action]
        if opponent and action >= DISCARD_BASE:
            src = HAND
        planes[code, src] = -1
        planes[code, dst] = 1
    return planes


class SpatialMoveNet(nn.Module):
    """Use exactly the same parameters with and without the history channels."""

    def __init__(self, history=True):
        super().__init__()
        self.use_moves = history
        pairs = action_pairs()
        source, target = torch.tensor(pairs).T
        self.register_buffer("source", source, persistent=False)
        self.register_buffer("target", target, persistent=False)
        self.register_buffer("events", event_planes(pairs), persistent=False)
        self.position = nn.Parameter(torch.empty(CELLS + 1, WIDTH))
        nn.init.trunc_normal_(self.position, std=0.1)
        self.project = nn.Linear(FEATURES + WINDOW, WIDTH)
        self.encoder = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    WIDTH, HEADS, 4 * WIDTH, dropout=0, batch_first=True, norm_first=True
                )
                for _ in range(LAYERS)
            )
        )
        # Match the fan-in and bias initialization of three independent linear maps.
        for block in self.encoder:
            nn.init.kaiming_uniform_(block.self_attn.in_proj_weight, a=math.sqrt(5))
            bound = 1 / math.sqrt(WIDTH)
            nn.init.uniform_(block.self_attn.in_proj_bias, -bound, bound)
            nn.init.uniform_(block.self_attn.out_proj.bias, -bound, bound)
        self.norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, 3)

    def history_planes(self, ids):
        """Return [batch, cell, age] with the latest action at index 31."""
        result = self.events.new_zeros((len(ids), WINDOW, CELLS))
        if not self.use_moves:
            return result.transpose(1, 2)
        # Rust emits up to 32 actions newest first, interleaved with chance events.
        actions = ((ids > 0) & (ids < FIRST_CHANCE)).long()
        age = (actions.cumsum(1) - actions).clamp(max=WINDOW - 1)
        index = (WINDOW - 1 - age).unsqueeze(-1).expand(-1, -1, CELLS)
        result.scatter_add_(1, index, self.events[ids])
        return result.transpose(1, 2)

    def log_magnet(self, legal):
        """Choose a legal source uniformly, then one legal destination uniformly."""
        source = self.source.expand(len(legal), -1)
        counts = torch.zeros(len(legal), CELLS, device=legal.device)
        counts.scatter_add_(1, source, legal.float())
        groups = (counts > 0).sum(1, keepdim=True)
        mass = groups * counts.gather(1, source)
        return -mass.masked_fill(~legal, 1).log()

    def forward(self, rows):
        legal = rows[:, 1 : NUM_ACTIONS + 1].bool()
        board = rows[:, NUM_ACTIONS + 1 : END].reshape(-1, TOKENS, FEATURES)
        islands = board[:, 1:]
        slots = pad(islands[:, :, 26:29].transpose(1, 2), (0, FEATURES - NUM_ISLANDS))
        cells = torch.cat(
            (islands, islands, slots, board.new_zeros(len(board), 3, FEATURES), board[:, :1]), 1
        )
        moves = self.history_planes(rows[:, END:].long())
        x = self.project(torch.cat((cells, moves), dim=2))
        x = self.norm(self.encoder(pad(x, (0, 0, 1, 0)) + self.position))
        value = self.value(x[:, 0]).float()
        q, k = self.query(x[:, 1:]), self.key(x[:, 1:])
        pairs = (q @ k.transpose(1, 2)) / math.sqrt(WIDTH)
        logits = pairs[:, self.source, self.target].float()
        return logits.masked_fill(~legal, -1e9).log_softmax(-1), value
