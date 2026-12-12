# Kahuna tactics from ISMCTS self-play

Rules of thumb read off the AI's own games. Each comes with the statistic it
rests on. Rules 3, 7, 8 and 9 were also added to the one-move greedy agent,
and rule 10 to the search, and measured; none made its agent stronger (see
"Rule checks").

## Sources

| Set | Games | Agents | Log |
|---|---|---|---|
| A | 200 | ISMCTS 1,000 iterations/move vs itself (current defaults: MAST 0.5, 10-ply rollouts, c=0.4) | `lab/selfplay/p2-1k-selfplay.jsonl` (seed 20) |
| B | 200 | ISMCTS 2,000 iterations/move, MAST 0.5, 20-ply rollouts, c=0.25 vs c=0.4 (c=0.4 won 135-64-1) | `lab/selfplay/p2-2k-mast-c025-vs-c04.jsonl` (seed 2) |
| C | 200 | ISMCTS 2,000 iterations/move, current defaults, c=0.7 vs c=0.4 (c=0.7 won 119-80-1) | `lab/selfplay/p2-2k-c07-vs-c04.jsonl` (seed 3) |

Both agents in A have equal strength, so A gives the win-rate figures. The
agents in B and C differ in strength, which inflates "leading wins" figures;
B and C are used to confirm play patterns. Reports:
`python3 -m lab.tactics LOG --out REPORT.md` (logs and reports are
gitignored and regenerate from the seeds).

## Scoring reminder

A scoring fires at the end of the turn whose draw takes the last card from
the pile and the face-up row. Scorings 1 and 2 give 1 and 2 points to the
player with more islands; scoring 3 starts one more turn each, then the
player with more islands scores the difference.

## Rules of thumb

1. **The first player has an edge.** Seat 0 won 59% of A (118/200) and 58%
   of 1,000 equal-time games at 0.25 s/move (57% of C).
2. **Win the first scoring.** The player leading in islands at scoring 1 won
   65% of A's 133 games that had a leader.
3. **Take the small islands first.** ALOA and LALE (3 lines, 2 bridges
   control them) are held at scoring 1 in 89% and 82% of A (76% and 80% in B,
   86% and 77% in C).
   The 5-line islands follow (59-79%).
4. **Leave ELAI for later.** ELAI (6 lines, needs 4 bridges) is held at
   scoring 1 in only 12% of A (10% in B, 12% in C), but in 74% by the final
   scoring.
5. **The 4-line islands stay contested.** COCO, DUDA and GOLA have a
   controller at the final scoring in only 63-71% of A (60-68% in B); every
   other island has one in 74-94%. Control needs 3 of the 4 lines, so a 2-2
   split leaves the island with no controller.
6. **Round 1: spend fast, take face-up cards.** In round 1 the AI spends 1.17
   cards per turn, keeps about 1.7 cards after drawing, and ends 78% of turns
   by taking a face-up card (21% blind draws).
7. **Later rounds: hold a hand.** In rounds 2 and 3 the AI spends about 0.8
   cards per turn and its hand grows to 2.6 and then 3.5 cards. In 23% of all
   searched decisions the search ends its turn (draw, take or skip) where a
   one-move greedy evaluator would place a bridge.
8. **Remove bridges in rounds 2 and 3, sparingly.** Almost all removals
   happen after scoring 1 (67 in round 1 vs 528 and 731 in rounds 2 and 3 of
   A). Where the greedy evaluator would remove a bridge, the search did
   something else at least 1,800 times; it made about 1,400 removals in all.
9. **Close the round when ahead; stall when behind before the end.** With one
   card left, a mover ahead in islands takes it (firing the scoring) 86% of
   the time before scoring 1 and 88% before scoring 3. A mover behind before
   scoring 3 takes it only 39% of the time (47% in B, 42% in C) and skips
   instead.
   Overall, skips rise from 2% of turn ends in round 1 to 10% in round 3.
10. **The last card before scoring 3 buys the last turn.** Taking it triggers
    scoring 3; the opponent then plays one more turn, and the taker plays
    the game's last turn, which the opponent cannot answer. Takers save cards
    for it: in A-C they played about 0.5 cards in the taking turn while
    holding about 3.4, entered the final turns with 3.4-3.7 cards to the
    opponent's 2.2-2.3, and played about 1 card in the last turn to the
    opponent's 0.5. Takers won 99% of games when ahead in islands at that
    moment (336 of 341), 88% when tied (63 of 72) and 19% when behind (36 of
    187).

## Rule checks

Each version below was added to the one-move greedy agent and played
against plain greedy for 2,000 games, except where the row says otherwise
(`rules:NAME[@BASE]` in `lab.tournament`; code in `lab/rules.py`). A score
above 0.5 means the rule helps.

| Rule | Version tested | Score (95% CI) | What happened |
|---|---|---|---|
| 3 | Before scoring 1, when placing, place a bridge touching ALOA or LALE if one is legal | 0.494 (0.472-0.516) | Changed 129 moves in 200 games |
| 7 | After scoring 1, place a bridge only when it changes an island's control | 0.261 (0.242-0.281) | Blocked about 19 greedy placements per game |
| 7 | The same, applied only when placing would leave fewer than 2 cards | 0.496 (0.475-0.518) | No measurable effect |
| 8 | No removals before scoring 1 | 0.517 (0.496-0.539) | Greedy removed before scoring 1 only 15 times in 200 games |
| 9 | With one card left, take it when ahead; skip when behind before scoring 3 | 0.512 (0.490-0.534) | Greedy already takes when ahead and skips when behind before scorings 1 and 2; the rule changed a move 77 times in 400 games, all behind before scoring 3 |
| 10 | On top of ISMCTS at 0.25 s (200 games against plain ISMCTS): never skip with one card left before scoring 3 | 0.505 (0.436-0.574) | In A-C the search skipped in 360 of 564 such decisions, and none of its skips won when tied or behind (0 of 302); forbidding the skip changed nothing measurable, so those losses came with the positions |

Rules 3 and 7-9 describe the search's play, but none of them alone makes a
one-move player stronger, and the blunt version of rule 7 makes it much
weaker. Forbidding the skip in rule 10's position did not make the search
stronger either.

## What the rules do not cover

- The search's most confident departures from the greedy evaluator (22 of
  25 in A's report) come after the pile is empty: which face-up card to take
  and whether to skip decide the race to the final scoring. Rule 10 covers
  why the last card matters; which face-up card to take still looks like
  exact calculation.
- All statistics come from AI-vs-AI play at 1,000-2,000 iterations per move.
  The AI won 40 of 40 games against the greedy evaluator at 0.25 s per move,
  but its strength against people is unmeasured.

## Next

- Classify which face-up card the search takes once the pile is empty (a
  card the opponent needs, or one for its own island).
