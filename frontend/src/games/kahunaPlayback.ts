// Replays the opponent's moves one beat at a time. Polls and action
// responses can land several moves at once (a fast opponent's whole turn
// in one envelope) or a new move while an earlier one is still on screen,
// so the board renders from a held snapshot that advances beat by beat:
// each play's spent cards over the pre-play board, the board animating to
// the result, any face-down discards, the draw, then a pause on a scoring.
// Your own moves show at once; you made them.

import { useEffect, useLayoutEffect, useState } from 'react'
import { playSound } from '../sound'
import type { HistoryEntry } from '../types'
import type { KahunaObservation } from './kahunaTypes'

const REVEAL_MS = 3000 // a play's spent cards, over the pre-play board
const SETTLE_MS = 700 // the board animating to the play's result
const DISCARD_MS = 600 // a face-down hand-limit discard (heard, not seen)
const DRAW_MS = 1600 // the drawn card leaving the supply (the ghost's animation)
// A scoring, before your turn starts or the shell shows the verdict; the
// round's score overlay lasts as long.
export const SCORE_HOLD_MS = 4000

export type DrawCue = { kind: 'blind' } | { kind: 'faceup'; slot: number; card: string }

export type Cue =
  | { kind: 'play'; cards: string[] }
  | { kind: 'discard' }
  | { kind: 'draw'; draw: DrawCue }
  | null

export interface Beat {
  snap: KahunaObservation // what the board shows while the beat holds
  cue: Cue
  ms: number
  historyLen: number // how many log entries are shown while the beat holds
}

const isPlay = (h: HistoryEntry) => h.meta.kind === 'place' || h.meta.kind === 'remove'
const isDraw = (h: HistoryEntry) => h.meta.kind === 'draw_blind' || h.meta.kind === 'take_faceup'

/**
 * The beats that present `history.slice(from)`, which turned `before` into
 * `after`. `end` says whether these moves ended the game, and how.
 */
export function beatsFor(
  history: HistoryEntry[],
  from: number,
  seat: number,
  before: KahunaObservation,
  after: KahunaObservation,
  end: 'final' | 'premature' | null,
): Beat[] {
  // Your own moves show at once, and so do opponent moves that arrive with
  // one (a poll that overtook a slow action response): `before` predates
  // your move, so their moves didn't start from it. A turn runs plays, then
  // face-down discards, then the draw or skip, so a run splits into those
  // beats in that order.
  const added = history.slice(from)
  const run = added.some((h) => h.actor === seat) ? [] : added
  const spent = run.filter(isPlay).flatMap((h) => h.meta.spend as string[])
  const plays = run.filter(isPlay).length
  const discards = run.filter((h) => h.meta.kind === 'discard').length
  const draw = run.find(isDraw)

  // The envelope only carries `before` and `after`, so the states between
  // the beats are rebuilt from what each kind of move changes: plays change
  // the board and send their cards to the open discard pile; face-down
  // discards leave the hand; only the draw touches the supply or can
  // trigger a scoring.
  const played: KahunaObservation = {
    ...before,
    bridges: after.bridges,
    control: after.control,
    opponent_hand_count: before.opponent_hand_count - spent.length,
    discard: [...before.discard, ...spent].sort(),
  }
  const discarded: KahunaObservation = {
    ...played,
    opponent_hand_count: played.opponent_hand_count - discards,
    opponent_hidden_discard_count: played.opponent_hidden_discard_count + discards,
  }
  // An interim scoring reshuffles in the same action as the draw that
  // triggers it (always a take of the last face-up card): a new pile and
  // face-up row, an empty discard pile, no face-down discards. That lands
  // with the score, so the draw shows on the old supply.
  const scored = after.round_points.length > before.round_points.length
  const reshuffled = draw !== undefined && end !== 'final' && scored
  const drawn: KahunaObservation = reshuffled
    ? {
        ...discarded,
        opponent_hand_count: discarded.opponent_hand_count + 1,
        face_up: discarded.face_up.map((card, slot) => (slot === draw?.meta.slot ? null : card)),
      }
    : {
        ...after,
        scores: before.scores,
        scoring_count: before.scoring_count,
        round_points: before.round_points,
        final_turns_remaining: before.final_turns_remaining,
      }

  const beats: Beat[] = []
  if (plays > 0) {
    const historyLen = from + plays
    beats.push({ snap: before, cue: { kind: 'play', cards: spent }, ms: REVEAL_MS, historyLen })
    // A skip in the same update ends the turn, which can count down or end
    // the final turns; that shows once the turn is over.
    beats.push({ snap: played, cue: null, ms: SETTLE_MS, historyLen })
  }
  if (discards > 0) {
    const historyLen = from + plays + discards
    beats.push({ snap: discarded, cue: { kind: 'discard' }, ms: DISCARD_MS, historyLen })
  }
  if (draw) {
    const cue: DrawCue =
      draw.meta.kind === 'draw_blind'
        ? { kind: 'blind' }
        : { kind: 'faceup', slot: draw.meta.slot as number, card: draw.meta.card as string }
    const historyLen = from + plays + discards + 1
    beats.push({ snap: drawn, cue: { kind: 'draw', draw: cue }, ms: DRAW_MS, historyLen })
  }
  const hold = (ms: number) => beats.push({ snap: after, cue: null, ms, historyLen: history.length })
  // A scoring holds the board as long as its overlay shows, before your
  // turn or the verdict: the opponent's scoring draw, or any move that
  // scored and ended the game (the final scoring, or a knockout right after
  // a scoring).
  if (reshuffled || (end !== null && scored)) hold(SCORE_HOLD_MS)
  // Your own knockout move: let its board animation finish before the verdict.
  else if (end === 'premature' && beats.length === 0) hold(SETTLE_MS)
  return beats
}

interface Queued extends Beat {
  id: string
  startedAt: number // when the beat reached the head of the queue
}

/**
 * The observation to draw (held while beats play), the current beat's cue,
 * and whether a replay is running — during which input stays locked and the
 * shell's HUD (via `reportPresenting`) stays on the last settled turn.
 */
export function useKahunaPlayback({
  history,
  observation,
  seat,
  result,
  reportPresenting,
}: {
  history: HistoryEntry[]
  observation: KahunaObservation
  seat: number
  result: Record<string, unknown> | null
  reportPresenting?: (presenting: boolean) => void
}) {
  const [queue, setQueue] = useState<Queued[]>([])
  // Enqueued during render (the "adjust state when props change" pattern),
  // so no frame ever paints the new observation before its beats hold it.
  const [tracked, setTracked] = useState({ len: history.length, obs: observation, ended: result !== null })
  if (tracked.len !== history.length) {
    const end =
      !tracked.ended && result !== null && 'points' in result ? (result.premature ? 'premature' : 'final') : null
    const now = Date.now()
    const beats = beatsFor(history, tracked.len, seat, tracked.obs, observation, end).map((b, i) => ({
      ...b,
      id: `${history.length}.${i}`,
      startedAt: now,
    }))
    // Beats left over from before your own move would replay stale states.
    const ownMove = history.slice(tracked.len).some((h) => h.actor === seat)
    setQueue((q) => [...(ownMove ? [] : q), ...beats])
    setTracked({ len: history.length, obs: observation, ended: result !== null })
  }

  useEffect(() => {
    if (queue.length === 0) return
    const t = setTimeout(
      () =>
        setQueue((q) => {
          const rest = q.slice(1)
          // The next beat's clock starts only now that it's on screen.
          return rest.length ? [{ ...rest[0], startedAt: Date.now() }, ...rest.slice(1)] : rest
        }),
      Math.max(0, queue[0].startedAt + queue[0].ms - Date.now()),
    )
    return () => clearTimeout(t)
  }, [queue])

  const head = queue[0]
  const cueKind = head?.cue?.kind
  useEffect(() => {
    if (cueKind) playSound(cueKind)
  }, [head?.id, cueKind])

  const presenting = queue.length > 0
  // A layout effect, so the shell holds its HUD before the new envelope's
  // turn or verdict can paint.
  useLayoutEffect(() => {
    if (!presenting) return
    reportPresenting?.(true)
    return () => reportPresenting?.(false)
  }, [presenting, reportPresenting])

  return {
    // Your hand only changes on your own moves, which never wait. Your
    // face-down discards stay on the snapshot: a reshuffle clears them.
    shown: head ? { ...head.snap, hand: observation.hand } : observation,
    cue: head?.cue ?? null,
    cueId: head?.id ?? '',
    presenting,
    historyLen: head?.historyLen ?? history.length,
  }
}
