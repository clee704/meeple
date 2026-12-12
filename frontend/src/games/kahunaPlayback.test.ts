import { describe, expect, it } from 'vitest'
import type { HistoryEntry } from '../types'
import { beatsFor } from './kahunaPlayback'
import type { KahunaObservation } from './kahunaTypes'

const ME = 0
const OPP = 1

function observation(overrides: Partial<KahunaObservation> = {}): KahunaObservation {
  return {
    bridges: [null, null],
    control: { ALOA: null, BARI: null, COCO: null },
    hand: ['COCO'],
    opponent_hand_count: 3,
    face_up: ['ALOA', 'BARI', 'COCO'],
    pile_count: 10,
    discard: [],
    my_hidden_discards: [],
    opponent_hidden_discard_count: 0,
    scores: [0, 0],
    scoring_count: 0,
    round_points: [],
    final_turns_remaining: null,
    ...overrides,
  }
}

const place = (actor: number, card: string): HistoryEntry => ({
  actor,
  meta: { kind: 'place', bridge: 0, islands: ['ALOA', 'BARI'], spend: [card] },
})
const discard = (actor: number): HistoryEntry => ({ actor, meta: { kind: 'discard', island: null } })
const takeFaceup = (actor: number, slot: number, card: string): HistoryEntry => ({
  actor,
  meta: { kind: 'take_faceup', slot, card },
})
const drawBlind = (actor: number): HistoryEntry => ({ actor, meta: { kind: 'draw_blind' } })

describe('beatsFor', () => {
  it('replays an opponent turn in order, holding the board until each beat', () => {
    const before = observation()
    const after = observation({
      bridges: [OPP, null],
      control: { ALOA: OPP, BARI: null, COCO: null },
      opponent_hand_count: 3, // 3 - 1 played + 1 drawn
      face_up: ['ALOA', 'KAHU', 'COCO'],
      pile_count: 9,
      discard: ['ALOA'],
    })
    const history = [drawBlind(ME), place(OPP, 'ALOA'), takeFaceup(OPP, 1, 'BARI')]

    const beats = beatsFor(history, 1, ME, before, after, null)

    expect(beats.map((b) => b.cue?.kind ?? null)).toEqual(['play', null, 'draw'])
    const [play, settle, draw] = beats
    expect(play.cue).toEqual({ kind: 'play', cards: ['ALOA'] })
    expect(play.snap).toBe(before)
    // The bridge lands before the draw: the supply and the opponent's hand
    // still show the state between the play and the draw.
    expect(settle.snap).toMatchObject({
      bridges: [OPP, null],
      face_up: ['ALOA', 'BARI', 'COCO'],
      opponent_hand_count: 2,
      discard: ['ALOA'],
    })
    expect(draw.cue).toEqual({ kind: 'draw', draw: { kind: 'faceup', slot: 1, card: 'BARI' } })
    expect(draw.snap).toMatchObject({ face_up: ['ALOA', 'KAHU', 'COCO'], opponent_hand_count: 3 })
    // The log shows each move as its beat plays.
    expect(beats.map((b) => b.historyLen)).toEqual([2, 2, 3])
  })

  it('announces a scoring only after the discard and the draw that triggered it', () => {
    const before = observation({ opponent_hand_count: 5, pile_count: 1, discard: ['BARI'] })
    const after = observation({
      opponent_hand_count: 4, // 5 - 2 discarded + 1 drawn
      pile_count: 20, // the discards reshuffled into a new pile
      scores: [1, 0],
      scoring_count: 1,
      round_points: [[1, 0]],
    })

    const beats = beatsFor([discard(OPP), discard(OPP), drawBlind(OPP)], 0, ME, before, after, null)

    expect(beats.map((b) => b.cue?.kind ?? null)).toEqual(['discard', 'draw', null])
    expect(beats[0].snap).toMatchObject({ opponent_hand_count: 3, opponent_hidden_discard_count: 2 })
    expect(beats[1].snap).toMatchObject({ pile_count: 20, scores: [0, 0], round_points: [] })
    expect(beats[2].snap).toBe(after)
  })

  it('holds on the final scoring after your own last move, without replaying it', () => {
    const after = observation({ scores: [3, 1], round_points: [[1, 0], [2, 0], [0, 1]] })

    const beats = beatsFor([drawBlind(ME)], 0, ME, observation(), after, 'final')

    expect(beats).toHaveLength(1)
    expect(beats[0]).toMatchObject({ cue: null, snap: after, historyLen: 1 })
  })

  it('shows opponent moves at once when they arrive with your own', () => {
    // A poll overtook your action's response, so the board before the
    // update lacks your move and their moves can't replay from it.
    const history = [drawBlind(ME), place(OPP, 'ALOA'), drawBlind(OPP)]

    expect(beatsFor(history, 0, ME, observation(), observation(), null)).toEqual([])
  })
})
