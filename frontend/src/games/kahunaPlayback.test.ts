import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { HistoryEntry } from '../types'
import { beatsFor, SCORE_HOLD_MS, useKahunaPlayback } from './kahunaPlayback'
import type { KahunaObservation } from './kahunaTypes'

vi.mock('../sound', () => ({ playSound: vi.fn() }))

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
    // You hold ALOA. The opponent, at the hand limit, discards two cards
    // face down and takes the last face-up card from an empty pile.
    const board = { bridges: [ME, OPP], control: { ALOA: ME, BARI: null, COCO: null } }
    const before = observation({
      ...board,
      opponent_hand_count: 5,
      face_up: [null, 'BARI', null],
      pile_count: 0,
      discard: ['ALOA'],
      my_hidden_discards: ['COCO'],
    })
    // You win the round, and the reshuffle deals ALOA, COCO and the
    // opponent's two discards: three face up, one into the pile.
    const after = observation({
      ...board,
      opponent_hand_count: 4, // 5 - 2 discarded + 1 drawn
      face_up: ['ALOA', 'COCO', 'KAHU'],
      pile_count: 1,
      scores: [1, 0],
      scoring_count: 1,
      round_points: [[1, 0]],
    })
    const history = [discard(OPP), discard(OPP), takeFaceup(OPP, 1, 'BARI')]

    const beats = beatsFor(history, 0, ME, before, after, null)

    expect(beats.map((b) => b.cue?.kind ?? null)).toEqual(['discard', 'draw', null])
    expect(beats[0].snap).toMatchObject({ opponent_hand_count: 3, opponent_hidden_discard_count: 2 })
    // The card leaves the old supply; the new one only comes with the score.
    expect(beats[1].snap).toMatchObject({
      opponent_hand_count: 4,
      face_up: [null, null, null],
      pile_count: 0,
      discard: ['ALOA'],
      my_hidden_discards: ['COCO'],
      opponent_hidden_discard_count: 2,
      scores: [0, 0],
      round_points: [],
    })
    expect(beats[2].snap).toBe(after)
  })

  it("shows a skip's final scoring only after the play before it has settled", () => {
    // The opponent's last final turn: the supply ran out at the third
    // scoring, so their bridge and a skip end the game.
    const before = observation({
      bridges: [null, OPP, ME],
      face_up: [null, null, null],
      pile_count: 0,
      scoring_count: 3,
      round_points: [[0, 0], [0, 0]],
      final_turns_remaining: 1,
    })
    const after = observation({
      ...before,
      bridges: [OPP, OPP, ME],
      control: { ALOA: OPP, BARI: null, COCO: null },
      opponent_hand_count: 2,
      discard: ['ALOA'],
      scores: [0, 1],
      round_points: [[0, 0], [0, 0], [0, 1]],
      final_turns_remaining: 0,
    })
    const history = [place(OPP, 'ALOA'), { actor: OPP, meta: { kind: 'skip' } }]

    const beats = beatsFor(history, 0, ME, before, after, 'final')

    expect(beats.map((b) => b.cue?.kind ?? null)).toEqual(['play', null, null])
    expect(beats[1].snap).toMatchObject({
      bridges: [OPP, OPP, ME],
      scores: [0, 0],
      round_points: [[0, 0], [0, 0]],
      final_turns_remaining: 1,
    })
    expect(beats[2]).toMatchObject({ snap: after, historyLen: 2 })
  })

  it.each([
    {
      // The supply ran out at the third scoring, so your last final turn
      // ends with a skip, and the final scoring ends the game.
      ending: 'the final scoring',
      end: 'final' as const,
      move: { actor: ME, meta: { kind: 'skip' } },
      before: observation({
        face_up: [null, null, null],
        pile_count: 0,
        scores: [3, 0],
        scoring_count: 3,
        round_points: [[1, 0], [2, 0]],
        final_turns_remaining: 1,
      }),
      after: observation({
        face_up: [null, null, null],
        pile_count: 0,
        scores: [3, 1],
        scoring_count: 3,
        round_points: [[1, 0], [2, 0], [0, 1]],
        final_turns_remaining: 0,
      }),
    },
    {
      // Your take of the last face-up card scores the first round, and the
      // opponent has no bridge left. The game ends before the reshuffled
      // pile is dealt.
      ending: 'a knockout right after a scoring',
      end: 'premature' as const,
      move: takeFaceup(ME, 1, 'BARI'),
      before: observation({
        bridges: [ME, null],
        control: { ALOA: ME, BARI: null, COCO: null },
        face_up: [null, 'BARI', null],
        pile_count: 0,
        discard: ['ALOA'],
      }),
      after: observation({
        bridges: [ME, null],
        control: { ALOA: ME, BARI: null, COCO: null },
        hand: ['BARI', 'COCO'],
        face_up: [null, null, null],
        pile_count: 1,
        scores: [1, 0],
        scoring_count: 1,
        round_points: [[1, 0]],
      }),
    },
  ])('holds on $ending after your own move for as long as the score shows', ({ end, move, before, after }) => {
    const beats = beatsFor([move], 0, ME, before, after, end)

    expect(beats).toEqual([{ snap: after, cue: null, ms: SCORE_HOLD_MS, historyLen: 1 }])
  })

  it('shows opponent moves at once when they arrive with your own', () => {
    // A poll overtook your action's response, so the board before the
    // update lacks your move and their moves can't replay from it.
    const history = [drawBlind(ME), place(OPP, 'ALOA'), drawBlind(OPP)]

    expect(beatsFor(history, 0, ME, observation(), observation(), null)).toEqual([])
  })
})

describe('useKahunaPlayback', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  const props = (history: HistoryEntry[], obs: KahunaObservation, result: Record<string, unknown> | null = null) => ({
    history,
    observation: obs,
    seat: ME,
    result,
  })

  it('holds the end of the game on the board before the verdict', () => {
    // The opponent's last final turn, long after the supply ran out.
    const lastTurn = observation({
      bridges: [OPP, ME],
      control: { ALOA: OPP, BARI: null, COCO: null },
      face_up: [null, null, null],
      pile_count: 0,
      scores: [0, 1],
      scoring_count: 3,
      round_points: [[0, 1], [0, 0]],
      final_turns_remaining: 1,
    })
    const { result, rerender } = renderHook((p) => useKahunaPlayback(p), { initialProps: props([], lastTurn) })
    // They skip, and the final scoring gives them a point for the island they hold.
    const ended = observation({
      ...lastTurn,
      scores: [0, 2],
      round_points: [[0, 1], [0, 0], [0, 1]],
      final_turns_remaining: 0,
    })
    const end = { winner: OPP, points: [0, 2], premature: false }
    rerender(props([{ actor: OPP, meta: { kind: 'skip' } }], ended, end))

    expect(result.current.presenting).toBe(true)
    act(() => vi.advanceTimersByTime(3900))
    expect(result.current.presenting).toBe(true)
    act(() => vi.advanceTimersByTime(100))
    expect(result.current.presenting).toBe(false)
  })

  it('plays a move that arrives mid-replay only after the beats before it', () => {
    const { result, rerender } = renderHook((p) => useKahunaPlayback(p), {
      initialProps: props([], observation()),
    })
    const played = observation({ bridges: [OPP, null], opponent_hand_count: 2, discard: ['ALOA'] })
    rerender(props([place(OPP, 'ALOA')], played))
    act(() => vi.advanceTimersByTime(1000))

    // The opponent's draw lands while their play is still on screen.
    const drawn = observation({ ...played, opponent_hand_count: 3, pile_count: 9 })
    rerender(props([place(OPP, 'ALOA'), drawBlind(OPP)], drawn))
    expect(result.current.cue?.kind).toBe('play')

    act(() => vi.advanceTimersByTime(2000))
    expect(result.current.cue).toBeNull() // the board settling
    act(() => vi.advanceTimersByTime(700))
    expect(result.current.cue?.kind).toBe('draw')
    // The draw's beat runs in full from when it reached the screen.
    act(() => vi.advanceTimersByTime(1500))
    expect(result.current.cue?.kind).toBe('draw')
    act(() => vi.advanceTimersByTime(100))
    expect(result.current.presenting).toBe(false)
  })

  it('keeps your face-down discards on the held board until the reshuffle shows', () => {
    // The opponent builds and takes the last face-up card, which scores a
    // tied round; the reshuffle deals the spent ALOA, your COCO and their
    // two face-down discards.
    const before = observation({
      bridges: [null, ME],
      face_up: [null, 'BARI', null],
      pile_count: 0,
      my_hidden_discards: ['COCO'],
      opponent_hidden_discard_count: 2,
    })
    const after = observation({
      bridges: [OPP, ME],
      face_up: ['ALOA', 'COCO', 'KAHU'],
      pile_count: 1,
      scoring_count: 1,
      round_points: [[0, 0]],
    })
    const { result, rerender } = renderHook((p) => useKahunaPlayback(p), { initialProps: props([], before) })

    rerender(props([place(OPP, 'ALOA'), takeFaceup(OPP, 1, 'BARI')], after))

    expect(result.current.cue?.kind).toBe('play')
    expect(result.current.shown.my_hidden_discards).toEqual(['COCO'])
  })
})
