import { act, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import type { HistoryEntry } from '../types'

const sound = vi.hoisted(() => ({ playSound: vi.fn() }))
vi.mock('../sound', () => sound)

import { KahunaBoard } from './KahunaBoard'

const META = { islands: ['ALOA', 'BARI', 'COCO'], bridges: [['ALOA', 'BARI'], ['BARI', 'COCO']] }
const ME = 0
const OPP = 1

function observation(over: Record<string, unknown> = {}) {
  return {
    bridges: [null, null],
    control: { ALOA: null, BARI: null, COCO: null },
    hand: ['ALOA', 'COCO'],
    opponent_hand_count: 3,
    face_up: ['BARI', 'COCO', 'ALOA'],
    pile_count: 1,
    discard: [],
    my_hidden_discards: [],
    opponent_hidden_discard_count: 0,
    scores: [0, 0],
    scoring_count: 0,
    round_points: [],
    final_turns_remaining: null,
    ...over,
  }
}

const place = (actor: number, spend: string[]): HistoryEntry => ({
  actor,
  meta: { kind: 'place', spend, islands: ['ALOA', 'BARI'] },
})
const drawBlind = (actor: number): HistoryEntry => ({ actor, meta: { kind: 'draw_blind' } })

function board(obs: object, history: HistoryEntry[]) {
  return (
    <KahunaBoard
      observation={obs}
      meta={META}
      seat={ME}
      yourTurn={false}
      legalActions={[]}
      history={history}
      result={null}
      submitAction={async () => false}
    />
  )
}

const overlayLabels = () =>
  [...document.querySelectorAll('.kahuna-overlay-label')].map((el) => el.textContent)

beforeAll(() => {
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver
  window.matchMedia = (() => ({
    matches: false,
    addEventListener() {},
    removeEventListener() {},
  })) as unknown as typeof window.matchMedia
  Object.assign(SVGElement.prototype, { getScreenCTM: () => null })
})

beforeEach(() => {
  vi.useFakeTimers()
  sound.playSound.mockClear()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('opponent turn sequencing', () => {
  it('holds the draw cue and round score until the play reveal ends', () => {
    const history: HistoryEntry[] = [drawBlind(ME)]
    const { rerender } = render(board(observation(), history))

    // One poll brings the opponent's whole turn: a play, then the draw that
    // empties the pile and scores the round.
    const after = observation({
      bridges: [OPP, null],
      opponent_hand_count: 2,
      pile_count: 0,
      scores: [0, 2],
      scoring_count: 1,
    })
    rerender(board(after, [...history, place(OPP, ['ALOA', 'BARI']), drawBlind(OPP)]))

    // The reveal shows alone; the table still shows the pre-play state.
    expect(overlayLabels()).toEqual(['Opponent played'])
    expect(screen.getByText('Draw (1)')).toBeTruthy()
    expect(document.querySelectorAll('.kahuna-opp .card.facedown')).toHaveLength(3)
    expect(document.querySelector('.drawn-in, .ghost-taken')).toBeNull()
    expect(sound.playSound).not.toHaveBeenCalledWith('draw')
    expect(sound.playSound).not.toHaveBeenCalledWith('round')

    act(() => vi.advanceTimersByTime(3000))

    expect(overlayLabels()).toEqual(['Round 1 scored'])
    expect(screen.getByText('Draw (0)')).toBeTruthy()
    expect(document.querySelectorAll('.kahuna-opp .card.facedown')).toHaveLength(2)
    expect(document.querySelector('.kahuna-opp .drawn-in')).toBeTruthy()
    expect(sound.playSound).toHaveBeenCalledWith('draw')
    expect(sound.playSound).toHaveBeenCalledWith('round')

    act(() => vi.advanceTimersByTime(6000))
    expect(overlayLabels()).toEqual([])
  })

  it('waits for every queued play before the draw cue', () => {
    const { rerender } = render(board(observation(), []))
    const h1 = [place(OPP, ['ALOA'])]
    rerender(board(observation({ bridges: [OPP, null], opponent_hand_count: 2 }), h1))
    act(() => vi.advanceTimersByTime(1000))
    const h2 = [...h1, place(OPP, ['COCO']), drawBlind(OPP)]
    rerender(board(observation({ bridges: [OPP, OPP], opponent_hand_count: 2, pile_count: 0 }), h2))

    act(() => vi.advanceTimersByTime(2000)) // first reveal ends, second starts
    expect(overlayLabels()).toEqual(['Opponent played'])
    expect(screen.getByText('COCO', { selector: '.revealed' })).toBeTruthy()
    expect(document.querySelector('.ghost-taken')).toBeNull()

    act(() => vi.advanceTimersByTime(3000))
    expect(overlayLabels()).toEqual([])
    expect(document.querySelector('.ghost-taken')).toBeTruthy()
  })
})

describe('your drawn card', () => {
  const drawnCard = () => document.querySelector('.kahuna-cards .card.drawn, .kahuna-cards .card.drawn-held')

  it('stays flagged through an opponent reveal, then settles', () => {
    const { rerender } = render(board(observation({ hand: ['ALOA', 'COCO'] }), []))
    const h1 = [drawBlind(ME)]
    rerender(board(observation({ hand: ['ALOA', 'BARI', 'COCO'], pile_count: 0 }), h1))
    expect(drawnCard()?.textContent).toBe('BARI')

    // The opponent replies at once; polls keep delivering equal hands.
    act(() => vi.advanceTimersByTime(800))
    const h2 = [...h1, place(OPP, ['ALOA'])]
    rerender(board(observation({ hand: ['ALOA', 'BARI', 'COCO'], bridges: [OPP, null] }), h2))
    expect(drawnCard()?.className).toContain('drawn-held')
    act(() => vi.advanceTimersByTime(2900))
    rerender(board(observation({ hand: ['ALOA', 'BARI', 'COCO'], bridges: [OPP, null] }), h2))
    expect(drawnCard()?.className).toContain('drawn-held')

    // Reveal over: the settle animation runs, then the flag clears.
    act(() => vi.advanceTimersByTime(200))
    expect(drawnCard()?.className).toContain('drawn')
    expect(drawnCard()?.className).not.toContain('drawn-held')
    act(() => vi.advanceTimersByTime(2500))
    expect(drawnCard()).toBeNull()
  })

  it('clears even when a poll re-sends the same hand', () => {
    const { rerender } = render(board(observation({ hand: ['ALOA'] }), []))
    const h1 = [drawBlind(ME)]
    rerender(board(observation({ hand: ['ALOA', 'COCO'] }), h1))
    act(() => vi.advanceTimersByTime(1000))
    rerender(board(observation({ hand: ['ALOA', 'COCO'] }), h1))
    act(() => vi.advanceTimersByTime(1500))
    expect(drawnCard()).toBeNull()
  })
})
