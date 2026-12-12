import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import type { HistoryEntry } from '../types'
import { KahunaBoard } from './KahunaBoard'
import type { KahunaObservation } from './kahunaTypes'
import type { GameRendererProps } from './registry'

vi.mock('../sound', () => ({ playSound: vi.fn() }))

const ME = 0
const OPP = 1

beforeAll(() => {
  // jsdom has no layout: stub what the island-label sizing reads.
  globalThis.ResizeObserver ??= class {
    observe() {}
    disconnect() {}
    unobserve() {}
  }
  window.matchMedia ??= (query: string) =>
    ({ matches: false, media: query, addEventListener() {}, removeEventListener() {} }) as unknown as MediaQueryList
  SVGSVGElement.prototype.getScreenCTM ??= () => null
})

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

function observation(overrides: Partial<KahunaObservation> = {}): KahunaObservation {
  return {
    bridges: [null, null],
    control: { ALOA: null, BARI: null, COCO: null },
    hand: ['ALOA', 'BARI'],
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

function board(obs: KahunaObservation, history: HistoryEntry[], extra: Partial<GameRendererProps> = {}) {
  return (
    <KahunaBoard
      observation={obs as unknown as Record<string, unknown>}
      meta={{ islands: ['ALOA', 'BARI', 'COCO'], bridges: [['ALOA', 'BARI'], ['BARI', 'COCO']] }}
      seat={ME}
      yourTurn={false}
      legalActions={[]}
      history={history}
      result={null}
      submitAction={vi.fn()}
      {...extra}
    />
  )
}

describe('KahunaBoard', () => {
  it("shows the opponent's draw only after their play has played out, then hands over the turn", () => {
    const reportPresenting = vi.fn()
    const { container, rerender } = render(board(observation(), [], { reportPresenting }))
    const turn: HistoryEntry[] = [
      { actor: OPP, meta: { kind: 'place', bridge: 0, islands: ['ALOA', 'BARI'], spend: ['ALOA'] } },
      { actor: OPP, meta: { kind: 'take_faceup', slot: 1, card: 'BARI' } },
    ]
    const after = observation({ bridges: [OPP, null], face_up: ['ALOA', 'KAHU', 'COCO'], discard: ['ALOA'] })
    // The opponent's whole turn arrives in one poll.
    rerender(board(after, turn, { reportPresenting, yourTurn: true }))
    const ghost = () => container.querySelector('.ghost-taken')

    expect(screen.getByText('Opponent played')).toBeTruthy()
    expect(ghost()).toBeNull()
    expect(screen.queryByText('KAHU')).toBeNull() // the face-up refill waits for the draw
    expect(reportPresenting).toHaveBeenLastCalledWith(true)

    act(() => vi.advanceTimersByTime(3000))
    expect(screen.queryByText('Opponent played')).toBeNull()
    expect(ghost()).toBeNull()

    act(() => vi.advanceTimersByTime(700))
    expect(ghost()?.textContent).toBe('BARI')
    expect(container.querySelector('.drawn-in')).not.toBeNull()
    expect(screen.queryByText('Play')).toBeNull()

    act(() => vi.advanceTimersByTime(1600))
    expect(ghost()).toBeNull()
    expect(reportPresenting).toHaveBeenLastCalledWith(false)
    expect(screen.getByText('Play')).toBeTruthy()
  })

  // The opponent takes the last face-up card from an empty pile, which
  // scores the round and reshuffles the discards into a new supply.
  const held = { bridges: [ME, OPP], control: { ALOA: ME, BARI: null, COCO: null } }
  const beforeScoring = observation({ ...held, face_up: [null, 'BARI', null], pile_count: 0, discard: ['COCO', 'KAHU'] })
  const scoringTake: HistoryEntry = { actor: OPP, meta: { kind: 'take_faceup', slot: 1, card: 'BARI' } }
  const scored = observation({
    ...held,
    opponent_hand_count: 4,
    face_up: ['COCO', 'KAHU', null],
    pile_count: 0,
    scores: [1, 0],
    scoring_count: 1,
    round_points: [[1, 0]],
  })

  it("keeps the opponent's round score up until your turn starts", () => {
    const reportPresenting = vi.fn()
    const { rerender } = render(board(beforeScoring, [], { reportPresenting }))
    rerender(board(scored, [scoringTake], { reportPresenting, yourTurn: true }))

    act(() => vi.advanceTimersByTime(1600)) // the draw
    expect(screen.getByText('Round 1 scored')).toBeTruthy()
    act(() => vi.advanceTimersByTime(3999))
    expect(screen.getByText('Round 1 scored')).toBeTruthy()
    expect(reportPresenting).toHaveBeenLastCalledWith(true)

    act(() => vi.advanceTimersByTime(1))
    expect(screen.queryByText('Round 1 scored')).toBeNull()
    expect(reportPresenting).toHaveBeenLastCalledWith(false)
  })

  it("doesn't bring back a round score whose replay was cut short", () => {
    const reportPresenting = vi.fn()
    const { rerender } = render(board(beforeScoring, [], { reportPresenting }))
    rerender(board(scored, [scoringTake], { reportPresenting, yourTurn: true }))
    act(() => vi.advanceTimersByTime(1600)) // the draw
    act(() => vi.advanceTimersByTime(500)) // half a second of the score

    // You skip from another tab, which ends the replay; the opponent replies.
    const skip: HistoryEntry = { actor: ME, meta: { kind: 'skip' } }
    rerender(board(scored, [scoringTake, skip], { reportPresenting }))
    act(() => vi.advanceTimersByTime(1000))
    const take: HistoryEntry = { actor: OPP, meta: { kind: 'take_faceup', slot: 0, card: 'COCO' } }
    const next = observation({ ...scored, opponent_hand_count: 5, face_up: [null, 'KAHU', null] })
    rerender(board(next, [scoringTake, skip, take], { reportPresenting }))

    expect(reportPresenting).toHaveBeenLastCalledWith(true)
    expect(screen.queryByText('Round 1 scored')).toBeNull()
  })

  it('clears the drawn-card highlight even when another update lands during it', () => {
    const { rerender } = render(board(observation(), []))
    const myDraw: HistoryEntry = { actor: ME, meta: { kind: 'draw_blind' } }
    rerender(board(observation({ hand: ['ALOA', 'BARI', 'LALE'] }), [myDraw]))
    expect(screen.getByText('LALE').className).toContain('drawn')

    act(() => vi.advanceTimersByTime(1000))
    const skip: HistoryEntry = { actor: OPP, meta: { kind: 'skip' } }
    rerender(board(observation({ hand: ['ALOA', 'BARI', 'LALE'] }), [myDraw, skip]))
    act(() => vi.advanceTimersByTime(2000))

    expect(screen.getByText('LALE').className).not.toContain('drawn')
  })

  it("keeps your drawn card flagged while the opponent's turn replays", () => {
    const hand = ['ALOA', 'BARI', 'LALE']
    const myDraw: HistoryEntry = { actor: ME, meta: { kind: 'draw_blind' } }
    const { rerender } = render(board(observation(), []))
    rerender(board(observation({ hand }), [myDraw]))
    act(() => vi.advanceTimersByTime(500))

    // The opponent plays at once.
    const play: HistoryEntry = {
      actor: OPP,
      meta: { kind: 'place', bridge: 0, islands: ['ALOA', 'BARI'], spend: ['ALOA'] },
    }
    rerender(board(observation({ hand, bridges: [OPP, null], discard: ['ALOA'] }), [myDraw, play]))
    expect(screen.getByText('LALE').className).toBe('card drawn paused')

    act(() => vi.advanceTimersByTime(3000))
    act(() => vi.advanceTimersByTime(700)) // the replay ends
    expect(screen.getByText('LALE').className).toBe('card drawn')
    act(() => vi.advanceTimersByTime(1900)) // 2.4 s flagged in all
    expect(screen.getByText('LALE').className).toBe('card drawn')
    act(() => vi.advanceTimersByTime(100))
    expect(screen.getByText('LALE').className).toBe('card')
  })

  it('restarts the flag when your next draw lands where a flagged card is', () => {
    const myDraw: HistoryEntry = { actor: ME, meta: { kind: 'draw_blind' } }
    const { rerender } = render(board(observation(), []))
    rerender(board(observation({ hand: ['ALOA', 'BARI', 'LALE'] }), [myDraw]))
    const flagged = screen.getByText('LALE')

    const skip: HistoryEntry = { actor: OPP, meta: { kind: 'skip' } }
    rerender(board(observation({ hand: ['ALOA', 'BARI', 'KAHU', 'LALE'] }), [myDraw, skip, myDraw]))

    // A new element, so its animation starts over.
    expect(screen.getByText('KAHU')).not.toBe(flagged)
    expect(screen.getByText('KAHU').className).toBe('card drawn')
  })

  it('keeps focus on your drawn card when its flag clears', () => {
    const myDraw: HistoryEntry = { actor: ME, meta: { kind: 'draw_blind' } }
    const hand = ['ALOA', 'BARI', 'LALE']
    const { rerender } = render(board(observation(), []))
    rerender(board(observation({ hand }), [myDraw]))
    // The opponent skips at once, so the turn is yours while LALE is flagged.
    const skip: HistoryEntry = { actor: OPP, meta: { kind: 'skip' } }
    rerender(board(observation({ hand }), [myDraw, skip], { yourTurn: true }))
    screen.getByText('LALE').focus()

    act(() => vi.advanceTimersByTime(2500))

    expect(screen.getByText('LALE').className).toBe('card')
    expect(document.activeElement).toBe(screen.getByText('LALE'))
  })
})
