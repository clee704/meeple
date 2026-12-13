import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GameRendererProps } from './games/registry'
import { MatchScreen } from './MatchScreen'
import { playSound } from './sound'
import type { Envelope, HistoryEntry, Session } from './types'

const api = vi.hoisted(() => ({ getState: vi.fn(), postAction: vi.fn(), leaveMatch: vi.fn() }))
vi.mock('./api', async (importOriginal) => ({ ...(await importOriginal<typeof import('./api')>()), ...api }))
vi.mock('./sound', () => ({ playSound: vi.fn() }))

// Stands in for a renderer that replays every new move before settling,
// until the test says the replay is done.
vi.mock('./games/registry', async () => {
  const { useLayoutEffect, useState } = await import('react')
  function ReplayingBoard({ history, reportPresenting }: GameRendererProps) {
    const [seen, setSeen] = useState(history.length)
    const [replaying, setReplaying] = useState(false)
    if (seen !== history.length) {
      setSeen(history.length)
      setReplaying(true)
    }
    useLayoutEffect(() => {
      if (!replaying) return
      reportPresenting?.(true)
      return () => reportPresenting?.(false)
    }, [replaying, reportPresenting])
    return <button onClick={() => setReplaying(false)}>finish replay</button>
  }
  return { renderers: { kahuna: ReplayingBoard } }
})

const session: Session = { matchId: 'm', gameId: 'kahuna', seat: 0, token: 't' }
const opponentDraw: HistoryEntry = { actor: 1, meta: { kind: 'draw_blind' } }

function envelope(version: number, overrides: Partial<Envelope> = {}): Envelope {
  return {
    version,
    game_id: 'kahuna',
    seat: 0,
    status: 'in_progress',
    to_move: 1,
    your_turn: false,
    observation: {},
    legal_actions: [],
    history: [],
    history_from: 0,
    result: null,
    forfeited_by: null,
    turn_count: 1,
    elapsed_seconds: 0,
    turn_elapsed_seconds: 0,
    opponent_name: null,
    ...overrides,
  }
}

beforeEach(() => {
  vi.useFakeTimers()
  api.getState.mockReset()
  vi.mocked(playSound).mockClear()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('MatchScreen', () => {
  it('keeps the verdict and Back to lobby until the board has replayed the ending', async () => {
    api.getState.mockResolvedValueOnce(envelope(2)).mockResolvedValue(
      envelope(3, {
        status: 'finished',
        to_move: null,
        history: [{ actor: 1, meta: { kind: 'skip' } }],
        result: { winner: 0, scores: [1, -1], points: [3, 1] },
      }),
    )
    render(<MatchScreen session={session} onExit={vi.fn()} onError={vi.fn()} />)
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(screen.getByText(/Opponent's turn/)).toBeTruthy()

    await act(() => vi.advanceTimersByTimeAsync(1000)) // the next poll brings the ending
    expect(screen.getByText(/Opponent's turn/)).toBeTruthy()
    expect(screen.queryByText('Back to lobby')).toBeNull()

    fireEvent.click(screen.getByText('finish replay'))
    expect(screen.getByText('You win!')).toBeTruthy()
    expect(screen.getByText('Back to lobby')).toBeTruthy()
  })

  it("chimes your turn only once the board has replayed the opponent's", async () => {
    api.getState
      .mockResolvedValueOnce(envelope(2))
      .mockResolvedValue(envelope(3, { to_move: 0, your_turn: true, history: [opponentDraw] }))
    render(<MatchScreen session={session} onExit={vi.fn()} onError={vi.fn()} />)
    await act(() => vi.advanceTimersByTimeAsync(0))

    await act(() => vi.advanceTimersByTimeAsync(1000)) // the next poll brings the opponent's draw
    expect(screen.getByText(/Opponent's turn/)).toBeTruthy()
    expect(playSound).not.toHaveBeenCalledWith('your-turn')

    fireEvent.click(screen.getByText('finish replay'))
    expect(screen.getByText(/Your turn/)).toBeTruthy()
    expect(playSound).toHaveBeenCalledWith('your-turn')
  })

  it('stops the held clocks where a forfeit ended the match', async () => {
    api.getState
      .mockResolvedValueOnce(envelope(2, { turn_count: 2, elapsed_seconds: 10, turn_elapsed_seconds: 3 }))
      .mockResolvedValue(
        // The opponent drew, which passed the turn, then quit.
        envelope(3, {
          status: 'finished',
          to_move: null,
          history: [opponentDraw],
          turn_count: 3,
          elapsed_seconds: 11,
          turn_elapsed_seconds: 0.5,
          result: { winner: 0, scores: [1, -1] },
          forfeited_by: 1,
        }),
      )
    render(<MatchScreen session={session} onExit={vi.fn()} onError={vi.fn()} />)
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(screen.getByText("Opponent's turn · 00:03")).toBeTruthy()

    // The forfeit arrives with the next poll, while the board replays.
    await act(() => vi.advanceTimersByTimeAsync(4000))
    expect(screen.getByText("Opponent's turn · 00:04")).toBeTruthy()
  })
})
