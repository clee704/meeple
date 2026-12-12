import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GameRendererProps } from './games/registry'
import { MatchScreen } from './MatchScreen'
import type { Envelope, Session } from './types'

const api = vi.hoisted(() => ({ getState: vi.fn(), postAction: vi.fn(), leaveMatch: vi.fn() }))
vi.mock('./api', async (importOriginal) => ({ ...(await importOriginal<typeof import('./api')>()), ...api }))
vi.mock('./sound', () => ({ playSound: vi.fn() }))

// Stands in for a renderer that replays every new result before settling,
// until the test says the replay is done.
vi.mock('./games/registry', async () => {
  const { useLayoutEffect, useState } = await import('react')
  function ReplayingBoard({ result, reportPresenting }: GameRendererProps) {
    const [seen, setSeen] = useState(result)
    const [replaying, setReplaying] = useState(false)
    if (seen !== result) {
      setSeen(result)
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
    ...overrides,
  }
}

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
})

describe('MatchScreen', () => {
  it('keeps the verdict and Back to lobby until the board has replayed the ending', async () => {
    api.getState
      .mockResolvedValueOnce(envelope(2))
      .mockResolvedValue(
        envelope(3, { status: 'finished', to_move: null, result: { winner: 0, scores: [1, -1], points: [3, 1] } }),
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
})
