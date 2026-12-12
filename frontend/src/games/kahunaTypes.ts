// Shape of meeple/games/kahuna/view.py's observation/meta payloads (the
// fields the renderer uses).
export interface KahunaObservation {
  bridges: (number | null)[]
  control: Record<string, number | null>
  hand: string[]
  opponent_hand_count: number
  face_up: (string | null)[]
  pile_count: number
  discard: string[]
  my_hidden_discards: string[]
  opponent_hidden_discard_count: number
  scores: number[]
  scoring_count: number
  round_points: number[][]
  final_turns_remaining: number | null
}

export interface KahunaMeta {
  islands: string[]
  bridges: [string, string][]
}
