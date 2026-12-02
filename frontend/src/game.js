export const gestures = {
  rock: { label: '바위', icon: '✊' },
  paper: { label: '보', icon: '✋' },
  scissors: { label: '가위', icon: '✌️' },
}
export const moves = Object.keys(gestures)
export const results = { win: '승리', loss: '패배', draw: '무승부' }

const beats = { rock: 'scissors', paper: 'rock', scissors: 'paper' }

export function outcome(player, computer) {
  if (player === computer) return 'draw'
  return beats[player] === computer ? 'win' : 'loss'
}

export function recognitionError(data, threshold) {
  if (!data.detected) return '손을 화면 중앙에 놓고 다시 시도하세요.'
  if (!Number.isFinite(data.confidence) || data.confidence < threshold) return '신뢰도가 낮습니다. 손을 밝은 곳에서 다시 보여주세요.'
  if (!Object.hasOwn(gestures, data.gesture)) return '손동작을 판별하지 못했습니다. 손바닥을 카메라 쪽으로 향하게 하고 다시 시도하세요.'
  return ''
}

export function summarize(history) {
  const score = { win: 0, loss: 0, draw: 0, streak: 0, best: 0 }
  for (const round of history) {
    score[round.result]++
    score.streak = round.result === 'win' ? score.streak + 1 : 0
    score.best = Math.max(score.best, score.streak)
  }
  return { ...score, rate: history.length ? Math.round(100 * score.win / history.length) : 0 }
}
