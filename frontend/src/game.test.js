import assert from 'node:assert/strict'
import test from 'node:test'
import { outcome, recognitionError, summarize } from './game.js'
import { projector, validBox, validPoint } from './coordinates.js'

test('all nine player/computer combinations', () => {
  const moves = ['rock', 'paper', 'scissors']
  const expected = [
    ['draw', 'loss', 'win'],
    ['win', 'draw', 'loss'],
    ['loss', 'win', 'draw'],
  ]
  moves.forEach((player, row) => moves.forEach((computer, column) => {
    assert.equal(outcome(player, computer), expected[row][column])
  }))
})

test('score totals, win rate, and current and best streaks', () => {
  assert.deepEqual(summarize([]), { win: 0, loss: 0, draw: 0, streak: 0, best: 0, rate: 0 })
  const history = ['win', 'win', 'draw', 'loss', 'win'].map(result => ({ result }))
  assert.deepEqual(summarize(history), { win: 3, loss: 1, draw: 1, streak: 1, best: 2, rate: 60 })
})

test('failed recognition, low confidence, and unknown gestures cannot score', () => {
  const valid = { detected: true, gesture: 'rock', confidence: 0.55, finger_count: 5 }
  assert.equal(recognitionError(valid, 0.55), '')
  assert.ok(recognitionError({ ...valid, detected: false }, 0.55))
  assert.ok(recognitionError({ ...valid, confidence: 0.54 }, 0.55))
  assert.ok(recognitionError({ ...valid, gesture: 'hand' }, 0.55))
})

test('cover cropping, contain letterboxing, and horizontal reflection', () => {
  const source = { width: 640, height: 480 }
  const target = { width: 320, height: 180 }
  assert.deepEqual(projector(source, target)([100, 80]), [50, 10])
  assert.deepEqual(projector(source, target, 'cover', true)([100, 80]), [270, 10])
  assert.deepEqual(projector(source, target, 'contain')([100, 80]), [77.5, 30])
  assert.deepEqual(projector(source, target, 'contain', true)([100, 80]), [242.5, 30])
})

test('malformed overlay data is ignored', () => {
  assert.equal(validBox([1, 2, 3, 4]), true)
  assert.equal(validBox([3, 2, 1, 4]), false)
  assert.equal(validBox(null), false)
  assert.equal(validPoint([3, 4, 0.8]), true)
  assert.equal(validPoint(['3', 4]), false)
  assert.equal(validPoint([]), false)
})
