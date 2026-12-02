import React, { useEffect, useRef, useState } from 'react'
import Analysis from './Analysis'
import HandOverlay from './HandOverlay'
import { modelInfo, predict, requestError } from './api'
import { gestures, moves, outcome, recognitionError, results, summarize } from './game'

const modes = { battle: '기본 대결', five: '5라운드', practice: '연습', mock: 'Mock 테스트' }
const statuses = { checking: '연결 확인 중', ready: 'AI 모델 연결됨', missing: '모델 미등록', error: '모델 로드 오류', offline: '서버 연결 끊김' }

function wait(signal) {
  return new Promise(resolve => {
    const done = () => {
      clearTimeout(timer)
      signal.removeEventListener('abort', done)
      resolve()
    }
    const timer = setTimeout(done, 1000)
    signal.addEventListener('abort', done, { once: true })
  })
}

function encodeFrame(image, width, height) {
  if (!width || !height) throw new Error('capture')
  const scale = Math.min(1, 1920 / Math.max(width, height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(width * scale))
  canvas.height = Math.max(1, Math.round(height * scale))
  canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height)
  return new Promise((resolve, reject) => canvas.toBlob(file => {
    if (file) resolve({ file, width: canvas.width, height: canvas.height })
    else reject(new Error('capture'))
  }, 'image/jpeg', 0.92))
}

export default function Game() {
  const [mode, setMode] = useState('battle')
  const [model, setModel] = useState({ model_status: 'checking' })
  const [camera, setCamera] = useState('off')
  const [history, setHistory] = useState([])
  const [scan, setScan] = useState(null)
  const [preview, setPreview] = useState(null)
  const [computer, setComputer] = useState(null)
  const [message, setMessage] = useState('')
  const [phase, setPhase] = useState('')
  const [count, setCount] = useState(0)
  const [showBox, setShowBox] = useState(true)
  const [showPoints, setShowPoints] = useState(true)
  const [mockMove, setMockMove] = useState('rock')
  const video = useRef(null)
  const stream = useRef(null)
  const mounted = useRef(false)
  const active = useRef(null)
  const previewUrl = useRef(null)

  const status = statuses[model.model_status]
  const score = summarize(history)
  const last = computer ? history.at(-1) : null
  const finished = mode === 'five' && history.length >= 5
  const matchResult = score.win === score.loss ? 'draw' : score.win > score.loss ? 'win' : 'loss'
  const isMock = mode === 'mock'
  const canPredict = model.model_status === 'ready' || (isMock && ['ready', 'missing', 'error'].includes(model.model_status))
  const locked = Boolean(phase && phase !== 'practice')

  useEffect(() => {
    mounted.current = true
    const controller = new AbortController()
    async function refresh() {
      try {
        const info = await modelInfo(controller.signal)
        if (!controller.signal.aborted) setModel(info)
      } catch {
        if (!controller.signal.aborted) setModel({ model_status: 'offline' })
      }
    }
    refresh()
    const timer = setInterval(refresh, 20000)
    return () => {
      mounted.current = false
      controller.abort()
      active.current?.abort()
      clearInterval(timer)
      stream.current?.getTracks().forEach(track => track.stop())
      if (previewUrl.current) URL.revokeObjectURL(previewUrl.current)
    }
  }, [])

  useEffect(() => {
    if (mode !== 'practice' || camera !== 'on' || !canPredict || preview) return
    const timer = setInterval(() => {
      if (video.current?.readyState >= 2) run('practice')
    }, 1100)
    return () => clearInterval(timer)
  }, [mode, camera, canPredict, model.confidence_threshold, preview])

  function setFrame(frame, mirror, fit) {
    if (previewUrl.current) URL.revokeObjectURL(previewUrl.current)
    previewUrl.current = frame ? URL.createObjectURL(frame.file) : null
    setPreview(frame ? { url: previewUrl.current, mirror, fit } : null)
  }

  function reset() {
    active.current?.abort()
    setHistory([])
    setScan(null)
    setFrame(null)
    setComputer(null)
    setMessage('')
    setCount(0)
  }

  async function toggleCamera() {
    if (camera === 'on') {
      active.current?.abort()
      stream.current?.getTracks().forEach(track => track.stop())
      stream.current = null
      video.current.srcObject = null
      setCamera('off')
      setScan(null)
      setFrame(null)
      setMessage('')
      return
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setMessage('카메라를 사용하려면 localhost 또는 HTTPS로 접속하세요.')
      return
    }
    setCamera('opening')
    setMessage('')
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 } }, audio: false })
      if (!mounted.current) {
        media.getTracks().forEach(track => track.stop())
        return
      }
      stream.current = media
      video.current.srcObject = media
      setCamera('on')
      setScan(null)
      setFrame(null)
      media.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        if (stream.current !== media) return
        active.current?.abort()
        stream.current = null
        if (video.current) video.current.srcObject = null
        setCamera('off')
        setScan(null)
        setFrame(null)
        setMessage('카메라 연결이 끊겼습니다.')
      }))
    } catch (error) {
      if (!mounted.current) return
      setCamera('off')
      setMessage({
        NotAllowedError: '브라우저에서 카메라 접근을 허용해 주세요.',
        NotFoundError: '연결된 카메라를 찾을 수 없습니다.',
        NotReadableError: '카메라를 열 수 없습니다. 다른 앱의 사용 여부를 확인하세요.',
      }[error.name] || '카메라를 활성화할 수 없습니다.')
    }
  }

  async function run(kind, upload) {
    if (active.current || !canPredict || (kind === 'round' && finished)) return
    const controller = new AbortController()
    const { signal } = controller
    active.current = controller
    setPhase(kind)
    if (kind !== 'practice') setMessage('')
    if (kind === 'round') {
      setComputer(null)
      setScan(null)
      setFrame(null)
    }
    const rival = kind === 'round' ? moves[Math.floor(Math.random() * moves.length)] : null
    try {
      if (rival) {
        for (let remaining = 3; remaining > 0; remaining--) {
          setCount(remaining)
          await wait(signal)
          if (signal.aborted) return
        }
        setCount(0)
      }
      const mirror = !upload && camera === 'on'
      const fit = upload ? 'contain' : 'cover'
      let frame
      if (upload) {
        if (upload.size > 8 * 1024 * 1024) {
          setMessage('이미지는 8 MiB 이하여야 합니다.')
          return
        }
        let bitmap
        try {
          bitmap = await createImageBitmap(upload)
          if (signal.aborted) return
          frame = await encodeFrame(bitmap, bitmap.width, bitmap.height)
        } catch {
          if (!signal.aborted) setMessage('이 이미지 형식을 브라우저에서 읽을 수 없습니다.')
          return
        } finally {
          bitmap?.close()
        }
      } else if (mirror) {
        const current = video.current
        frame = await encodeFrame(current, current.videoWidth, current.videoHeight)
      }
      if (signal.aborted) return
      if (kind !== 'practice') {
        setFrame(frame, mirror, fit)
        setScan(null)
      }
      const source = frame || { width: 640, height: 480 }
      const data = await predict(frame?.file, { mock: isMock, move: mockMove }, signal)
      if (signal.aborted) return
      setScan({ data, source: { width: source.width, height: source.height }, mirror, fit, mock: isMock })
      const error = recognitionError(data, model.confidence_threshold)
      if (error) {
        setMessage(error)
        return
      }
      if (rival) {
        const result = outcome(data.gesture, rival)
        setComputer(rival)
        setHistory(previous => [...previous, { player: data.gesture, computer: rival, result }])
      } else {
        setMessage('손동작 분석이 완료되었습니다.')
      }
    } catch (error) {
      if (!signal.aborted) setMessage(requestError(error))
    } finally {
      active.current = null
      if (mounted.current) {
        setCount(0)
        setPhase('')
      }
    }
  }

  const feedback = message || (finished ? '5라운드 종료 · 최종 ' + results[matchResult] :
    last ? results[last.result] + ' · ' + gestures[last.player].label + ' vs ' + gestures[last.computer].label :
    isMock ? 'MOCK · 선택한 동작을 테스트 데이터로 사용합니다.' :
    !canPredict ? 'AI 모델 연결 상태를 확인하거나 Mock 테스트를 시작하세요.' :
    mode === 'practice' ? '카메라를 켜면 손동작을 주기적으로 분석합니다.' :
    '카운트다운이 끝날 때 손동작을 보여주세요.')

  return <div className="app">
    <header className="masthead">
      <div className="brand"><span className="brand-mark" aria-hidden="true">✊</span><h1>AI RPS <em>BATTLE</em></h1></div>
      <span className={'status ' + model.model_status}><i />{status}</span>
    </header>
    <main>
      <div className="game-top">
        <nav aria-label="게임 모드" className="modes">
          {Object.entries(modes).map(([id, label]) => <button key={id} className={mode === id ? 'selected' : ''}
            aria-pressed={mode === id} disabled={locked} onClick={() => { if (id !== mode) { reset(); setMode(id) } }}>{label}</button>)}
        </nav>
        <button className="reset" disabled={locked} onClick={reset}>다시 시작</button>
      </div>

      <section className="scoreboard" aria-label="점수판">
        <div><span>라운드</span><strong>{finished ? 5 : history.length + 1}{mode === 'five' && <small> / 5</small>}</strong></div>
        <div><span>승리</span><strong className="mint">{score.win}</strong></div>
        <div><span>패배</span><strong className="red">{score.loss}</strong></div>
        <div><span>무승부</span><strong>{score.draw}</strong></div>
        <div><span>승률</span><strong>{score.rate}<small>%</small></strong></div>
        <div><span>현재 / 최고 연승</span><strong>{score.streak}<small> / {score.best}</small></strong></div>
      </section>

      <section className="arena" aria-label="대결 화면">
        <article className="panel">
          <div className="card-heading"><h2><b>YOU</b> 사용자</h2><span>{preview ? '분석 이미지' : camera === 'on' ? '카메라 켜짐' : '카메라 꺼짐'}</span></div>
          <div className="stage">
            <video ref={video} autoPlay playsInline muted className="media mirrored" hidden={camera !== 'on' || !!preview} />
            {preview && <img src={preview.url} className={'media ' + (preview.mirror ? 'mirrored' : '')}
              style={{ objectFit: preview.fit }} alt="분석한 이미지" />}
            {!preview && camera !== 'on' && <div className="placeholder">
              <span className="large-icon" aria-hidden="true">{scan?.mock && gestures[scan.data.gesture]?.icon || '⌖'}</span>
              <span>{isMock ? '카메라 없이 Mock 대결 가능' : '카메라를 켜거나 이미지를 업로드하세요'}</span>
            </div>}
            <HandOverlay data={scan?.data} source={scan?.source} mirror={scan?.mirror} fit={scan?.fit} showBox={showBox} showPoints={showPoints} />
            {count > 0 && <strong aria-live="assertive" className="count" key={count}>{count}</strong>}
          </div>
        </article>
        <div className="versus" aria-hidden="true">VS</div>
        <article className="panel">
          <div className="card-heading"><h2><b>CPU</b> 컴퓨터</h2><span>{computer ? '선택 공개' : '대기 중'}</span></div>
          <div className={'stage cpu-stage ' + (last?.result || '')}>
            <div className="placeholder"><span className="large-icon" aria-hidden="true">{computer ? gestures[computer].icon : '?'}</span>
              <strong>{computer ? gestures[computer].label : '숨겨진 손동작'}</strong></div>
          </div>
        </article>
      </section>

      <section className="panel controls" aria-label="게임 조작">
        <div className="buttons">
          <button disabled={locked || camera === 'opening'} onClick={toggleCamera}>{camera === 'opening' ? '카메라 연결 중' : camera === 'on' ? '카메라 끄기' : '카메라 켜기'}</button>
          {mode !== 'practice' && <button className="primary" disabled={!!phase || !canPredict || (!isMock && camera !== 'on') || finished}
            onClick={() => run('round')}>{count ? '카운트다운 중' : phase === 'round' ? '분석 중' : history.length && !finished ? '다음 라운드' : '게임 시작'}</button>}
          <label className={'button upload ' + ((!canPredict || !!phase) ? 'disabled' : '')}>이미지 업로드
            <input type="file" accept="image/*" disabled={!canPredict || !!phase} onChange={event => {
              const file = event.target.files?.[0]
              event.target.value = ''
              if (file) run('upload', file)
            }} />
          </label>
          {preview && mode === 'practice' && <button disabled={!!phase} onClick={() => { setFrame(null); setScan(null); setMessage('') }}>실시간 연습 재개</button>}
        </div>
        <div className="options">
          <label><input type="checkbox" checked={showBox} onChange={event => setShowBox(event.target.checked)} /> 탐지 영역</label>
          <label><input type="checkbox" checked={showPoints} onChange={event => setShowPoints(event.target.checked)} /> 손 관절</label>
          {isMock && <label>Mock 동작 <select value={mockMove} disabled={locked} onChange={event => setMockMove(event.target.value)}>
            {moves.map(id => <option key={id} value={id}>{gestures[id].label}</option>)}<option value="none">미탐지</option>
          </select></label>}
        </div>
        <div className={'feedback ' + (!message && last ? (finished ? matchResult : last.result) : '')}
          aria-live="polite" key={last && !message ? history.length : 'notice'}>{feedback}</div>
      </section>

      <div className="lower">
        <Analysis scan={scan} status={status} fingerLabels={scan?.mock ? model.mock_finger_labels : model.finger_labels} />
        <section className="panel history">
          <div className="section-title"><h2>라운드 기록</h2><span className="tag">{history.length}경기</span></div>
          {!history.length ? <p className="empty">첫 대결을 시작하면 기록이 표시됩니다.</p> :
            <ol reversed>{history.map((round, index) => ({ ...round, number: index + 1 })).reverse().map(round =>
              <li key={round.number}><span>R{round.number}</span>
                <span>{gestures[round.player].icon} {gestures[round.player].label} <i>vs</i> {gestures[round.computer].icon} {gestures[round.computer].label}</span>
                <strong className={round.result}>{results[round.result]}</strong></li>)}</ol>}
        </section>
      </div>
    </main>
  </div>
}
