import React from 'react'
import { gestures } from './game'
import { validBox, validPoint } from './coordinates'

export default function Analysis({ scan, status, fingerLabels }) {
  const data = scan?.data
  const confidence = Number.isFinite(data?.confidence) ? Math.round(data.confidence * 100) : null
  const fingers = Array.isArray(data?.fingers) ? data.fingers : []
  const points = Array.isArray(data?.keypoints) ? data.keypoints.filter(validPoint) : []
  return <section className="panel analysis">
    <div className="section-title"><h2>AI 분석</h2><span className="tag">{scan?.mock ? 'MOCK 데이터' : status}</span></div>
    <dl className="readouts">
      <div><dt>인식된 동작</dt><dd>{data?.gesture === 'unknown' ? '판별 불가' : (gestures[data?.gesture]?.label ?? data?.gesture ?? '—')}</dd></div>
      <div><dt>손 인식 여부</dt><dd>{data ? (data.detected ? '탐지됨' : '미탐지') : '—'}</dd></div>
      <div><dt>예측 신뢰도</dt><dd>{confidence === null ? '—' : confidence + '%'}<progress max="100" value={confidence ?? 0} aria-label="예측 신뢰도" /></dd></div>
      <div><dt>추론 시간</dt><dd>{Number.isFinite(data?.inference_ms) ? data.inference_ms.toFixed(2) + ' ms' : '—'}</dd></div>
      <div><dt>펼쳐진 손가락</dt><dd>{fingers.length ? data.finger_count + '개' : '—'}</dd></div>
      <div><dt>손가락별 상태</dt><dd className="fingers">{fingers.length ? fingers.map((value, index) =>
        <span className={value ? 'active' : ''} key={index}>{value ? '●' : '○'} {fingerLabels?.[index] ?? (index + 1)}</span>) : '—'}</dd></div>
    </dl>
    <details><summary>관절 좌표와 탐지 영역</summary>
      <p>관절 {data ? points.length + '개' : '—'}</p>
      {!!points.length && <ol className="points">{points.map(([x, y], index) => <li key={index}>{x.toFixed(1)}, {y.toFixed(1)}</li>)}</ol>}
      <p>영역 {validBox(data?.bbox) ? data.bbox.map(value => value.toFixed(1)).join(' · ') : '—'}</p>
    </details>
  </section>
}
