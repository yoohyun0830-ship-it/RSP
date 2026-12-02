import React, { useLayoutEffect, useRef, useState } from 'react'
import { projector, validBox, validPoint } from './coordinates'

export default function HandOverlay({ data, source, fit, mirror, showBox, showPoints }) {
  const ref = useRef(null)
  const [target, setTarget] = useState(null)
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setTarget({ width, height })
    })
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [])

  const project = source?.width && target?.width && target?.height
    ? projector(source, target, fit, mirror) : null
  let box
  if (project && showBox && validBox(data?.bbox)) {
    const [x1, y1] = project(data.bbox.slice(0, 2))
    const [x2, y2] = project(data.bbox.slice(2))
    box = <rect x={Math.min(x1, x2)} y={y1} width={Math.abs(x2 - x1)} height={y2 - y1} rx="6" />
  }
  return <svg className="overlay" ref={ref} aria-hidden="true">
    {data?.detected && box}
    {data?.detected && project && showPoints && Array.isArray(data.keypoints) &&
      data.keypoints.map((point, index) => {
        if (!validPoint(point) || (point.length === 3 && !(point[2] > 0))) return null
        const [x, y] = project(point)
        return <circle key={index} cx={x} cy={y} r="3.5" />
      })}
  </svg>
}
