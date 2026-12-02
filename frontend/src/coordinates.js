export const validPoint = point => Array.isArray(point) && point.length >= 2 &&
  point.slice(0, 2).every(Number.isFinite)

export const validBox = box => Array.isArray(box) && box.length === 4 &&
  box.every(Number.isFinite) && box[2] > box[0] && box[3] > box[1]

export function projector(source, target, fit = 'cover', mirror = false) {
  const scale = Math[fit === 'contain' ? 'min' : 'max'](
    target.width / source.width, target.height / source.height,
  )
  const offsetX = (target.width - source.width * scale) / 2
  const offsetY = (target.height - source.height * scale) / 2
  return ([x, y]) => {
    const displayedX = x * scale + offsetX
    return [mirror ? target.width - displayedX : displayedX, y * scale + offsetY]
  }
}
