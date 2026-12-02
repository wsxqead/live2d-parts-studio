// View transform between screen (canvas CSS px) and ORIGINAL image px.
// screen = image * scale + offset   <=>   image = (screen - offset) / scale
export function toImage(v, sx, sy) {
  return { x: (sx - v.ox) / v.scale, y: (sy - v.oy) / v.scale };
}
export function toScreen(v, ix, iy) {
  return { x: ix * v.scale + v.ox, y: iy * v.scale + v.oy };
}
// Zoom by factor keeping the image point under (sx, sy) fixed.
export function zoomAt(v, sx, sy, factor, min = 0.02, max = 64) {
  const s = Math.min(max, Math.max(min, v.scale * factor));
  const p = toImage(v, sx, sy);
  return { scale: s, ox: sx - p.x * s, oy: sy - p.y * s };
}
export function fit(w, h, cw, ch, pad = 20) {
  const s = Math.min((cw - pad * 2) / w, (ch - pad * 2) / h);
  return { scale: s, ox: (cw - w * s) / 2, oy: (ch - h * s) / 2 };
}
// pixel index containing a sub-pixel coordinate
export function pixelOf(p) { return { x: Math.floor(p.x), y: Math.floor(p.y) }; }
