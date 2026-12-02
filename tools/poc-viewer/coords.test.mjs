// node tools/poc-viewer/coords.test.mjs  — zoom/pan coordinate round-trip checks
import assert from 'node:assert/strict';
import { toImage, toScreen, zoomAt, fit } from './coords.js';

let v = fit(3000, 6000, 1200, 900);
let n = 0;
const rnd = (a, b) => a + Math.random() * (b - a);
for (let i = 0; i < 2000; i++) {
  v = zoomAt(v, rnd(0, 1200), rnd(0, 900), rnd(0.5, 2));
  if (i % 7 === 0) v = { ...v, ox: v.ox + rnd(-300, 300), oy: v.oy + rnd(-300, 300) }; // pan
  const ix = rnd(0, 3000), iy = rnd(0, 6000);
  const s = toScreen(v, ix, iy);
  const b = toImage(v, s.x, s.y);
  assert.ok(Math.abs(b.x - ix) < 1e-6 && Math.abs(b.y - iy) < 1e-6, `round trip at scale ${v.scale}`);
  // point under cursor stays fixed while zooming
  const sx = rnd(0, 1200), sy = rnd(0, 900);
  const before = toImage(v, sx, sy);
  const after = toImage(zoomAt(v, sx, sy, 1.25), sx, sy);
  if (zoomAt(v, sx, sy, 1.25).scale === v.scale * 1.25) {
    assert.ok(Math.abs(before.x - after.x) < 1e-6 && Math.abs(before.y - after.y) < 1e-6, 'anchor drift');
  }
  n++;
}
console.log(`coords: ${n} randomized zoom/pan round-trips OK (max err < 1e-6 px)`);
