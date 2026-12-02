// Write a layered 8-bit RGB PSD from full-canvas part PNGs.
// Usage: node write-psd.mjs <manifest.json>
// Manifest (layers listed TOP -> BOTTOM, like the Photoshop layer panel):
// { "width": W, "height": H, "output": "path.psd", "baseDir": "project root",
//   "layers": [ {"name": "Hair_Front", "png": "workspace/.../hair_front.part.png", "hidden": false, "locked": false},
//               {"name": "Eyes", "group": true, "children": [ ... ]} ] }
import fs from 'node:fs';
import path from 'node:path';
import { PNG } from 'pngjs';
import { writePsdBuffer } from 'ag-psd';

const manifestPath = process.argv[2];
const m = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
const base = m.baseDir ? path.resolve(path.dirname(manifestPath), m.baseDir) : path.dirname(manifestPath);
const W = m.width, H = m.height;
const composite = new Float32Array(W * H * 4); // premultiplied accumulation (bottom -> top)

function loadCropped(rel) {
  const png = PNG.sync.read(fs.readFileSync(path.resolve(base, rel)));
  if (png.width !== W || png.height !== H) throw new Error(`${rel}: ${png.width}x${png.height} != canvas ${W}x${H}`);
  const d = png.data;
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (d[(y * W + x) * 4 + 3]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return { empty: true, full: d };
  const w = x1 - x0 + 1, h = y1 - y0 + 1;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) out.set(d.subarray(((y0 + y) * W + x0) * 4, ((y0 + y) * W + x0 + w) * 4), y * w * 4);
  return { left: x0, top: y0, right: x0 + w, bottom: y0 + h, imageData: { width: w, height: h, data: out }, full: d };
}

function blend(full, opacity = 1) {
  for (let i = 0; i < W * H; i++) {
    const a = full[i * 4 + 3] / 255 * opacity;
    if (!a) continue;
    for (let c = 0; c < 3; c++) composite[i * 4 + c] = full[i * 4 + c] * a + composite[i * 4 + c] * (1 - a);
    composite[i * 4 + 3] = a + composite[i * 4 + 3] * (1 - a);
  }
}

let count = 0;
// ag-psd children are BOTTOM -> TOP, manifest is TOP -> BOTTOM: reverse.
function build(nodes, parentHidden = false) {
  return [...nodes].reverse().map((n) => {
    const hidden = !!n.hidden;
    if (n.group) {
      return { name: n.name, opened: n.opened ?? true, hidden, children: build(n.children, parentHidden || hidden) };
    }
    const l = loadCropped(n.png);
    count++;
    if (!hidden && !parentHidden) blend(l.full, n.opacity ?? 1);
    const layer = { name: n.name, hidden, opacity: n.opacity ?? 1, blendMode: 'normal' };
    if (n.locked) layer.protected = { transparency: true, composite: true, position: true };
    if (l.empty) return { ...layer, left: 0, top: 0, right: 0, bottom: 0 };
    return { ...layer, left: l.left, top: l.top, right: l.right, bottom: l.bottom, imageData: l.imageData };
  });
}

const children = build(m.layers);
const comp = new Uint8ClampedArray(W * H * 4);
for (let i = 0; i < W * H; i++) {
  const a = composite[i * 4 + 3];
  for (let c = 0; c < 3; c++) comp[i * 4 + c] = a ? Math.round(composite[i * 4 + c] / a) : 0;
  comp[i * 4 + 3] = Math.round(a * 255);
}
const psd = { width: W, height: H, channels: 4, bitsPerChannel: 8, colorMode: 3 /* RGB */, children,
  imageData: { width: W, height: H, data: comp } };
const buf = writePsdBuffer(psd, { generateThumbnail: false, noBackground: true });
const out = path.resolve(base, m.output);
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, buf);
console.log(JSON.stringify({ output: out, bytes: buf.length, layers: count }));
