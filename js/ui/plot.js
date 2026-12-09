// Minimal canvas plotting helpers: HiDPI canvases, linear/log scales, nice ticks, axes, tooltip.

export function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    page: v('--page'), surface: v('--surface'), ink: v('--ink'), ink2: v('--ink-2'), muted: v('--muted'),
    grid: v('--grid'), axis: v('--axis'), heat0: v('--heat-0'), heat1: v('--heat-1'),
    exactFill: v('--exact-fill'), exactLine: v('--exact-line'), floor: v('--floor'), broken: v('--broken'),
    series: [v('--s1'), v('--s2'), v('--s3'), v('--s4'), v('--s5'), v('--s6')],
    ordinal: [v('--o1'), v('--o2'), v('--o3'), v('--o4'), v('--o5'), v('--o6')],
    font: '11px system-ui, -apple-system, "Segoe UI", sans-serif',
    fontBold: '600 11px system-ui, -apple-system, "Segoe UI", sans-serif',
  };
}

export function hexToRgb(hex) {
  const h = hex.replace('#', '');
  const f = h.length === 3 ? h.split('').map((c) => c + c).join('') : h;
  return [parseInt(f.slice(0, 2), 16), parseInt(f.slice(2, 4), 16), parseInt(f.slice(4, 6), 16)];
}

export function alpha(hex, a) {
  if (!hex.startsWith('#')) return hex;
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
}

/** Size the backing store to the CSS box × devicePixelRatio and return a cleared context. */
export function prep(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const W = Math.max(1, Math.round(w * dpr)), H = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

export function box(w, h, m = {}) {
  const l = m.l ?? 44, r = m.r ?? 10, t = m.t ?? 10, b = m.b ?? 30;
  return { x0: l, y0: t, x1: w - r, y1: h - b, w: Math.max(1, w - l - r), h: Math.max(1, h - t - b) };
}

export function linear(d0, d1, r0, r1) {
  const k = (r1 - r0) / (d1 - d0 || 1);
  const f = (v) => r0 + (v - d0) * k;
  f.inv = (p) => d0 + (p - r0) / k;
  f.domain = [d0, d1];
  f.log = false;
  return f;
}

export function logScale(d0, d1, r0, r1) {
  const l0 = Math.log10(d0), l1 = Math.log10(d1);
  const k = (r1 - r0) / (l1 - l0 || 1);
  const f = (v) => r0 + (Math.log10(Math.max(v, 1e-300)) - l0) * k;
  f.inv = (p) => 10 ** (l0 + (p - r0) / k);
  f.domain = [d0, d1];
  f.log = true;
  return f;
}

export function niceStep(span, n) {
  const raw = span / Math.max(n, 1);
  const p = 10 ** Math.floor(Math.log10(raw));
  const e = raw / p;
  return (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * p;
}

export function niceTicks(a, b, n = 5) {
  const lo = Math.min(a, b), hi = Math.max(a, b);
  const step = niceStep(hi - lo, n);
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  out.step = step;
  return out;
}

export function logTicks(a, b) {
  const out = [];
  for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++)
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= a * 0.999 && v <= b * 1.001) out.push(v);
    }
  return out;
}

export function fmtTick(v, step) {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return v.toExponential(0).replace('e', 'e');
  const dec = step ? Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) : a < 0.01 ? 3 : a < 1 ? 2 : 1;
  return v.toFixed(Math.min(dec, 4));
}

/**
 * Axes with recessive grid. o: {xTicks, yTicks, xLabel, yLabel, grid: 'y'|'x'|'both'|'none',
 * xFmt, yFmt, xTickValues, yTickValues}
 */
export function drawAxes(ctx, th, B, sx, sy, o = {}) {
  ctx.save();
  ctx.font = th.font;
  ctx.lineWidth = 1;
  const xt = o.xTickValues || (sx.log ? logTicks(...sx.domain.slice().sort((a, b) => a - b)) : niceTicks(sx.domain[0], sx.domain[1], o.xTicks ?? 5));
  const yt = o.yTickValues || (sy.log ? logTicks(...sy.domain.slice().sort((a, b) => a - b)) : niceTicks(sy.domain[0], sy.domain[1], o.yTicks ?? 4));
  const grid = o.grid ?? 'y';
  ctx.strokeStyle = th.grid;
  if (grid === 'y' || grid === 'both')
    for (const v of yt) {
      const y = Math.round(sy(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(B.x0, y); ctx.lineTo(B.x1, y); ctx.stroke();
    }
  if (grid === 'x' || grid === 'both')
    for (const v of xt) {
      const x = Math.round(sx(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, B.y0); ctx.lineTo(x, B.y1); ctx.stroke();
    }
  ctx.strokeStyle = th.axis;
  ctx.beginPath(); ctx.moveTo(B.x0, B.y1 + 0.5); ctx.lineTo(B.x1, B.y1 + 0.5); ctx.stroke();
  ctx.fillStyle = th.muted;
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const xf = o.xFmt || ((v) => fmtTick(v, xt.step));
  for (const v of xt) {
    const x = sx(v);
    if (x < B.x0 - 1 || x > B.x1 + 1) continue;
    ctx.fillText(xf(v), x, B.y1 + 5);
  }
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const yf = o.yFmt || ((v) => fmtTick(v, yt.step));
  for (const v of yt) {
    const y = sy(v);
    if (y < B.y0 - 1 || y > B.y1 + 1) continue;
    ctx.fillText(yf(v), B.x0 - 6, y);
  }
  if (o.xLabel) {
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillStyle = th.ink2;
    ctx.fillText(o.xLabel, (B.x0 + B.x1) / 2, B.y1 + 30);
  }
  if (o.yLabel) {
    ctx.save();
    ctx.translate(B.x0 - (o.yLabelOffset ?? 34), (B.y0 + B.y1) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = th.ink2;
    ctx.fillText(o.yLabel, 0, 0);
    ctx.restore();
  }
  ctx.restore();
}

export function clipTo(ctx, B) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(B.x0, B.y0, B.w, B.h);
  ctx.clip();
}

export function vline(ctx, x, B, color, dash = null, width = 1) {
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = width;
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, B.y0); ctx.lineTo(Math.round(x) + 0.5, B.y1); ctx.stroke();
  ctx.restore();
}

export function centerText(ctx, th, B, text, sub) {
  // each part is word-wrapped to the box width, and the block is centered in the box
  const F1 = '13px system-ui, sans-serif', L1 = 17, L2 = 15, maxW = Math.max(40, B.w - 16);
  ctx.save();
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  const wrap = (s, font) => {
    ctx.font = font;
    const out = [];
    let line = '';
    for (const w of String(s).split(/\s+/)) {
      const t = line ? `${line} ${w}` : w;
      if (line && ctx.measureText(t).width > maxW) { out.push(line); line = w; } else line = t;
    }
    if (line) out.push(line);
    return out;
  };
  const a = wrap(text, F1), b = sub ? wrap(sub, th.font) : [];
  const cx = (B.x0 + B.x1) / 2;
  let y = (B.y0 + B.y1) / 2 - (a.length * L1 + (b.length ? 4 + b.length * L2 : 0)) / 2;
  ctx.font = F1; ctx.fillStyle = th.ink2;
  for (const s of a) { ctx.fillText(s, cx, y + L1 / 2); y += L1; }
  if (b.length) {
    y += 4; ctx.font = th.font; ctx.fillStyle = th.muted;
    for (const s of b) { ctx.fillText(s, cx, y + L2 / 2); y += L2; }
  }
  ctx.restore();
}

/** Gray-ramp image of a scalar field given row-major values in [0, 1]. */
export function rampImage(values, nx, ny, th, gamma = 0.85) {
  const c = document.createElement('canvas');
  c.width = nx; c.height = ny;
  const g = c.getContext('2d');
  const img = g.createImageData(nx, ny);
  const a = hexToRgb(th.heat0), b = hexToRgb(th.heat1);
  for (let i = 0; i < nx * ny; i++) {
    const v = Math.pow(Math.min(Math.max(values[i], 0), 1), gamma);
    img.data[4 * i] = a[0] + (b[0] - a[0]) * v;
    img.data[4 * i + 1] = a[1] + (b[1] - a[1]) * v;
    img.data[4 * i + 2] = a[2] + (b[2] - a[2]) * v;
    img.data[4 * i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  return c;
}

// ---------------------------------------------------------------- tooltip

let tipEl = null;
export function showTip(html, clientX, clientY) {
  tipEl = tipEl || document.getElementById('tooltip');
  if (!tipEl) return;
  tipEl.innerHTML = html;
  tipEl.hidden = false;
  const r = tipEl.getBoundingClientRect();
  let x = clientX + 14, y = clientY + 14;
  if (x + r.width > window.innerWidth - 8) x = clientX - r.width - 14;
  if (y + r.height > window.innerHeight - 8) y = clientY - r.height - 14;
  tipEl.style.transform = `translate(${Math.max(8, x)}px, ${Math.max(8, y)}px)`;
}
export function hideTip() {
  tipEl = tipEl || document.getElementById('tooltip');
  if (tipEl) tipEl.hidden = true;
}

export function fmtNum(v, digits = 3) {
  if (!Number.isFinite(v)) return '—';
  if (v !== 0 && Math.abs(v) < 10 ** -digits) return v.toExponential(1);
  return v.toFixed(digits);
}
