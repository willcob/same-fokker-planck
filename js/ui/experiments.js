// Step-size sweep (final distance to the exact target).

import { prep, box, linear, logScale, drawAxes, clipTo, showTip, hideTip, fmtNum, centerText } from './plot.js';

const STEPS_LIST = [4, 8, 16, 32, 64, 128, 256, 512, 1024];

function yDomain(vals, floor, isTV) {
  let lo = Infinity, hi = 0;
  for (const v of vals) if (Number.isFinite(v) && v > 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  lo = Math.min(lo, floor);
  hi = Math.max(hi, floor);
  if (!Number.isFinite(lo)) return [1e-3, 1];
  const top = 10 ** Math.ceil(Math.log10(hi * 1.2));
  return [10 ** Math.floor(Math.log10(lo * 0.8)), isTV ? Math.min(top, 1.1) : top];
}

function drawFloor(ctx, th, B, sy, floor) {
  const y = sy(floor);
  ctx.save();
  ctx.strokeStyle = th.muted; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(B.x0, y); ctx.lineTo(B.x1, y); ctx.stroke();
  ctx.font = th.font; ctx.fillStyle = th.muted; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  ctx.fillText('noise floor (N exact samples)', B.x0 + 6, y + 4);
  ctx.restore();
}

function polyline(ctx, xs, ys, sx, sy, color, markers = true) {
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.lineJoin = 'round';
  ctx.beginPath();
  let pen = false;
  xs.forEach((x, i) => {
    const v = ys[i];
    if (!Number.isFinite(v) || v <= 0) { pen = false; return; }
    if (pen) ctx.lineTo(sx(x), sy(v)); else { ctx.moveTo(sx(x), sy(v)); pen = true; }
  });
  ctx.stroke();
  if (markers) {
    ctx.fillStyle = color;
    xs.forEach((x, i) => {
      const v = ys[i];
      if (!Number.isFinite(v) || v <= 0) return;
      ctx.beginPath(); ctx.arc(sx(x), sy(v), 3.5, 0, 2 * Math.PI); ctx.fill();
    });
  }
}

/** C: { el, state(), lanes(), runner, theme(), configKey() } */
export function setupExperiments(C) {
  const el = C.el;
  const cvS = el.querySelector('#cv-steps');
  const btnS = el.querySelector('#run-steps');
  const stS = el.querySelector('#steps-status');
  const legS = el.querySelector('#steps-legend');
  let S = null; // {res, key, laneMeta}
  let geomS = null;

  const metric = () => (C.state().dim === 1 ? 'TV' : 'SW₁');
  const nExp = () => (C.state().dim === 1 ? 10000 : 5000);

  function base() {
    const s = C.state();
    return { dim: s.dim, comps: s.comps[s.dim], schedule: s.schedule, brk: s.brk, dir: s.dir, seed: s.seed };
  }

  // A new run cancels the previous one; the token keeps a cancelled run from touching the UI.
  let tokS = 0, wantS = '';

  function runSteps() {
    const lanes = C.lanes().filter((x) => x.lane.on);
    const job = { ...base(), N: nExp(), stepsList: STEPS_LIST, lanes: lanes.map((x) => ({ idx: x.idx, lane: x.lane, schedule: x.schedule, tStart: x.tStart })) };
    const key = C.configKey();
    const tok = ++tokS;
    wantS = key;
    btnS.disabled = true;
    stS.textContent = 'running… 0%';
    C.runner('steps').run('steps', job, (p) => { if (tok === tokS) stS.textContent = `running… ${Math.round(p * 100)}%`; })
      .then((res) => {
        if (tok !== tokS) return;
        S = { res, key, lanes: lanes.map((x) => ({ idx: x.idx, name: x.name, color: x.color, title: x.title, sub: x.sub })), metric: metric(), N: job.N };
        stS.textContent = `N = ${job.N.toLocaleString()} particles per run`;
        render();
      })
      .catch((e) => { if (!e.cancelled && tok === tokS) { stS.textContent = 'failed'; console.error(e); } })
      .finally(() => { if (tok === tokS) { btnS.disabled = false; wantS = ''; } });
  }

  btnS.addEventListener('click', runSteps);

  /** Start a sweep unless its result (or a run) for the current settings already exists. */
  function ensure(kind) {
    if (kind === 'steps') {
      const key = C.configKey();
      if ((S && S.key === key) || wantS === key) return;
      S = null;
      runSteps();
    }
    render();
  }

  function renderSteps(th) {
    const { ctx, w, h } = prep(cvS);
    const B = box(w, h, { l: 56, r: 16, t: 14, b: 42 });
    if (!S) {
      const sx = logScale(STEPS_LIST[0], STEPS_LIST.at(-1), B.x0, B.x1), sy = logScale(1e-2, 1, B.y1, B.y0);
      drawAxes(ctx, th, B, sx, sy, { xLabel: 'number of steps', yLabel: 'final distance', xTickValues: STEPS_LIST, xFmt: String });
      centerText(ctx, th, B, wantS ? 'Running the step sweep…' : 'Press “Run step sweep”', 'one run per lane and step count');
      legS.innerHTML = '';
      geomS = null;
      return;
    }
    const { res } = S;
    const all = res.rows.flatMap((r) => r.values);
    const [y0, y1] = yDomain(all, res.floor, S.metric === 'TV');
    const sx = logScale(STEPS_LIST[0], STEPS_LIST.at(-1), B.x0, B.x1), sy = logScale(y0, y1, B.y1, B.y0);
    drawAxes(ctx, th, B, sx, sy, { xLabel: 'number of steps (log)', yLabel: `final ${S.metric} (log)`, xTickValues: res.stepsList, xFmt: String, grid: 'both' });
    clipTo(ctx, B);
    drawFloor(ctx, th, B, sy, res.floor);
    for (const row of res.rows) {
      const meta = S.lanes.find((x) => x.idx === row.idx);
      polyline(ctx, res.stepsList, row.values, sx, sy, meta.color);
    }
    ctx.restore();
    legS.innerHTML = S.lanes.filter((m) => res.rows.some((r) => r.idx === m.idx))
      .map((m) => `<span class="key"><span class="sw" style="background:${m.color}"></span>${m.name} · ${m.title}, ${m.sub}</span>`).join('');
    geomS = { B, sx, sy };
    el.querySelector('#steps-stale').hidden = S.key === C.configKey();
  }

  function hover(cv, getGeom, tipFn) {
    cv.addEventListener('pointermove', (e) => {
      const g = getGeom();
      if (!g) return;
      const r = cv.getBoundingClientRect();
      const px = e.clientX - r.left;
      if (px < g.B.x0 || px > g.B.x1) { hideTip(); return; }
      const html = tipFn(g.sx.inv(px));
      if (html) showTip(html, e.clientX, e.clientY); else hideTip();
    });
    cv.addEventListener('pointerleave', hideTip);
  }

  hover(cvS, () => geomS, (x) => {
    const xs = S.res.stepsList;
    let i = 0;
    xs.forEach((v, j) => { if (Math.abs(Math.log(v / x)) < Math.abs(Math.log(xs[i] / x))) i = j; });
    const rows = S.res.rows.map((row) => {
      const m = S.lanes.find((l) => l.idx === row.idx);
      return `<div class="tip-row"><span class="sw" style="background:${m.color}"></span>${m.name}<b>${fmtNum(row.values[i])}</b></div>`;
    });
    return `<div class="tip-head">${xs[i]} steps · final ${S.metric}</div>${rows.join('')}<div class="tip-row muted">noise floor<b>${fmtNum(S.res.floor)}</b></div>`;
  });

  function render() {
    const th = C.theme();
    renderSteps(th);
  }

  return { render, ensure };
}
