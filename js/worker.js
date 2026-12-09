// Simulation worker: runs one job and posts the typed arrays back (transferred, not copied).

import { runLane, runCoupling, runStepSweep } from './core/simulate.js';

const JOBS = { lane: runLane, coupling: runCoupling, steps: runStepSweep };

function transferables(obj, out = new Set()) {
  if (!obj || typeof obj !== 'object') return out;
  if (ArrayBuffer.isView(obj)) { out.add(obj.buffer); return out; }
  for (const v of Object.values(obj)) transferables(v, out);
  return out;
}

self.onmessage = (e) => {
  const { kind, job } = e.data;
  try {
    let last = 0;
    const progress = (p) => {
      const now = performance.now();
      if (now - last > 120 || p >= 1) { last = now; self.postMessage({ type: 'progress', p }); }
    };
    const result = JOBS[kind](job, progress);
    self.postMessage({ type: 'done', result }, [...transferables(result)]);
  } catch (err) {
    self.postMessage({ type: 'error', message: String((err && err.stack) || err) });
  }
};
