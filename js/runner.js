// One background worker per job slot. Starting a new job cancels the running one
// (the worker is terminated: simulations are tight synchronous loops).

export class Runner {
  constructor() {
    this.worker = null;
    this.cur = null;
  }

  run(kind, job, onProgress) {
    if (this.cur) {
      this.worker.terminate();
      this.worker = null;
      this.cur.reject({ cancelled: true });
      this.cur = null;
    }
    if (!this.worker) this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const w = this.worker;
    return new Promise((resolve, reject) => {
      const cur = { resolve, reject };
      this.cur = cur;
      w.onmessage = (e) => {
        if (this.cur !== cur) return;
        const m = e.data;
        if (m.type === 'progress') { if (onProgress) onProgress(m.p); return; }
        this.cur = null;
        if (m.type === 'done') resolve(m.result);
        else reject(new Error(m.message));
      };
      w.onerror = (e) => {
        if (this.cur !== cur) return;
        this.cur = null;
        reject(new Error(e.message || 'worker error'));
      };
      w.postMessage({ kind, job });
    });
  }

  cancel() {
    if (!this.cur) return;
    this.worker.terminate();
    this.worker = null;
    this.cur.reject({ cancelled: true });
    this.cur = null;
  }

  get busy() {
    return !!this.cur;
  }
}
