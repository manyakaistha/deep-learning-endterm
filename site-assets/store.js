/* Per-browser progress. Nothing leaves the device. */
(() => {
  const KEY = 'dl-endterm.v1';
  let mem = null;
  const blank = () => ({ q: {}, lessons: {}, quiz: null, history: [], settings: null });
  function read() { if (mem) return mem; try { mem = Object.assign(blank(), JSON.parse(localStorage.getItem(KEY)) || {}); } catch { mem = blank(); } return mem; }
  function write() { try { localStorage.setItem(KEY, JSON.stringify(mem)); } catch { /* private window: keep in memory */ } }
  window.Store = {
    get: read, save: write,
    record(id, ok) { const s = read(), r = s.q[id] || (s.q[id] = { n: 0, ok: 0 }); r.n++; if (ok) r.ok++; r.last = ok ? 1 : 0; r.t = Date.now(); write(); },
    lesson(id, done) { const s = read(); if (done) s.lessons[id] = Date.now(); else delete s.lessons[id]; write(); },
    reset() { mem = blank(); try { localStorage.removeItem(KEY); } catch { } }
  };
})();
