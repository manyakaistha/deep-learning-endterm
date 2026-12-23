/* Pure logic: selection, grading. No DOM, so Node tests can load it. */
(function (root, f) { if (typeof module === 'object' && module.exports) module.exports = f(); else root.Core = f(); })(typeof self !== 'undefined' ? self : this, function () {
  function rng(seed) { let h = 2166136261; for (const c of String(seed)) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return () => { h += 0x6D2B79F5; let t = h; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function shuffle(a, r) { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  /* A unit is one standalone question or one whole comprehension group. Units are never split. */
  function units(qs) {
    const m = new Map();
    for (const q of qs) { const k = q.g || q.id; if (!m.has(k)) m.set(k, { k, g: q.g || null, qs: [], marks: 0, paper: q.p, w: q.w, x: q.x }); const u = m.get(k); u.qs.push(q); u.marks += q.m; }
    return [...m.values()].map(u => ({ ...u, fams: [...new Set(u.qs.map(q => q.fam))], tops: u.qs.reduce((o, q) => (o[q.top] = (o[q.top] || 0) + q.m, o), {}), types: u.qs.reduce((o, q) => (o[q.t] = (o[q.t] || 0) + q.m, o), {}) }));
  }
  const share = (us, key) => { const o = {}; let n = 0; for (const u of us) for (const k in u[key]) { o[k] = (o[k] || 0) + u[key][k]; n += u[key][k]; } for (const k in o) o[k] /= n || 1; return o; };
  const dist = (a, b) => { let d = 0; for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) d += Math.abs((a[k] || 0) - (b[k] || 0)); return d; };
  /* Build a paper: many weighted random fills, keep the one closest to the target marks, topic mix and type mix. */
  function pick(pool, { marks, topics, types, seed, tries = 260, balance = true }) {
    const r = rng(seed); let best = null, bestS = Infinity;
    for (let t = 0; t < tries; t++) {
      const order = pool.map(u => [Math.pow(r(), 1 / (balance ? u.w || 1 : 1)), u]).sort((a, b) => b[0] - a[0]).map(x => x[1]);
      const got = [], fams = new Set(), tt = {}; let sum = 0;
      for (const u of order) {
        if (sum + u.marks > marks + (marks < 15 ? 1 : 0)) continue; if (u.fams.some(f => fams.has(f))) continue;
        if (balance && topics) { let over = false; for (const k in u.tops) if ((tt[k] || 0) + u.tops[k] > (topics[k] || 0) * marks + 3.5) over = true; if (over) continue; }
        got.push(u); u.fams.forEach(f => fams.add(f)); sum += u.marks; for (const k in u.tops) tt[k] = (tt[k] || 0) + u.tops[k]; if (sum >= marks) break;
      }
      const s = Math.abs(marks - sum) * 0.6 + (balance && topics ? dist(share(got, 'tops'), topics) * 6 : 0) + (balance && types ? dist(share(got, 'types'), types) * 3 : 0);
      if (got.length && s < bestS) { best = got; bestS = s; }
    }
    return shuffle(best || [], r);
  }
  function number(s) { s = String(s ?? '').trim().replace(/[,\s]/g, '').replace(/\u2212/g, '-'); const N = '[+-]?(?:\\d+\\.?\\d*|\\.\\d+)(?:e[+-]?\\d+)?'; if (new RegExp(`^${N}$`, 'i').test(s)) return Number(s); const m = s.match(new RegExp(`^(${N})/(${N})$`, 'i')); return m && Number(m[2]) !== 0 ? Number(m[1]) / Number(m[2]) : NaN; }
  const answered = (q, a) => q.t === 'num' ? String(a ?? '').trim() !== '' : Array.isArray(a) && a.length > 0;
  function grade(q, a, partial) {
    if (q.alt && answered(q, a)) { const x = mark({ ...q, a: q.alt }, a, false); if (x.st === 'right') return x; } // disputed key: the derived answer also counts
    return mark(q, a, partial);
  }
  function mark(q, a, partial) {
    if (!answered(q, a)) return { s: 0, st: 'skipped' };
    if (q.t === 'num') { const v = number(a), e = 1e-9 + Math.abs(q.a.hi) * 1e-9; const ok = Number.isFinite(v) && v >= q.a.lo - e && v <= q.a.hi + e; return { s: ok ? q.m : 0, st: ok ? 'right' : 'wrong' }; }
    const K = q.a.L, hit = a.filter(x => K.includes(x)).length, bad = a.length - hit;
    if (!bad && hit === K.length) return { s: q.m, st: 'right' };
    if (partial && q.t === 'msq' && !bad && hit) return { s: Math.round(q.m * hit / K.length * 100) / 100, st: 'partial' };
    return { s: 0, st: 'wrong' };
  }
  return { rng, shuffle, units, share, dist, pick, number, answered, grade };
});
