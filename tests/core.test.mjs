// node --test tests/   : grading and paper-building rules, against the real question bank
import test from 'node:test'; import assert from 'node:assert/strict'; import fs from 'node:fs'; import { createRequire } from 'node:module';
const C = createRequire(import.meta.url)('../site-assets/core.js'), B = JSON.parse(fs.readFileSync('data/bank.json', 'utf8'));
test('every official answer scores full marks, and a wrong one scores zero', () => {
  for (const q of B.questions) {
    const right = q.t === 'num' ? String(q.a.v ?? (q.a.lo + q.a.hi) / 2) : q.a.L; assert.equal(C.grade(q, right).s, q.m, q.id);
    const wrong = q.t === 'num' ? String(q.a.hi + 1e6) : q.o.map(o => o[0]).filter(l => !q.a.L.includes(l)).slice(0, 1);
    if (wrong.length && !(q.alt?.L && q.alt.L.join() === [].concat(wrong).join())) assert.equal(C.grade(q, wrong).s, 0, q.id);
    if (q.alt) assert.equal(C.grade(q, q.alt.L || String((q.alt.lo + q.alt.hi) / 2)).s, q.m, 'alt ' + q.id);
  }
});
test('number entry', () => { for (const [s, v] of [['0.25', .25], ['1/4', .25], ['-.5', -.5], ['\u22120.1', -.1], ['1,048,576', 1048576], ['1e3', 1000], [' 7 ', 7]]) assert.equal(C.number(s), v); for (const s of ['', 'abc', '1/0', '2..3']) assert.ok(Number.isNaN(C.number(s)), s); });
test('part marks only for MSQ with no wrong option', () => { const q = { t: 'msq', m: 3, a: { L: ['A', 'B', 'C'] } }; assert.equal(C.grade(q, ['A', 'B'], true).s, 2); assert.equal(C.grade(q, ['A', 'B'], false).s, 0); assert.equal(C.grade(q, ['A', 'D'], true).s, 0); });
test('mock papers: marks, no repeated family, whole groups, close to the real mix', () => {
  const us = C.units(B.questions.filter(q => !q.x && +q.p.slice(0, 4) >= 2024 && q.p !== B.held)).filter(u => !u.qs.some(q => q.alt)); const off = [];
  for (let i = 0; i < 25; i++) {
    const p = C.pick(us, { marks: 50, topics: B.blueprint.topics, types: B.blueprint.types, seed: 's' + i }), m = p.reduce((s, u) => s + u.marks, 0), f = p.flatMap(u => u.fams);
    assert.ok(m >= 47 && m <= 50, 'marks ' + m); assert.equal(new Set(f).size, f.length); off.push(C.dist(C.share(p, 'tops'), B.blueprint.topics) / 2);
  }
  const avg = off.reduce((a, b) => a + b) / off.length; assert.ok(avg < .2, 'topic mix off by ' + avg); console.log('average share of marks in the wrong topic:', avg.toFixed(3));
});
test('bank is complete', () => { for (const q of B.questions) { assert.ok(q.s && q.sol && q.fam && q.top, q.id); if (q.g) assert.ok(B.groups[q.g]?.s, q.id); if (q.o) for (const [l] of q.o) assert.ok(q.w8[l], q.id + l); for (const f of [q.f, q.g && B.groups[q.g].f]) if (f) assert.ok(fs.existsSync('site-assets/' + f.replace('assets/', '')), f); } });
