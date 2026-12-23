(() => {
  'use strict';
  const B = window.BANK, app = document.getElementById('app'), { esc, fmt, T, P } = QCard, S = Store.get(), byId = B.byId;
  const years = [...new Set(B.papers.filter(p => p.exam === 'End term').map(p => p.year))].sort((a, b) => b - a);
  const defaults = { mode: 'sim', topics: B.topics.map(t => t.id), marks: 50, types: ['mcq', 'msq', 'num'], since: String(Math.max(2024, years.at(-1))), seen: 'any', feedback: 'end', timer: 60, partial: false, supp: false, shuffle: false, paper: B.papers[0].id };
  let C = { ...defaults, ...(S.settings || {}) }, tick = null, draft = null;
  const q0 = new URLSearchParams(location.search);
  if (q0.get('topic') && T[q0.get('topic')]) C = { ...C, mode: 'topic', topics: [q0.get('topic')], marks: 15, feedback: 'each', timer: 0, since: '2022', seen: 'any', types: ['mcq', 'msq', 'num'] };
  if (q0.get('paper') && P[q0.get('paper')]) C = { ...C, mode: 'paper', paper: q0.get('paper') };
  if (q0.get('mode') === 'sim') C = { ...C, ...preset('sim') };
  function preset(m) { return { sim: { mode: 'sim', topics: B.topics.map(t => t.id), marks: 50, types: ['mcq', 'msq', 'num'], since: '2024', seen: 'any', feedback: 'end', timer: 60 }, topic: { mode: 'topic', topics: [B.topics[0].id], marks: 15, types: ['mcq', 'msq', 'num'], since: '2022', seen: 'any', feedback: 'each', timer: 0 }, paper: { mode: 'paper', feedback: 'end', timer: 60 }, fix: { mode: 'fix', topics: B.topics.map(t => t.id), marks: 20, types: ['mcq', 'msq', 'num'], since: '2022', seen: 'wrong', feedback: 'each', timer: 0 } }[m]; }
  const wrongIds = () => Object.entries(S.q).filter(([, r]) => r.last === 0).map(([id]) => id).filter(id => byId[id]);
  function pool() {
    let qs = B.questions;
    if (C.mode === 'paper') return Core.units(qs.filter(q => q.p === C.paper));
    const held = B.held && !qs.some(q => q.p === B.held && S.q[q.id]); // the newest paper stays unseen until the reader sits it
    const us = Core.units(qs.filter(q => (C.supp || !q.x) && P[q.p].year >= +C.since && !(held && q.p === B.held)));
    return us.filter(u => !u.qs.some(q => q.alt) && u.qs.some(q => C.topics.includes(q.top)) && u.qs.filter(q => C.topics.includes(q.top)).length * 2 >= u.qs.length && u.qs.some(q => C.types.includes(q.t)) && (u.qs.length > 1 ? u.qs.filter(q => C.types.includes(q.t)).length * 2 >= u.qs.length : true)
      && (C.seen === 'any' || (C.seen === 'new' ? u.qs.some(q => !S.q[q.id]) : u.qs.some(q => S.q[q.id]?.last === 0))));
  }
  function make() {
    const us = pool(); if (C.mode === 'paper') return us;
    let tp = null; if (C.mode === 'sim') { tp = {}; let n = 0; for (const t of C.topics) { tp[t] = B.blueprint.topics[t] || 0; n += tp[t]; } for (const t in tp) tp[t] /= n || 1; }
    else { tp = {}; C.topics.forEach(t => tp[t] = 1 / C.topics.length); }
    return Core.pick(us, { marks: C.marks, topics: tp, types: C.mode === 'sim' && C.types.length === 3 ? B.blueprint.types : null, seed: Date.now() + '' + Math.random(), balance: C.mode === 'sim' || C.topics.length > 1 });
  }
  const chip = (name, v, label, type = 'radio', on = C[name] === v, dis = false) => `<label><input type="${type}" name="${name}" value="${v}" ${on ? 'checked' : ''} ${dis ? 'disabled' : ''}><span>${label}</span></label>`;
  function mix(us) { const sh = Core.share(us, 'tops'); return '<div class="mix">' + B.topics.filter(t => sh[t.id]).sort((a, b) => sh[b.id] - sh[a.id]).map(t => `<div><span>${esc(t.name)}</span><span class="dim num">${Math.round(sh[t.id] * 100)}%</span><span class="bar"><i class="${t.tier}" style="width:${sh[t.id] * 100}%"></i></span></div>`).join('') + '</div>'; }
  function builder() {
    stop(); const nw = wrongIds().length, M = C.mode;
    const open = S.quiz && !S.quiz.done;
    app.innerHTML = `<h1>Practice</h1><p class="lead">Every question here is from a real paper, with the official answer key and a worked solution.</p>
    ${open ? `<div class="note key"><b>You have a quiz in progress</b><div class="row"><button class="primary" data-act="resume">Continue it</button><span class="soft">Starting a new one replaces it.</span></div></div>` : ''}
    <div class="modes" role="radiogroup" aria-label="Kind of practice">
      ${[['sim', 'Mock end term', '50 marks, mixed like the 2025 and 2026 papers.'], ['topic', 'One topic', 'Drill a topic with the answer after each question.'], ['paper', 'A real paper', 'Sit one past end term exactly as it was set.'], ['fix', 'Fix my mistakes', nw ? `${nw} ${nw === 1 ? 'question' : 'questions'} you last got wrong.` : 'Nothing here yet. Wrong answers collect here.']].map(([v, b, s]) => `<label class="mode"><input type="radio" name="mode" value="${v}" ${M === v ? 'checked' : ''} ${v === 'fix' && !nw ? 'disabled' : ''}><div><b>${b}</b><small>${s}</small></div></label>`).join('')}</div>
    <div class="builder"><form id="f">
      ${M === 'paper' ? `<fieldset><label class="lab" for="paper">Paper</label><select id="paper" name="paper">${B.papers.filter(p => p.exam === 'End term').map(p => `<option value="${p.id}" ${p.id === C.paper ? 'selected' : ''}>${esc(p.label)}, ${p.marks} marks, ${p.count} questions</option>`).join('')}</select>${B.held ? `<p class="dim" style="margin:10px 0 0;font-size:15px">Save ${esc(P[B.held].label)} for last. None of its questions appear in the lessons, mocks or drills until you have sat it.</p>` : ''}</fieldset>` : `
      <fieldset><legend>Topics</legend><div class="chips" style="margin-bottom:8px"><button type="button" data-act="all">All</button><button type="button" data-act="must">Must know only</button><button type="button" data-act="none">Clear</button></div><div class="topicpick">${B.topics.map(t => `<label><input type="checkbox" name="topics" value="${t.id}" ${C.topics.includes(t.id) ? 'checked' : ''}><span>${esc(t.name)}</span><span class="tier ${t.tier}">${B.tiers[t.tier]}</span></label>`).join('')}</div></fieldset>
      <fieldset><legend>Length</legend><div class="chips">${[10, 15, 25, 50].map(n => chip('marks', n, n + ' marks')).join('')}</div></fieldset>
      <fieldset><legend>Question types</legend><div class="chips">${[['mcq', 'One answer'], ['msq', 'One or more'], ['num', 'Number']].map(([v, l]) => chip('types', v, l, 'checkbox', C.types.includes(v))).join('')}</div></fieldset>
      <fieldset><legend>Papers from</legend><div class="chips">${[['2026', '2026 only'], ['2025', '2025 on'], ['2024', '2024 on'], ['2022', 'All, 2022 on']].map(([v, l]) => chip('since', v, l)).join('')}</div></fieldset>
      <fieldset><legend>Which questions</legend><div class="chips">${chip('seen', 'any', 'Any')}${chip('seen', 'new', 'New to me')}${chip('seen', 'wrong', 'Last got wrong', 'radio', C.seen === 'wrong', !nw)}</div></fieldset>`}
      <fieldset><legend>Show answers</legend><div class="chips">${chip('feedback', 'each', 'After each question')}${chip('feedback', 'end', 'At the end')}</div></fieldset>
      <fieldset><legend>Timer</legend><div class="chips">${[[0, 'Off'], [15, '15 min'], [30, '30 min'], [60, '60 min'], [90, '90 min']].map(([v, l]) => chip('timer', v, l)).join('')}</div></fieldset>
      <fieldset><legend>Extra</legend><div class="topicpick"><label><input type="checkbox" name="partial" ${C.partial ? 'checked' : ''}><span>Give part marks when some, but no wrong, options are chosen</span><span></span></label>
      ${M !== 'paper' && B.papers.some(p => p.exam !== 'End term') ? `<label><input type="checkbox" name="supp" ${C.supp ? 'checked' : ''}><span>Add selected Quiz 1 and Quiz 2 questions on end-term topics</span><span></span></label>` : ''}</div></fieldset></form>
      <aside class="panel stick" id="pv" aria-live="polite"></aside></div>`;
    preview();
  }
  function preview() {
    const box = document.getElementById('pv'); if (!box) return; draft = make(); const n = draft.reduce((s, u) => s + u.qs.length, 0), m = draft.reduce((s, u) => s + u.marks, 0);
    box.innerHTML = n ? `<div class="score num">${fmt(m)} <small>marks</small></div><p class="soft" style="margin:8px 0 0">${n} questions${C.timer ? ', ' + C.timer + ' minutes' : ''}</p>${C.mode !== 'paper' && m < C.marks - 1 ? `<p class="dim" style="margin-top:10px">Only ${fmt(m)} marks fit these filters. Widen the papers or topics for more.</p>` : ''}${mix(draft)}<button type="button" class="primary" data-act="start" style="width:100%">Start</button>${C.mode === 'sim' ? '<p class="dim" style="margin:14px 0 0;font-size:15px">Topic and type shares follow the last eight end-term papers. A practice mix, not a prediction.</p>' : ''}` : '<p class="empty">No questions match. Pick at least one topic and type, or include older papers.</p>';
  }
  function start(us, opt = {}) {
    S.settings = { ...C }; S.quiz = { units: us.map(u => u.qs.map(q => q.id)), i: 0, a: {}, shown: {}, flag: {}, feedback: C.feedback, partial: C.partial, end: C.timer ? Date.now() + C.timer * 6e4 : 0, t0: Date.now(), done: false, title: C.mode === 'paper' ? P[C.paper].label : { sim: 'Mock end term', topic: 'Topic drill', fix: 'Mistakes' }[C.mode], ...opt }; Store.save(); history.replaceState(null, '', 'practice.html'); run();
  }
  const Z = () => S.quiz, ids = () => Z().units.flat(), num = id => ids().indexOf(id) + 1;
  function stop() { clearInterval(tick); tick = null; }
  const clock = () => { const s = Math.max(0, Math.round((Z().end - Date.now()) / 1000)); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); };
  function dots() { const z = Z(); return z.units.map((u, i) => { const ans = u.filter(id => Core.answered(byId[id], z.a[id])).length, rev = u.every(id => z.shown[id]) || z.done, ok = rev && u.every(id => Core.grade(byId[id], z.a[id], z.partial).st === 'right'), a = num(u[0]), b = num(u.at(-1)); return `<button type="button" data-go="${i}" class="${i === z.i && !z.done ? 'on ' : ''}${rev ? (ok ? 'ok ' : 'no ') : ans === u.length ? 'done ' : ''}${z.flag[i] ? 'flag' : ''}" aria-label="Question ${a}${b > a ? ' to ' + b : ''}${rev ? (ok ? ', correct' : ', not fully correct') : ans === u.length ? ', answered' : ', not answered'}${z.flag[i] ? ', marked for review' : ''}">${a}${b > a ? '–' + b : ''}</button>`; }).join(''); }
  function bar() { const z = Z(), n = ids().filter(id => Core.answered(byId[id], z.a[id])).length; return `<div class="row"><span><b>${esc(z.title)}</b> <span class="dim num" id="cnt">${n} of ${ids().length} answered</span></span><span class="row">${z.end ? `<span class="num" id="clk" role="timer">${clock()}</span>` : ''}<button type="button" data-act="finish">Finish</button></span></div><div class="dots">${dots()}</div>`; }
  function run() {
    stop(); const z = Z(), u = z.units[z.i], g = byId[u[0]].g;
    app.innerHTML = `<h1 class="sr">${esc(z.title)}</h1><div class="runbar">${bar()}</div>${g ? `<p class="dim" style="margin:20px 0 10px">Shared information for questions ${num(u[0])} to ${num(u.at(-1))}</p>` + QCard.shared(g) : ''}
    ${u.map(id => { const r = !!z.shown[id]; return QCard.html(byId[id], { label: 'Question ' + num(id), answer: z.a[id], reveal: r, graded: r, partial: z.partial, actions: z.feedback === 'each' && !r ? `<div class="row" style="margin-bottom:16px"><button type="button" data-check="${id}">Check answer</button><button type="button" class="quiet" data-check="${id}" data-skip="1">Show me</button></div>` : '' }); }).join('')}
    <div class="next"><button type="button" data-act="prev" ${z.i ? '' : 'disabled'}>Previous</button><label class="row soft"><input type="checkbox" id="flag" ${z.flag[z.i] ? 'checked' : ''}>Come back to this</label>${z.i < z.units.length - 1 ? '<button type="button" class="primary" data-act="next">Next</button>' : '<button type="button" class="primary" data-act="finish">Finish</button>'}</div><p id="sure" role="status"></p>`;
    if (z.end) tick = setInterval(() => { const c = document.getElementById('clk'); if (c) c.textContent = clock(); if (Date.now() >= z.end) finish(true); }, 500);
  }
  function finish(force) {
    const z = Z(), left = ids().filter(id => !Core.answered(byId[id], z.a[id]) && !z.shown[id]).length, sure = document.getElementById('sure');
    if (left && !force && sure && !sure.dataset.ok) { sure.dataset.ok = 1; sure.innerHTML = `<div class="note key" style="margin-top:20px"><b>${left} ${left === 1 ? 'question is' : 'questions are'} not answered</b><div class="row"><button type="button" class="primary" data-act="finish">Finish anyway</button><button type="button" data-act="gap">Go to the first one</button></div></div>`; sure.scrollIntoView({ block: 'nearest' }); return; }
    stop(); z.done = true; z.t1 = Math.min(Date.now(), z.end || Infinity); z.late = !!force;
    ids().forEach(id => { if (!z.shown[id]) { const g = Core.grade(byId[id], z.a[id], z.partial); if (g.st !== 'skipped') Store.record(id, g.st === 'right'); } });
    const got = ids().reduce((s, id) => s + (z.shown[id] === 2 ? 0 : Core.grade(byId[id], z.a[id], z.partial).s), 0), max = ids().reduce((s, id) => s + byId[id].m, 0);
    S.history.unshift({ t: Date.now(), title: z.title, got, max }); S.history = S.history.slice(0, 20); Store.save(); results(); scrollTo(0, 0);
  }
  function results() {
    stop(); const z = Z(), G = id => z.shown[id] === 2 ? { s: 0, st: 'skipped' } : Core.grade(byId[id], z.a[id], z.partial), all = ids(), got = all.reduce((s, id) => s + G(id).s, 0), max = all.reduce((s, id) => s + byId[id].m, 0), by = {};
    all.forEach(id => { const t = byId[id].top, o = by[t] || (by[t] = [0, 0]); o[0] += G(id).s; o[1] += byId[id].m; }); const rows = Object.entries(by).sort((a, b) => a[1][0] / a[1][1] - b[1][0] / b[1][1]), bad = all.filter(id => G(id).st !== 'right');
    app.innerHTML = `<h1>${z.late ? 'Time is up' : 'Your result'}</h1><p class="score num" style="margin-top:22px">${fmt(got)} <small>of ${fmt(max)}</small></p><p class="soft" style="margin-top:10px">${all.length - bad.length} of ${all.length} fully correct in ${Math.max(1, Math.round((z.t1 - z.t0) / 6e4))} min</p>
    <div class="row" style="margin:22px 0 34px">${bad.length ? `<button type="button" class="primary" data-act="retry">Retry what I missed (${bad.length})</button>` : ''}<button type="button" data-act="new">New quiz</button>${bad.length ? '<button type="button" data-act="coach">Ask AI about my mistakes</button>' : ''}</div>
    <h2>By topic, weakest first</h2><div class="mix" style="max-width:640px">${rows.map(([t, [a, b]]) => `<div><a href="learn-${t}.html">${esc(T[t].name)}</a><span class="num">${fmt(a)} of ${fmt(b)}</span><span class="bar"><i style="width:${a / b * 100}%"></i></span></div>`).join('')}</div>
    <h2 style="margin-top:44px">Every question</h2><div class="runbar"><div class="dots" style="margin:0">${dots()}</div></div>${z.units.map((u, i) => `<div id="u-${i}">${byId[u[0]].g ? '<div style="height:18px"></div>' + QCard.shared(byId[u[0]].g) : ''}${u.map(id => QCard.html(byId[id], { label: 'Question ' + num(id), answer: z.a[id], reveal: true, graded: true, partial: z.partial })).join('')}</div>`).join('')}`;
  }
  const act = {
    all() { C.topics = B.topics.map(t => t.id); builder(); }, none() { C.topics = []; builder(); }, must() { C.topics = B.topics.filter(t => t.tier === 'A').map(t => t.id); builder(); },
    start() { if (draft?.length) { start(draft); scrollTo(0, 0); } }, resume() { run(); }, next() { Z().i++; Store.save(); run(); scrollTo(0, 0); }, prev() { Z().i--; Store.save(); run(); scrollTo(0, 0); }, finish() { finish(); }, new() { S.quiz = null; Store.save(); builder(); scrollTo(0, 0); },
    gap() { const z = Z(); z.i = z.units.findIndex(u => u.some(id => !Core.answered(byId[id], z.a[id]) && !z.shown[id])); Store.save(); run(); scrollTo(0, 0); },
    retry() { const z = Z(), us = z.units.filter(u => u.some(id => z.shown[id] === 2 || Core.grade(byId[id], z.a[id], z.partial).st !== 'right')).map(u => ({ qs: u.map(id => byId[id]) })); start(us, { feedback: 'each', end: 0, title: 'Retry' }); scrollTo(0, 0); },
    coach() { const z = Z(), bad = ids().filter(id => z.shown[id] === 2 || Core.grade(byId[id], z.a[id], z.partial).st !== 'right').slice(0, 8); AskAI.open({ title: 'My mistakes in a ' + z.title.toLowerCase(), text: bad.map(id => { const q = byId[id]; return `[${T[q.top].name}] ${q.s}\nOfficial answer: ${q.t === 'num' ? QCard.accepted(q.a) : q.a.L.join(', ')}. Mine: ${Array.isArray(z.a[id]) ? z.a[id].join(', ') : z.a[id] || 'blank'}`; }).join('\n\n') }); }
  };
  app.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return; const d = b.dataset;
    if (d.act) act[d.act](); else if (d.ask) QCard.ask(d.ask, Z()?.a[d.ask]); else if (d.go !== undefined) { if (Z().done) document.getElementById('u-' + d.go).scrollIntoView(); else { Z().i = +d.go; Store.save(); run(); scrollTo(0, 0); } }
    else if (d.check) { const z = Z(), id = d.check; if (!d.skip && !Core.answered(byId[id], z.a[id])) { b.closest('.q').querySelector('input')?.focus(); return; } if (d.skip) delete z.a[id]; z.shown[id] = d.skip ? 2 : 1; Store.record(id, !d.skip && Core.grade(byId[id], z.a[id], z.partial).st === 'right'); run(); document.getElementById('q-' + id)?.querySelector('.sol')?.scrollIntoView({ block: 'nearest' }); }
  });
  const refresh = () => { const r = app.querySelector('.runbar'); if (r) r.innerHTML = bar(); };
  app.addEventListener('input', e => { const t = e.target; if (t.dataset.num) { Z().a[t.dataset.num] = t.value; Store.save(); refresh(); } });
  app.addEventListener('change', e => {
    const t = e.target; if (t.dataset.opt) { const id = t.dataset.opt; Z().a[id] = [...app.querySelectorAll(`[data-opt="${id}"]:checked`)].map(x => x.value); Store.save(); refresh(); return; }
    if (t.id === 'flag') { Z().flag[Z().i] = t.checked; Store.save(); refresh(); return; }
    if (t.name === 'mode') { C = { ...C, ...preset(t.value) }; builder(); app.querySelector(`[name=mode][value=${t.value}]`).focus(); return; }
    if (['topics', 'types'].includes(t.name)) C[t.name] = [...app.querySelectorAll(`[name=${t.name}]:checked`)].map(x => x.value); else if (['marks', 'timer'].includes(t.name)) C[t.name] = +t.value; else if (['partial', 'supp'].includes(t.name)) C[t.name] = t.checked; else if (t.name) C[t.name] = t.value; else return; preview();
  });
  app.addEventListener('submit', e => e.preventDefault());
  addEventListener('keydown', e => { if (!Z() || Z().done || !app.querySelector('.next') || e.target.matches('input,textarea,select') || document.querySelector('dialog[open]')) return; if (e.key === 'ArrowRight' && Z().i < Z().units.length - 1) act.next(); if (e.key === 'ArrowLeft' && Z().i) act.prev(); });
  if (Z()?.units.flat().some(id => !byId[id])) { S.quiz = null; Store.save(); }
  if (Z()?.done && !location.search) results(); else builder();
})();
