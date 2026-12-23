/* Past-paper browser: filter, open, reveal. Solutions render only when opened. */
(() => {
  const B = window.BANK, { esc, T, P, KIND } = QCard, S = Store.get(), f = document.getElementById('pf'), list = document.getElementById('list'), count = document.getElementById('count');
  const plain = s => s.replace(/\$\$?|\\(?:begin|end)\{\w+\}|\\[a-zA-Z]+|[{}*&]/g, ' ').replace(/\s+/g, ' ').trim(), u = new URLSearchParams(location.search);
  if (u.get('topic')) f.topic.value = u.get('topic'); if (u.get('paper')) f.paper.value = u.get('paper');
  const hay = new Map(B.questions.map(q => [q.id, (plain((q.g ? B.groups[q.g].s + ' ' : '') + q.s) + ' ' + q.tags.join(' ')).toLowerCase()]));
  function draw() {
    const v = Object.fromEntries(new FormData(f)), words = v.find.toLowerCase().split(/\s+/).filter(Boolean);
    const qs = B.questions.filter(q => (!v.topic || q.top === v.topic) && (!v.paper || q.p === v.paper) && (!v.type || q.t === v.type) && words.every(w => hay.get(q.id).includes(w)));
    count.textContent = `${qs.length} ${qs.length === 1 ? 'question' : 'questions'}, ${QCard.fmt(qs.reduce((s, q) => s + q.m, 0))} marks`;
    list.innerHTML = qs.length ? qs.map(q => { const r = S.q[q.id], t = plain(q.s); return `<details class="item" data-id="${q.id}"><summary><span class="ttl">${esc(t.length < 60 && q.g ? t + ' (' + plain(B.groups[q.g].s).slice(0, 110) + '…)' : t.slice(0, 190))}</span><small class="num">${QCard.fmt(q.m)}m</small><small>${esc(P[q.p].label)}, Q${q.n} &nbsp; ${esc(T[q.top].name)}${r ? ` &nbsp; <span style="color:var(--${r.last ? 'good' : 'bad'})">${r.last ? 'Right last time' : 'Wrong last time'}</span>` : ''}</small></summary><div class="in"></div></details>`; }).join('') : '<p class="empty">No questions match these filters. Clear the search or pick another topic.</p>';
  }
  list.addEventListener('toggle', e => { const d = e.target; if (!d.open || !d.dataset?.id) return; const q = B.byId[d.dataset.id], box = d.querySelector('.in'); if (!box.innerHTML) show(q, box, false); }, true);
  function show(q, box, rev) { box.innerHTML = (q.g ? QCard.shared(q.g) : '') + QCard.html(q, { label: 'Q' + q.n, reveal: rev, actions: rev ? '' : `<button type="button" data-rev="${q.id}">Show answer</button>` }); }
  list.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.rev) show(B.byId[b.dataset.rev], b.closest('.in'), true); if (b.dataset.ask) QCard.ask(b.dataset.ask); });
  f.addEventListener('input', draw); f.addEventListener('submit', e => e.preventDefault()); draw();
})();
