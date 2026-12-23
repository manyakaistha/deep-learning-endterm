/* One question, rendered. Used by the quiz, the review and the past-paper browser. */
(() => {
  const R = window.DLRender, B = window.BANK, T = Object.fromEntries(B.topics.map(t => [t.id, t]));
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const KIND = { mcq: 'One answer', msq: 'One or more answers', num: 'Number' }, P = Object.fromEntries(B.papers.map(p => [p.id, p]));
  const fmt = n => String(Math.round(n * 100) / 100);
  const fig = (src, alt) => src ? `<figure><div class="paperfig"><img src="${esc(src)}" alt="${esc(alt)}" loading="lazy"></div></figure>` : '';
  const accepted = a => a.lo === a.hi ? fmt4(a.lo) : `${fmt4(a.lo)} to ${fmt4(a.hi)}`; const fmt4 = n => String(+n.toFixed(5));
  const raw = q => { const g = q.g && B.groups[q.g]; return (g ? g.s + '\n\n' : '') + q.s + (q.o ? '\n' + q.o.map(o => o[0] + '. ' + o[1]).join('\n') : ''); };
  window.QCard = {
    esc, fmt, T, P, accepted, KIND,
    shared(gid) { const g = B.groups[gid]; return `<div class="shared"><div class="stem md">${R.block(g.s)}</div>${fig(g.f, g.fa)}</div>`; },
    /* o: {label, answer, reveal, partial, ask, name} */
    html(q, o) {
      const g = o.reveal ? Core.grade(q, o.answer, o.partial) : null, a = o.answer, L = q.a.L || [];
      let body = '';
      if (q.t === 'num') body = `<div class="numin"><label class="sr" for="n-${q.id}">Your answer</label><input id="n-${q.id}" type="text" inputmode="text" autocomplete="off" placeholder="Your answer, e.g. 0.25 or 1/4" value="${esc(a ?? '')}" data-num="${q.id}" ${o.reveal ? 'disabled' : ''}></div>`;
      else body = `<div class="opts ${o.reveal ? 'locked' : ''}" role="group" aria-label="Options">` + q.o.map(([l, t]) => {
        const on = (a || []).includes(l), key = L.includes(l), ours = q.alt?.L ? q.alt.L.includes(l) : key, right = key || ours;
        const tag = key && ours ? 'Correct' + (on ? ', and you chose it.' : '.') : key ? 'Official key only.' : ours ? 'Our working only.' : on ? 'You chose this.' : '';
        const why = right ? (q.w8?.[l] || '').replace(/^(Right|Correct|True|Wrong|Incorrect|False)\b[.,]?\s*/, '').replace(/^[a-z]/, c => c.toUpperCase()) : q.w8?.[l] || '';
        const cls = !o.reveal ? '' : right ? (key && ours ? ' right' : ' right split') : on ? ' wrong' : '';
        return `<label class="opt${cls}"><input type="${q.t === 'mcq' ? 'radio' : 'checkbox'}" name="o-${q.id}" value="${l}" data-opt="${q.id}" ${on ? 'checked' : ''} ${o.reveal ? 'disabled' : ''}><span class="L">${l}</span><span class="T">${R.inline(t)}</span>${o.reveal ? `<span class="why">${tag ? `<span class="tag">${tag} </span>` : ''}${R.inline(why)}</span>` : ''}</label>`;
      }).join('') + '</div>';
      const v = g && o.answer !== undefined && o.answer !== null || (g && o.graded) ? { right: ['ok', 'Correct'], partial: ['ok', 'Partly correct'], wrong: ['no', 'Not correct'], skipped: ['no', 'Not answered'] }[g.st] : null;
      const sol = o.reveal ? `<div class="sol">${v ? `<p class="verdict ${v[0]}">${v[1]}, ${fmt(g.s)} of ${fmt(q.m)}</p>` : ''}${q.t === 'num' ? `<p><b>Accepted answer:</b> <span class="num">${accepted(q.a)}${q.alt && q.alt.lo !== undefined ? ' (official), or ' + accepted(q.alt) : ''}</span></p>` : ''}${q.flag ? `<div class="note trap"><b>About this answer key</b><p>${R.inline(q.flag)}</p></div>` : ''}<div class="md">${R.block(q.sol)}</div><div class="row"><button type="button" class="ask-btn" data-ask="${q.id}">Ask AI</button><a href="learn-${q.top}.html">Read the ${esc(T[q.top].name.toLowerCase().replace(/rnn/g, 'RNN').replace(/lstm/g, 'LSTM').replace(/cnn/g, 'CNN').replace(/transformers/g, 'Transformers'))} lesson</a></div></div>` : '';
      return `<div class="q" id="q-${q.id}"><div class="q-head"><b>${esc(o.label)}</b><span>${fmt(q.m)} ${q.m === 1 ? 'mark' : 'marks'}</span><span>${KIND[q.t]}</span><span class="sp"></span><span>${esc(P[q.p].label)}, Q${q.n}</span></div><div class="stem md">${R.block(q.s)}</div>${fig(q.f, q.fa)}${body}${sol}${o.actions || ''}</div>`;
    },
    ask(id, mine) {
      const q = B.byId[id]; AskAI.open({ title: `${T[q.top].name}: past-paper question (${P[q.p].label}, Q${q.n})`, text: raw(q) + '\n\nOfficial answer: ' + (q.t === 'num' ? accepted(q.a) : q.a.L.join(', ')) + (q.flag ? '\nNote on the key: ' + q.flag : '') + (mine !== undefined && mine !== null && mine !== '' ? '\nMy answer: ' + (Array.isArray(mine) ? mine.join(', ') : mine) : '') + '\n\nWorked solution:\n' + q.sol });
    }
  };
})();
