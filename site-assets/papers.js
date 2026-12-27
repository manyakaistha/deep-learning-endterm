/* Past-paper browser: filter, open, reveal. Solutions render only when opened. */
(() => {
  const B = window.BANK, R = window.DLRender, { esc, T, P } = QCard, S = Store.get();
  const f = document.getElementById('pf'), list = document.getElementById('list'), count = document.getElementById('count');
  const u = new URLSearchParams(location.search);
  if (u.get('topic')) f.topic.value = u.get('topic');
  if (u.get('paper')) f.paper.value = u.get('paper');

  /* Search-only plain text: keeps LaTeX symbol names (eta, alpha, beta, ...) so searching by name works. */
  const plain = s => String(s ?? '')
    .replace(/\\(?:begin|end)\{[^}]*\}/g, ' ')
    .replace(/\\(?:left|right|quad|qquad|cdot|times|textstyle|displaystyle|mathrm|mathbf|boldsymbol|operatorname|text)\b/g, ' ')
    .replace(/\\([a-zA-Z]+)/g, ' $1 ')
    .replace(/\$\$?|[{}*&\\`]/g, ' ')
    .replace(/\s+/g, ' ').trim();

  const DROP = '\uE003', ESC_DLR = '\uE002';
  const BLOCK_ENV = /\\begin\{(?:[pbvBV]?matrix|array|cases|align\*?|aligned|gather\*?|split|tabular|equation\*?)\}/;
  const mathVis = tex => Math.max(1, tex.replace(/\\[a-zA-Z]+/g, 'x').replace(/[{}^_\s\\]/g, '').length);
  const flatMath = tex => tex.replace(/\s*\n\s*/g, ' ').replace(/\\dfrac\b/g, '\\frac').replace(/\\displaystyle\b/g, '').trim();
  const isComplexMath = tex => BLOCK_ENV.test(tex) || tex.includes('\\\\') || tex.length > 90 || (tex.match(/,/g) || []).length >= 5;

  /* Strip code fences and markdown tables, marking where they stood so titles end with "…" instead of fragments. */
  function stripBlocks(src) {
    let s = String(src ?? '').replace(/\r\n?/g, '\n');
    s = s.replace(/```[\s\S]*?(?:```|$)/g, `\n${DROP}\n`);
    s = s.replace(/(?:^|\n)([ \t]*\|[^\n]*\|[ \t]*(?:\n[ \t]*\|[^\n]*\|[ \t]*)+)/g, `\n${DROP}\n`);
    s = s.replace(/(?:^|\n)([^\n]*\|[^\n]*\n[ \t]*\|?[-:\s|]+\|[-:\s|]*\|?(?:\n[^\n]*\|[^\n]*)*)/g, `\n${DROP}\n`);
    return s.replace(/\\\$/g, ESC_DLR);
  }

  /* Tokenize without ever cutting inside $...$, $$...$$, a code span, or **bold**. */
  function tokenize(s, inBold = false) {
    const toks = [];
    let i = 0;
    const pushText = chunk => {
      const cleaned = chunk.replace(/\n[ \t]*(?:>|#{1,6}\s+|[-*+]\s+)/g, ' ').replace(/^[ \t]*(?:>|#{1,6}\s+|[-*+]\s+)/, '').replace(/\s+/g, ' ');
      if (!cleaned) return;
      for (const part of cleaned.split(/( )/)) {
        if (!part) continue;
        if (part === ' ') toks.push({ type: 'sp', raw: ' ', vis: 1 });
        else toks.push({ type: 'word', raw: part, vis: part.length });
      }
    };
    let textStart = 0;
    const flush = end => { if (end > textStart) pushText(s.slice(textStart, end)); };
    while (i < s.length) {
      const ch = s[i];
      if (ch === DROP) {
        flush(i); toks.push({ type: 'drop', raw: '', vis: 0 }); i++; textStart = i; continue;
      }
      if (ch === '`') {
        let n = 1; while (s[i + n] === '`') n++;
        const tick = '`'.repeat(n), end = s.indexOf(tick, i + n);
        if (end !== -1 && !s.slice(i + n, end).includes(DROP)) {
          flush(i);
          const raw = s.slice(i, end + n).replace(/\s*\n\s*/g, ' ');
          toks.push({ type: 'code', raw, vis: Math.max(1, end - i - n) });
          i = end + n; textStart = i; continue;
        }
        i += n; continue;
      }
      if (ch === '$' && s[i + 1] === '$') {
        const end = s.indexOf('$$', i + 2);
        if (end !== -1) {
          flush(i);
          const tex = flatMath(s.slice(i + 2, end));
          if (!tex || isComplexMath(tex)) toks.push({ type: 'drop', raw: '', vis: 0 });
          else toks.push({ type: 'math', raw: `$${tex}$`, vis: mathVis(tex) });
          i = end + 2; textStart = i; continue;
        }
      }
      if (ch === '$') {
        const end = s.indexOf('$', i + 1);
        if (end !== -1) {
          flush(i);
          const tex = flatMath(s.slice(i + 1, end));
          if (!tex || isComplexMath(tex)) toks.push({ type: 'drop', raw: '', vis: 0 });
          else toks.push({ type: 'math', raw: `$${tex}$`, vis: mathVis(tex) });
          i = end + 1; textStart = i; continue;
        }
      }
      if (!inBold && ch === '*' && s[i + 1] === '*') {
        const end = s.indexOf('**', i + 2);
        if (end !== -1 && end > i + 2) {
          flush(i);
          const inner = s.slice(i + 2, end);
          const sub = tokenize(inner, true);
          if (sub.some(t => t.type === 'drop')) toks.push({ type: 'drop', raw: '', vis: 0 });
          else toks.push({ type: 'bold', raw: `**${sub.map(t => t.raw).join('').trim()}**`, vis: sub.reduce((a, t) => a + t.vis, 0) });
          i = end + 2; textStart = i; continue;
        }
      }
      i++;
    }
    flush(s.length);
    // Glue leading punctuation like "." or "," or ")" onto the preceding math/code/bold token so we never break before punctuation.
    const glued = [];
    for (const t of toks) {
      const prev = glued[glued.length - 1];
      if (prev && prev.type !== 'sp' && prev.type !== 'drop' && t.type === 'word' && /^[.,;:!?)\]]+$/.test(t.raw)) {
        glued[glued.length - 1] = { type: prev.type, raw: prev.raw + t.raw, vis: prev.vis + t.vis };
      } else {
        glued.push(t);
      }
    }
    return glued;
  }

  function shortenTitle(src, limit) {
    const toks = tokenize(stripBlocks(src));
    const out = [];
    let vis = 0, truncated = false, hasContent = false;
    for (const t of toks) {
      if (t.type === 'drop') {
        truncated = true;
        if (hasContent) break;
        continue;
      }
      if (t.type === 'sp') {
        if (hasContent && out[out.length - 1]?.type !== 'sp') { out.push(t); vis += t.vis; }
        continue;
      }
      if (hasContent && vis + t.vis > limit) { truncated = true; break; }
      out.push(t); vis += t.vis; hasContent = true;
    }
    while (out.length && out[out.length - 1].type === 'sp') out.pop();
    let res = out.map(t => t.raw).join('').replace(new RegExp(ESC_DLR, 'g'), '\\$').trim();
    if (truncated) {
      res = res.replace(/[,;:\-–—\s]+$/, '');
      if (!res.endsWith('…')) res += '…';
    }
    return { src: res, vis, truncated };
  }

  const titleCache = new Map();
  function titleHtml(q) {
    let html = titleCache.get(q.id);
    if (html !== undefined) return html;
    const main = shortenTitle(q.s, 165);
    let src = main.src;
    if (main.vis < 60 && q.g && B.groups[q.g]) {
      const grp = shortenTitle(B.groups[q.g].s, 100);
      if (grp.src) src = `${main.src} (${grp.src})`;
    }
    html = R.inline(src);
    titleCache.set(q.id, html);
    return html;
  }

  const hay = new Map(B.questions.map(q => [q.id, (plain((q.g ? B.groups[q.g].s + ' ' : '') + q.s) + ' ' + q.tags.join(' ')).toLowerCase()]));
  function draw() {
    const v = Object.fromEntries(new FormData(f)), words = v.find.toLowerCase().replace(/\\/g, '').split(/\s+/).filter(Boolean);
    const qs = B.questions.filter(q => (!v.topic || q.top === v.topic) && (!v.paper || q.p === v.paper) && (!v.type || q.t === v.type) && words.every(w => hay.get(q.id).includes(w)));
    count.textContent = `${qs.length} ${qs.length === 1 ? 'question' : 'questions'}, ${QCard.fmt(qs.reduce((s, q) => s + q.m, 0))} marks`;
    list.innerHTML = qs.length ? qs.map(q => { const r = S.q[q.id]; return `<details class="item" data-id="${q.id}"><summary><span class="ttl">${titleHtml(q)}</span><small class="num">${QCard.fmt(q.m)}m</small><small>${esc(P[q.p].label)}, Q${q.n} &nbsp; ${esc(T[q.top].name)}${r ? ` &nbsp; <span style="color:var(--${r.last ? 'good' : 'bad'})">${r.last ? 'Right last time' : 'Wrong last time'}</span>` : ''}</small></summary><div class="in"></div></details>`; }).join('') : '<p class="empty">No questions match these filters. Clear the search or pick another topic.</p>';
  }
  list.addEventListener('toggle', e => { const d = e.target; if (!d.open || !d.dataset?.id) return; const q = B.byId[d.dataset.id], box = d.querySelector('.in'); if (!box.innerHTML) show(q, box, false); }, true);
  function show(q, box, rev) { box.innerHTML = (q.g ? QCard.shared(q.g) : '') + QCard.html(q, { label: 'Q' + q.n, reveal: rev, actions: rev ? '' : `<button type="button" data-rev="${q.id}">Show answer</button>` }); }
  list.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.rev) show(B.byId[b.dataset.rev], b.closest('.in'), true); if (b.dataset.ask) QCard.ask(b.dataset.ask); });
  f.addEventListener('input', draw); f.addEventListener('submit', e => e.preventDefault()); draw();
})();
