/* Ask AI, ported from the LLM-Notes site. Client only: builds a prompt and opens the provider you choose. No API calls. */
(() => {
  'use strict';
  const providers = {
    chatgpt: { name: 'ChatGPT', url: p => 'https://chatgpt.com/?q=' + encodeURIComponent(p), note: 'ChatGPT may send the prompt as soon as it opens.' },
    claude: { name: 'Claude', url: p => 'https://claude.ai/new?q=' + encodeURIComponent(p), note: 'Opens a prefilled chat. You may need to sign in.' },
    grok: { name: 'Grok', url: p => 'https://grok.com/?q=' + encodeURIComponent(p) + '&autoSubmit=false', note: 'Shows the prefilled message for you to send.' },
    copy: { name: 'Copy only', note: 'Copies the prompt so you can paste it anywhere.' }
  };
  const KEY = 'dl-endterm.ask-ai.v1';
  let pref = null; try { const v = JSON.parse(localStorage.getItem(KEY)); if (v && Object.hasOwn(providers, v.provider)) pref = v.provider; } catch { }
  const dialog = document.createElement('dialog'); dialog.className = 'ask'; dialog.setAttribute('aria-labelledby', 'ask-title');
  dialog.innerHTML = `<form method="dialog"><button class="quiet" aria-label="Close">Close</button></form>
    <h2 id="ask-title">Ask AI</h2><p class="ask-topic"></p>
    <fieldset><legend>What do you need?</legend><div class="chips ask-kind">
      <label><input type="radio" name="ask-kind" value="simple" checked><span>Explain it simply</span></label>
      <label><input type="radio" name="ask-kind" value="steps"><span>Go step by step</span></label>
      <label><input type="radio" name="ask-kind" value="test"><span>Test me on it</span></label></div></fieldset>
    <label for="ask-extra">What is confusing you? <span class="dim">Optional</span></label><input id="ask-extra" type="text" autocomplete="off">
    <fieldset><legend>Open in</legend><div class="chips ask-provider">${Object.entries(providers).map(([k, p]) => `<label><input type="radio" name="ask-provider" value="${k}"><span>${p.name}</span></label>`).join('')}</div></fieldset>
    <p class="dim ask-note"></p>
    <details><summary>See or edit the prompt</summary><label for="ask-prompt" class="sr">Prompt</label><textarea id="ask-prompt" rows="9" spellcheck="false"></textarea></details>
    <div class="row"><button type="button" class="primary ask-go">Open</button><button type="button" class="ask-copy">Copy prompt</button></div><p class="ask-status" role="status"></p>`;
  document.body.append(dialog);
  const $ = s => dialog.querySelector(s), area = $('textarea'), status = $('.ask-status');
  let ctx = null, edited = false;
  const KIND = {
    simple: 'Explain this like I am 15. Start with the idea in plain words and one everyday analogy, then connect it to the technical meaning. Define every symbol. Finish with a small example using different numbers.',
    steps: 'Work through this one step at a time. For each step say what you are doing, why it is allowed, and show the arithmetic. Then name the most common mistake.',
    test: 'Do not explain yet. Ask me three short exam-style questions on this, one at a time, and wait for my answer each time. Correct me, then move on.'
  };
  function build() {
    const kind = $('[name=ask-kind]:checked').value, extra = $('#ask-extra').value.trim(), text = (ctx.text || '').slice(0, 5000);
    return `You are a patient tutor. I am preparing for the end-term exam of an undergraduate Deep Learning course (optimisers, backpropagation, CNNs, word embeddings, RNNs, LSTMs, attention and Transformers). I know basic Python and school maths, nothing more.

${KIND[kind]}
${extra ? '\nWhat confuses me: ' + extra + '\n' : ''}
If anything in the material looks wrong or ambiguous, say so instead of guessing.

Topic: ${ctx.title}
<material>
${text || 'No excerpt. Teach the named topic and its prerequisites.'}${(ctx.text || '').length > text.length ? '\n[shortened]' : ''}
</material>`;
  }
  function refresh() { if (!edited) area.value = build(); const id = $('[name=ask-provider]:checked')?.value, p = providers[id]; $('.ask-note').textContent = p ? p.note : 'Pick where to ask. Your choice is remembered in this browser.'; $('.ask-go').disabled = !p; $('.ask-go').textContent = !p ? 'Open' : id === 'copy' ? 'Copy prompt' : 'Open ' + p.name; $('.ask-copy').hidden = id === 'copy'; }
  async function copy() { try { await navigator.clipboard.writeText(area.value); status.textContent = 'Copied. Paste it into any AI chat.'; } catch { dialog.querySelector('details').open = true; area.focus(); area.select(); status.textContent = 'Copying is blocked here. The prompt is selected, so press Ctrl or Cmd and C.'; } }
  function go() {
    const id = $('[name=ask-provider]:checked')?.value; if (!id) return; pref = id; try { localStorage.setItem(KEY, JSON.stringify({ provider: id })); } catch { }
    if (id === 'copy') return copy(); const url = providers[id].url(area.value);
    if (url.length > 7500) { copy(); status.textContent = 'This prompt is too long for a link, so it was copied instead. Paste it into ' + providers[id].name + '.'; return; }
    window.open(url, '_blank', 'noopener,noreferrer'); dialog.close();
  }
  dialog.addEventListener('input', e => { if (e.target === area) { edited = true; return; } if (e.target.name === 'ask-kind' || e.target.id === 'ask-extra') edited = false; refresh(); });
  $('.ask-go').onclick = go; $('.ask-copy').onclick = copy;
  dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close(); });
  /* Rendered KaTeX back to its TeX source, so the prompt stays readable. */
  function plain(nodes) {
    const box = document.createElement('div'); for (const n of nodes) box.append(n.cloneNode(true), '\n');
    box.querySelectorAll('.katex-display').forEach(k => { const t = k.querySelector('annotation')?.textContent; if (t) k.replaceWith('\n$$' + t + '$$\n'); });
    box.querySelectorAll('.katex').forEach(k => { const t = k.querySelector('annotation')?.textContent; if (t) k.replaceWith('$' + t + '$'); });
    box.querySelectorAll('button,input,select,script,style,svg,.widget,.ask-btn').forEach(e => e.remove());
    box.querySelectorAll('p,li,tr,h2,h3,h4,div').forEach(e => e.append('\n')); return box.textContent.replace(/[ \t]+/g, ' ').replace(/\n\s*\n+/g, '\n').trim();
  }
  const headingText = el => { if (!el) return ''; const c = el.cloneNode(true); c.querySelectorAll('.katex').forEach(k => { const t = k.querySelector('annotation')?.textContent; if (t) k.replaceWith('$' + t + '$'); }); return c.textContent.replace(/\s+/g, ' ').trim(); };
  window.AskAI = {
    open(c) { ctx = c; edited = false; status.textContent = ''; $('.ask-topic').textContent = c.title; $('#ask-extra').value = ''; $('details').open = false; if (pref) { const r = $(`[name=ask-provider][value=${pref}]`); if (r) r.checked = true; } refresh(); dialog.showModal(); },
    plain
  };
  /* Lesson pages: a button on every section heading, plus one for selected text. */
  const article = document.querySelector('article[data-ask]'); if (!article) return;
  const page = headingText(article.querySelector('h1')) || document.title;
  article.querySelectorAll('h2').forEach(h => {
    const title = headingText(h), b = document.createElement('button'); b.type = 'button'; b.className = 'ask-btn'; b.textContent = 'Ask AI'; b.setAttribute('aria-label', 'Ask AI about ' + title);
    const wrap = document.createElement('div'); wrap.className = 'h2row'; h.replaceWith(wrap); wrap.append(h, b);
    b.onclick = () => { const nodes = []; for (let n = wrap.nextElementSibling; n && !n.classList.contains('h2row'); n = n.nextElementSibling) nodes.push(n); AskAI.open({ title: page + ': ' + title, text: plain(nodes) }); };
  });
  const pop = document.createElement('button'); pop.type = 'button'; pop.className = 'ask-pop primary'; pop.textContent = 'Ask AI about this'; pop.hidden = true; document.body.append(pop); let picked = '';
  document.addEventListener('selectionchange', () => {
    const s = getSelection(); if (!s || s.isCollapsed || !s.rangeCount || !article.contains(s.getRangeAt(0).commonAncestorContainer) || dialog.open) { pop.hidden = true; return; }
    const d = document.createElement('div'); d.append(s.getRangeAt(0).cloneContents()); picked = plain([d]); if (picked.length < 3) { pop.hidden = true; return; }
    const r = s.getRangeAt(0).getBoundingClientRect(); pop.style.top = Math.min(innerHeight - 60, r.bottom + 10) + 'px'; pop.style.left = Math.max(12, Math.min(innerWidth - 190, r.left)) + 'px'; pop.hidden = false;
  });
  pop.addEventListener('pointerdown', e => e.preventDefault());
  pop.onclick = () => { pop.hidden = true; AskAI.open({ title: page + ' (selected text)', text: picked }); };
})();
