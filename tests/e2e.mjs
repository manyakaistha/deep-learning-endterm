// node tests/e2e.mjs [local|BASE_URL] [scenario]   scenarios: mock drill paper pages cards ask phone math
// Drives the installed Google Chrome. Any console error or failed request fails the run.
import { chromium } from 'playwright-core'; import assert from 'node:assert/strict'; import fs from 'node:fs';
import http from 'node:http'; import path from 'node:path';
let [, , base = 'local', only] = process.argv;
if (base === 'local') { /* serve _site from this process, so scenarios can run side by side */
  const T = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.webp': 'image/webp', '.woff2': 'font/woff2' };
  const srv = http.createServer((q, r) => { let u = decodeURIComponent(new URL(q.url, 'http://x').pathname); if (u === '/') u = '/index.html'; fs.readFile(path.join('_site', path.normalize(u)), (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': T[path.extname(u)] || 'application/octet-stream' }); r.end(e ? 'missing' : d); }); });
  await new Promise(k => srv.listen(0, '127.0.0.1', k)); base = `http://127.0.0.1:${srv.address().port}/`;
}
const shots = '.work/shots/'; fs.mkdirSync(shots, { recursive: true });
const b = await chromium.launch({ channel: 'chrome' });
let last;
async function fresh(size = { width: 1280, height: 850 }) { const c = await b.newContext({ viewport: size }), p = await c.newPage(); p.errs = []; last = p; p.on('console', m => m.type() === 'error' && p.errs.push(m.text())); p.on('pageerror', e => p.errs.push(String(e))); p.on('response', r => r.status() >= 400 && p.errs.push(r.status() + ' ' + r.url())); return p; }
const go = (p, u) => p.goto(new URL(u, base).href, { waitUntil: 'load' });
/* answer every visible question; pickRight(q) decides if it is answered correctly */
async function answer(p, right, clean = true) {
  for (const id of await p.$$eval('.q', x => x.map(e => e.id.slice(2)))) {
    const q = await p.evaluate(i => BANK.byId[i], id), ok = right(q); if (clean) { assert.ok(!q.alt, 'disputed key served: ' + id); assert.ok(q.p !== await p.evaluate(() => BANK.held), 'held paper served: ' + id); }
    if (q.t === 'num') await p.fill(`#n-${id}`, String(ok ? q.a.v ?? (q.a.lo + q.a.hi) / 2 : q.a.hi + 999));
    else for (const l of ok ? q.a.L : q.o.map(o => o[0]).filter(l => !q.a.L.includes(l)).slice(0, 1)) await p.click(`#q-${id} label:has(input[value="${l}"])`);
  }
}
const S = {
  async mock(size) {
    const p = await fresh(size); await go(p, 'practice.html?mode=sim'); await p.screenshot({ path: `${shots}builder-${size?.width || 1280}.png` }); await p.click('[data-act=start]'); assert.ok(await p.textContent('#clk')); let k = 0, want = 0, max = 0, types = new Set(), grp = 0;
    for (;;) { await answer(p, q => { const ok = k++ % 3 !== 0; max += q.m; if (ok) want += q.m; types.add(q.t); if (q.g) grp++; return ok; }); if (k < 6) await p.screenshot({ path: `${shots}quiz-${size?.width || 1280}-${k}.png` }); if (!await p.$('[data-act=next]')) break; await p.click('[data-act=next]'); }
    assert.deepEqual([...types].sort(), ['mcq', 'msq', 'num']); assert.ok(grp > 1); await p.reload(); await p.click('[data-act=resume]'); await p.click('.runbar [data-act=finish]');
    const got = parseFloat(await p.textContent('.score')); assert.ok(Math.abs(got - want) < .02, `score ${got}, expected ${want}`); await p.screenshot({ path: `${shots}result-${size?.width || 1280}.png` });
    assert.equal(await p.$$eval('.katex-error', x => x.length), 0); await p.click('.ask-btn'); assert.ok((await p.inputValue('#ask-prompt')).includes('Official answer')); await p.keyboard.press('Escape');
    await p.click('[data-act=retry]'); await answer(p, () => true); for (const c of await p.$$('[data-check]:not([data-skip])')) { const x = await p.$('[data-check]:not([data-skip])'); if (x) await x.click(); } assert.ok(await p.$('.verdict.ok')); assert.ok(!await p.$('.verdict.no'));
    await go(p, 'practice.html'); assert.ok(!(await p.$eval('[name=mode][value=fix]', e => e.disabled))); return [p, `${k} questions, ${got} of ${max}`];
  },
  async drill() {
    const p = await fresh(); await go(p, 'practice.html?topic=embeddings'); await p.click('[data-act=start]'); const id = await p.$eval('.q', e => e.id.slice(2)); await answer(p, () => false); await p.click(`[data-check="${id}"]:not([data-skip])`); assert.ok(await p.$(`#q-${id} .verdict.no`)); await p.screenshot({ path: shots + 'drill.png', fullPage: true });
    await go(p, 'practice.html'); await p.click('label:has([name=mode][value=topic])'); for (const t of await p.$$eval('[name=topics]', x => x.map(e => e.value))) { await p.click('[data-act=none]'); await p.click(`label:has([name=topics][value=${t}])`); for (const m of [10, 25]) { await p.click(`label:has([name=marks][value="${m}"])`); assert.ok(await p.$('#pv [data-act=start]'), `${t} ${m}: nothing to practise`); } } await p.click('[data-act=none]'); assert.ok(await p.$('#pv .empty'));
    return [p, 'feedback, all topic drills'];
  },
  async paper() {
    const p = await fresh(); await go(p, 'practice.html'); await p.click('label:has([name=mode][value=paper])'); const n = await p.$$eval('#paper option', x => x.map(e => [e.value, e.textContent])); for (const [v, t] of n) { await p.selectOption('#paper', v); assert.equal(parseFloat(await p.textContent('#pv .score')), parseFloat(t.match(/, ([\d.]+) marks/)[1]), v); }
    await go(p, 'papers.html'); const tot = await p.$$eval('.item', x => x.length); assert.ok(tot > 300); for (const i of [0, 5, 11, 40]) { const d = (await p.$$('.item'))[i]; await d.$eval('summary', s => s.click()); await (await d.waitForSelector('[data-rev]')).click(); await d.waitForSelector('.sol'); }
    await p.selectOption('[name=topic]', 'cnn'); const c = await p.$$eval('.item', x => x.length); assert.ok(c > 5 && c < tot);
    assert.equal(await p.$$eval('.ttl .katex-error', x => x.length), 0, 'title katex-error');
    const t0 = await p.evaluate(() => performance.now()); await p.selectOption('[name=topic]', ''); const filterMs = await p.evaluate(t => performance.now() - t, t0);
    assert.ok(await p.$$eval('.ttl .katex', x => x.length) > 50, 'expected KaTeX in titles');
    await p.fill('[name=find]', 'eta'); const etaCount = await p.$$eval('.item', x => x.length); assert.ok(etaCount > 0, 'search for eta found nothing');
    await p.fill('[name=find]', 'zzzz'); assert.ok(await p.$('#list .empty')); return [p, `${n.length} papers, ${tot} questions listed, reset filter ${filterMs.toFixed(1)}ms, eta=${etaCount}`];
  },
  async pages(size) {
    const p = await fresh(size), w = size?.width || 1280; await go(p, 'index.html'); const links = [...new Set(await p.$$eval('.side a', a => a.map(x => x.getAttribute('href'))))]; let n = 0;
    for (const l of links) { await go(p, l); const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth); if (o > 1) assert.fail(`${l} scrolls sideways by ${o}px at ${w}: ` + await p.evaluate(() => { const bad = [...document.querySelectorAll('main *')].filter(e => e.getBoundingClientRect().right > innerWidth + 1); return bad.slice(0, 6).map(e => e.tagName + '.' + (e.className.baseVal ?? e.className) + ' ' + e.textContent.slice(0, 60)).join(' | '); })); assert.ok(await p.$('h1'), l); for (const d of await p.$$('details > summary.btn')) await d.click(); await p.waitForTimeout(150); assert.ok(await p.evaluate(() => [...document.images].filter(i => i.complete && !i.naturalWidth).length) === 0, l + ' broken image'); assert.equal(await p.evaluate(() => /\bNaN\b(?! *\))|undefined(?! at)/.test([...document.querySelectorAll('.widget, .q')].map(x => x.innerText).join(' '))), false, l + ' shows NaN'); for (const f of await p.$$('.widget input[type=number]')) { await f.fill('3'); } if (await p.$('.widget')) assert.ok(await p.$eval('.widget', x => x.innerText.length > 40), l); await p.screenshot({ path: `${shots}${l.replace('.html', '')}-${w}.png`, fullPage: true }); n++; }
    return [p, `${n} pages at ${w}px`];
  },
  async ask() { /* lesson button, selected text and mistakes; the link that would open is captured, not opened */
    const p = await fresh(); await p.addInitScript(() => { window.open = u => { window.__u = u; }; Object.defineProperty(navigator, 'clipboard', { value: { writeText: async t => { window.__c = t; } } }); });
    await go(p, 'learn-seq2seq.html'); await p.click('.h2row:nth-of-type(1) .ask-btn, .h2row .ask-btn'); assert.ok((await p.inputValue('#ask-prompt')).includes('<material>')); await p.click('label:has([name=ask-provider][value=claude])'); await p.click('.ask-go');
    const sent = await p.evaluate(() => window.__u || window.__c); assert.ok(sent && decodeURIComponent(sent.replace(/%(?![0-9A-F]{2})/g, '%25')).includes('Encoder-decoder')); await p.reload();
    await p.evaluate(() => { const r = document.createRange(); r.selectNodeContents(document.querySelector('article p')); getSelection().removeAllRanges(); getSelection().addRange(r); }); await p.click('.ask-pop'); assert.ok((await p.inputValue('#ask-prompt')).includes('selected text')); assert.ok(await p.$eval('[name=ask-provider][value=claude]', e => e.checked), 'choice remembered'); await p.keyboard.press('Escape');
    await go(p, 'practice.html?mode=sim'); await p.click('[data-act=start]'); for (;;) { await answer(p, () => false); if (!await p.$('[data-act=next]')) break; await p.click('[data-act=next]'); } await p.click('.runbar [data-act=finish]'); await p.click('[data-act=coach]'); const m = await p.inputValue('#ask-prompt'); assert.ok(m.includes('My mistakes') && m.includes('Mine: ')); await p.click('.ask-go'); await p.waitForTimeout(200); const long = await p.evaluate(() => window.__c); assert.ok(long ? long === m : (await p.evaluate(() => window.__u)).includes('claude.ai'));
    /* the held paper joins the pool once one of its questions has been attempted */
    await go(p, 'practice.html'); const n = async seen => { await p.evaluate(s => { const k = 'dl-endterm.v1', v = JSON.parse(localStorage.getItem(k)); const id = BANK.questions.find(q => q.p === BANK.held).id; if (s) v.q[id] = { n: 1, ok: 1, last: 1, t: 1 }; else delete v.q[id]; v.settings = null; v.quiz = null; localStorage.setItem(k, JSON.stringify(v)); }, seen); let hit = 0; await go(p, 'practice.html?mode=sim'); for (let i = 0; i < 8 && !hit; i++) { await go(p, 'practice.html?mode=sim'); await p.click('[data-act=start]'); hit = await p.evaluate(() => JSON.parse(localStorage.getItem('dl-endterm.v1')).quiz && JSON.stringify(JSON.parse(localStorage.getItem('dl-endterm.v1')).quiz).match(/\d{12,}/g).some(i => BANK.byId[i]?.p === BANK.held) ? 1 : 0); } return hit; };
    assert.equal(await n(false), 0, 'held paper leaked'); assert.equal(await n(true), 1, 'held paper never unlocks'); return [p, 'lesson, selection, mistakes; held paper unlocks only after an attempt'];
  },
  async cards() { /* every question and solution, drawn at phone width: no maths errors, nothing wider than the screen */
    const p = await fresh({ width: 390, height: 844 }); await go(p, 'papers.html');
    const r = await p.evaluate(() => { const m = document.querySelector('main'), bad = []; for (const q of BANK.questions) { const d = document.createElement('div'); d.innerHTML = (q.g ? QCard.shared(q.g) : '') + QCard.html(q, { label: 'Q', reveal: true, answer: null }); m.append(d); if (d.querySelector('.katex-error')) bad.push(q.id + ' maths error'); if (q.alt?.L) for (const [l] of q.o) { const a = q.a.L.includes(l), b = q.alt.L.includes(l), w = d.querySelector(`input[value="${l}"]`).closest('.opt').querySelector('.why').textContent; if (a !== b && !w.startsWith(a ? 'Official key only. ' : 'Our working only. ')) bad.push(q.id + l + ' disputed label'); } for (const w of d.querySelectorAll('.opt.right .why')) if (/^[^.]+\. (Wrong|Incorrect|Right|Correct)\b/.test(w.textContent)) bad.push(q.id + ' contradicts itself: ' + w.textContent.slice(0, 50)); if (d.scrollWidth > d.clientWidth + 1) bad.push(`${q.id} ${q.p} Q${q.n} too wide by ${d.scrollWidth - d.clientWidth}`); if (/undefined|\bNaN\b/.test(d.querySelector('.q-head').innerText)) bad.push(q.id + ' header'); d.remove(); } return [BANK.questions.length, bad]; });
    assert.deepEqual(r[1], []); return [p, `${r[0]} questions with solutions at 390px`];
  },
  async phone() { const a = await S.mock({ width: 390, height: 844 }); assert.deepEqual(a[0].errs, []); const x = await S.pages({ width: 390, height: 844 }); await go(x[0], 'index.html'); await x[0].click('#menu'); await x[0].click('.side a[href="practice.html"]'); assert.ok(await x[0].$('#pv')); return [x[0], a[1] + '; ' + x[1]]; },
  async math() { /* walk visible text nodes outside KaTeX/code on every page, widgets (default + changed), all drawn cards, and papers.html title widths at 390px */
    const p = await fresh({ width: 1280, height: 850 });
    const scanFn = rootSel => {
      const SKIP = '.katex, code, pre, script, style, svg, textarea, option, noscript';
      const RE = [
        ['dollar', /\$/],
        ['cmd', /\\[a-zA-Z]{2,}/],
        ['sub', /\b[a-zA-Z]+_[a-zA-Z0-9]+\b/],
        ['sup', /[a-zA-Z0-9)\]]\^[a-zA-Z0-9({-]/],
        ['greek', /[\u0370-\u03FF]/],
        ['scripts', /[\u00B2\u00B3\u00B9\u2070-\u209F\u00BC-\u00BE\u2150-\u215E\u221A]/],
        ['bold', /\*\*/],
        ['mul', /\d\s?[x×*]\s?\d/],
        ['sym', /[×≤≥≈→−√∑±]/],
        ['eq', /\b[a-zA-Z]{1,2}\s*[=<>]\s*-?\d/]
      ];
      // Tiny justified allow-list (empty: no false positives needed yet).
      const ALLOW = [];
      const root = rootSel ? document.querySelector(rootSel) : document.body;
      if (!root) return [];
      const hits = [], tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = tw.nextNode())) {
        const el = node.parentElement;
        if (!el || el.closest(SKIP)) continue;
        const cs = getComputedStyle(el);
        if (cs.display === 'none' || cs.visibility === 'hidden' || el.closest('[hidden]')) continue;
        const t = node.nodeValue;
        if (!t || !t.trim() || ALLOW.some(a => a.test(t.trim()))) continue;
        const why = [];
        for (const [k, re] of RE) { const m = t.match(re); if (m) why.push(`${k}:${m[0]}`); }
        if (why.length) hits.push({ why, tag: el.tagName.toLowerCase() + (el.className ? '.' + String(el.className).trim().replace(/\s+/g, '.') : ''), text: t.trim().slice(0, 120) });
      }
      return hits;
    };
    const pages = fs.readdirSync('_site').filter(f => f.endsWith('.html')).sort();
    const found = [];
    for (const f of pages) {
      await go(p, f);
      if (f !== 'papers.html') await p.evaluate(() => document.querySelectorAll('details').forEach(d => d.open = true));
      for (const h of await p.evaluate(scanFn, null)) found.push(`[${f}] (${h.why.join(',')}) <${h.tag}> ${h.text}`);
      if (f === 'playground.html') {
        const wids = await p.$$eval('.widget[data-w]', els => els.map(e => e.dataset.w));
        for (const wn of wids) {
          const sel = `.widget[data-w="${wn}"]`;
          const info = await p.evaluate(s => {
            const inp = document.querySelector(s)?.querySelector('input[type=number]:not(:disabled), input[type=range]:not(:disabled), select:not(:disabled), input[type=text]:not(:disabled)');
            if (!inp) return null;
            return { tag: inp.tagName, type: inp.type, name: inp.name, val: inp.value, min: inp.min, max: inp.max, step: inp.step, opts: inp.tagName === 'SELECT' ? [...inp.options].map(o => o.value) : null };
          }, sel);
          if (!info) continue;
          const loc = p.locator(`${sel} [name="${info.name}"]`);
          if (info.tag === 'SELECT' && info.opts.length > 1) await loc.selectOption(info.opts.find(v => v !== info.val));
          else if (info.type === 'number' || info.type === 'range') {
            const cur = Number(info.val), step = Number(info.step) || 1;
            const max = info.max !== '' ? Number(info.max) : Infinity, min = info.min !== '' ? Number(info.min) : -Infinity;
            await loc.fill(String(cur + step <= max ? cur + step : cur - step >= min ? cur - step : cur));
          } else await loc.fill(info.val + ', 1');
          for (const h of await p.evaluate(scanFn, sel)) found.push(`[${f}#${wn}:changed] (${h.why.join(',')}) <${h.tag}> ${h.text}`);
        }
      }
    }
    await go(p, 'papers.html');
    const qHits = await p.evaluate(() => {
      const m = document.querySelector('main'), out = [];
      const list = document.getElementById('list'); if (list) list.hidden = true;
      const SKIP = '.katex, code, pre, script, style, svg, textarea, option, noscript';
      const RE = [['dollar', /\$/], ['cmd', /\\[a-zA-Z]{2,}/], ['sub', /\b[a-zA-Z]+_[a-zA-Z0-9]+\b/], ['sup', /[a-zA-Z0-9)\]]\^[a-zA-Z0-9({-]/], ['greek', /[\u0370-\u03FF]/], ['scripts', /[\u00B2\u00B3\u00B9\u2070-\u209F\u00BC-\u00BE\u2150-\u215E\u221A]/], ['bold', /\*\*/], ['mul', /\d\s?[x×*]\s?\d/], ['sym', /[×≤≥≈→−√∑±]/], ['eq', /\b[a-zA-Z]{1,2}\s*[=<>]\s*-?\d/]];
      for (const q of BANK.questions) {
        const d = document.createElement('div');
        d.innerHTML = (q.g ? QCard.shared(q.g) : '') + QCard.html(q, { label: 'Q', reveal: true, answer: null });
        m.append(d);
        const tw = document.createTreeWalker(d, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = tw.nextNode())) {
          const el = node.parentElement; if (!el || el.closest(SKIP)) continue;
          const t = node.nodeValue; if (!t || !t.trim()) continue;
          const why = []; for (const [k, re] of RE) { const mm = t.match(re); if (mm) why.push(`${k}:${mm[0]}`); }
          if (why.length) out.push(`[Q ${q.id} ${q.p} Q${q.n}] (${why.join(',')}) <${el.tagName.toLowerCase()}> ${t.trim().slice(0, 120)}`);
        }
        d.remove();
      }
      if (list) list.hidden = false;
      return out;
    });
    found.push(...qHits);
    await p.setViewportSize({ width: 390, height: 844 });
    await go(p, 'papers.html');
    const over = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert.ok(over <= 1, `papers.html overflows by ${over}px at 390px`);
    const badTtl = await p.evaluate(() => [...document.querySelectorAll('.ttl')].filter(el => el.scrollWidth > el.clientWidth + 1).map(el => `${el.closest('.item')?.dataset?.id}: ${el.scrollWidth}>${el.clientWidth} "${el.textContent.replace(/\s+/g, ' ').trim().slice(0, 60)}"`));
    assert.deepEqual(badTtl, [], `titles wider than box at 390px: ${badTtl.join('; ')}`);
    if (found.length) {
      console.log(`MATH_HITS (${found.length}):\n` + found.join('\n'));
      assert.fail(`${found.length} plain/stripped maths text hits found`);
    }
    return [p, `${pages.length} pages + widgets + all bank cards clean`];
  }
};
let bad = 0; await Promise.all((only ? [only] : Object.keys(S)).map(async k => { try { const [p, m] = await S[k](); assert.deepEqual(p.errs, []); console.log('PASS', k, m); } catch (e) { bad = 1; console.log('FAIL', k, String(e.stack).slice(0, 900), last?.errs); } })); await b.close(); process.exit(bad);
