// node scripts/check_site.mjs : every local link, anchor, image and script exists; ids are unique; all bank maths renders
import fs from 'node:fs'; import katex from 'katex'; import markdownit from 'markdown-it'; import { createRequire } from 'node:module';
const R = createRequire(import.meta.url)('../site-assets/render.js')(katex, markdownit), e = [], dir = '_site/', pages = fs.readdirSync(dir).filter(f => f.endsWith('.html')), html = Object.fromEntries(pages.map(p => [p, fs.readFileSync(dir + p, 'utf8')])), ids = p => new Set([...html[p].matchAll(/ id="([^"]+)"/g)].map(m => m[1]));
for (const p of pages) {
  const h = html[p], all = [...h.matchAll(/ id="([^"]+)"/g)].map(m => m[1]); for (const i of new Set(all)) if (all.filter(x => x === i).length > 1) e.push(`${p}: id ${i} repeated`);
  for (const [, u] of h.matchAll(/(?:href|src)="([^"]+)"/g)) { if (/^(https?:|data:|mailto:)/.test(u)) continue; const [path, hash] = u.split('#'), f = path.split('?')[0] || p; if (!fs.existsSync(dir + f)) e.push(`${p}: missing ${u}`); else if (hash && !ids(f).has(hash)) e.push(`${p}: no anchor ${u}`); }
  if (/katex-error|>undefined<|\{\{/.test(h)) e.push(`${p}: render error`); if ((h.match(/<h1/g) || []).length > 1) e.push(p + ': more than one h1');
}
const B = JSON.parse(fs.readFileSync('data/bank.json', 'utf8')); let n = 0;
const see = (id, t, inline) => { n++; const o = inline ? R.inline(t) : R.block(t); if (/katex-error/.test(o)) e.push(id + ': maths error'); if (/\$/.test(o.replace(/<annotation[\s\S]*?<\/annotation>|\\\$/g, '').replace(/<[^>]+>/g, ''))) e.push(id + ': stray $'); };
for (const q of B.questions) { see(q.id, q.s); see(q.id + ' solution', q.sol); q.o?.forEach(o => see(q.id + o[0], o[1], 1)); Object.values(q.w8 || {}).forEach(t => see(q.id + ' note', t, 1)); if (q.flag) see(q.id, q.flag, 1); }
for (const g in B.groups) see(g, B.groups[g].s);
console.log(e.length ? e.slice(0, 60).join('\n') + `\n${e.length} problems` : `VALID ${pages.length} pages, ${n} bank texts`); process.exit(e.length ? 1 : 0);
