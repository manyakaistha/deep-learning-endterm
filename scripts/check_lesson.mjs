// node scripts/check_lesson.mjs TOPIC
import fs from 'node:fs'; import katex from 'katex';
const id=process.argv[2], s=fs.readFileSync(`content/learn/${id}.md`,'utf8'), e=[]; const B=JSON.parse(fs.readFileSync('data/bank.json','utf8')), Q=Object.fromEntries(B.questions.map(q=>[q.id,q]));
if((s.replace(/\\\$/g,'').match(/\$/g)||[]).length%2)e.push('unbalanced $');
for(const m of s.replace(/\\\$/g,'').matchAll(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g)){try{katex.renderToString(m[1]??m[2],{throwOnError:true,strict:false})}catch(x){e.push('KaTeX: '+x.message.slice(0,150))}}
const p=[...s.matchAll(/\{\{pyq:(\w+)\}\}/g)].map(m=>m[1]); if(new Set(p).size!==p.length)e.push('repeated pyq'); const fam=new Map();
for(const i of p){const q=Q[i];if(!q){e.push('unknown question '+i);continue}if(q.p===B.held)e.push('held-out paper, do not embed '+i);if(q.flag)e.push('disputed key, do not embed '+i);if(fam.has(q.fam))e.push(`same family twice: ${q.fam}`);fam.set(q.fam,1)}
const least={foundations:0,perceptron:4,seq2seq:4}[id]??5; /* these two have only 4 question patterns that can be shown */ if(p.length<least||p.length>9)e.push(p.length+' pyq embeds, want '+least+' to 9');
for(const m of s.matchAll(/^(.*)\{\{(\w+):(\w+)\}\}(.*)$/gm)){if(m[1].trim()||m[4].trim())e.push('embed must be alone on its line: '+m[0].slice(0,80));if(m[2]==='widget'&&!['softmax','conv','activation','optimizer','skipgram','attention','recurrent','transformer'].includes(m[3]))e.push('unknown widget '+m[3])}
const o=(s.match(/^:::(key|trap|pre|note)/gm)||[]).length,c=(s.match(/^:::\s*$/gm)||[]).length;if(o!==c)e.push(`boxes: ${o} opened, ${c} closed`);
for(const b of s.matchAll(/^:::(?:key|trap|pre|note).*\n([\s\S]*?)^:::\s*$/gm))if(b[1].includes('{{'))e.push('embed inside a box');
if(/^# /m.test(s))e.push('no H1, the page adds it'); if(/\u2014/.test(s))e.push('em dash found'); for(const w of ["let's",' simply ','In this lesson'])if(s.toLowerCase().includes(w.toLowerCase()))e.push('avoid: '+w.trim());
if(!/^## Key terms\s*$/m.test(s))e.push('Key terms missing');else{const n=(s.split(/^## Key terms\s*$/m)[1].match(/^- \*\*.+?\*\*:? .+$/gm)||[]).length;if(n<6)e.push('only '+n+' key terms parsed')}
const words=s.replace(/<figure>[\s\S]*?<\/figure>|\$\$[\s\S]+?\$\$|\$[^$]+\$|\{\{.*?\}\}/g,' ').split(/\s+/).length; if(words<1100||words>3300)e.push(words+' words, want 1400 to 2600');
console.log(e.length?e.join('\n'):`VALID ${id}: ${words} words, ${p.length} pyq`);process.exit(e.length?1:0);
