// Validate one worker file: node scripts/check_worker.mjs PAPER   (schema, id coverage, math renders, numeric code runs)
import fs from 'node:fs'; import katex from 'katex'; import {spawnSync} from 'node:child_process';
const paper=process.argv[2], errs=[];
const src=JSON.parse(fs.readFileSync(`.work/blind/${paper}/questions.json`,'utf8'));
let out; try{out=JSON.parse(fs.readFileSync(`.work/out/${paper}.json`,'utf8'))}catch(e){console.log('INVALID JSON:',e.message);process.exit(1)}
export function math(s,where){
  if(typeof s!=='string'){errs.push(where+': not a string');return}
  if(/[\u0008\u000c\u0009\u000b]/.test(s))errs.push(where+': control character (a LaTeX backslash was eaten by an escape, e.g. \\t, \\b, \\f)');
  const n=(s.replace(/\\\$/g,'').match(/\$/g)||[]).length; if(n%2)errs.push(where+': unbalanced $');
  for(const m of s.replace(/\\\$/g,'').matchAll(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g)){try{katex.renderToString(m[1]??m[2],{throwOnError:true,displayMode:!!m[1],strict:false})}catch(e){errs.push(`${where}: KaTeX: ${e.message.slice(0,140)}`)}}
  const bare=s.replace(/\$\$[\s\S]+?\$\$|\$[^$]+?\$/g,''); if(/\\(frac|times|sum|begin|mathbf|sigma|eta|cdot)\b/.test(bare))errs.push(where+': LaTeX command outside $...$');
}
const G=new Map((out.groups||[]).map(g=>[g.id,g])), Q=new Map((out.questions||[]).map(q=>[q.id,q])); const code=[];
for(const s of src){
  if(s.type==='COMPREHENSION'){const g=G.get(s.id);if(!g){errs.push('missing group '+s.id);continue}math(g.stem,'group '+s.id);if(g.figure&&!fs.existsSync(g.figure))errs.push('group '+s.id+': figure file missing');if(g.figure&&!g.figure_alt)errs.push('group '+s.id+': figure_alt missing');continue}
  if(!s.crop)continue;
  const q=Q.get(s.id),w=`Q${s.number} (${s.id})`; if(!q){errs.push('missing question '+w);continue}
  math(q.stem,w+' stem');math(q.solution,w+' solution'); if((q.solution||'').length<120)errs.push(w+': solution too thin');
  if(q.figure&&!fs.existsSync(q.figure))errs.push(w+': figure file missing'); if(q.figure&&!q.figure_alt)errs.push(w+': figure_alt missing');
  if(s.options.length){for(const o of s.options){if(!q.options?.[o.letter])errs.push(`${w}: option ${o.letter} missing`);else math(q.options[o.letter],`${w} option ${o.letter}`);if(!q.option_notes?.[o.letter])errs.push(`${w}: option_notes.${o.letter} missing`);else math(q.option_notes[o.letter],`${w} note ${o.letter}`)}
    if(!Array.isArray(q.answer?.letters)||!q.answer.letters.length)errs.push(w+': answer.letters missing');}
  else{if(typeof q.answer?.value!=='number')errs.push(w+': answer.value must be a number');if(!q.code)errs.push(w+': code missing');else code.push([q.id,s.number,q.code,q.answer?.value]);}
  if(!Array.isArray(q.tags)||!q.tags.length)errs.push(w+': tags missing');
}
for(const [id,n,c,v] of code){const r=spawnSync('python3',['-I','-c',c+'\nprint("\\n@@",float(ans))'],{encoding:'utf8',timeout:15000});const m=r.stdout?.match(/@@ (\S+)/);if(!m)errs.push(`Q${n}: code failed: ${(r.stderr||'').trim().split('\n').pop()}`);else if(Math.abs(+m[1]-v)>Math.max(0.006,Math.abs(v)*0.002))errs.push(`Q${n}: code gives ${m[1]} but answer.value is ${v}`)}
console.log(errs.length?errs.join('\n')+`\n${errs.length} problem(s)`:'VALID '+paper+': '+Q.size+' questions'); process.exit(errs.length?1:0);
