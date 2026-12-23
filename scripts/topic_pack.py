"""Write .work/topic/<TOPIC>.md source packs for lesson writers, from data/bank.json."""
import json, collections
from pathlib import Path
B = json.load(open("data/bank.json")); out = Path(".work/topic"); out.mkdir(parents=True, exist_ok=True)
P = {p["id"]: p for p in B["papers"]}; ets = [p for p in B["papers"] if p["exam"] == "End term"]
for t in B["topics"]:
    qs = [q for q in B["questions"] if q["top"] == t["id"]]; fam = collections.OrderedDict()
    for q in qs: fam.setdefault(q["fam"], []).append(q)
    score = lambda f: -sum(q["w"] * q["m"] for q in fam[f] if not q.get("x"))
    L = [f"# {t['name']}", f"Tier {t['tier']} ({B['tiers'][t['tier']]}). On average {t['avg']} of 50 marks in the last 8 end-term papers (May 2025 to May 2026), present in {t['in8']} of those 8.", f"Counts below cover these {len(ets)} end-term papers: " + "; ".join(p["label"] for p in ets) + ".", "", "## Counts for your What gets asked table", "Window: the 10 end-term papers from May 2024 to May 2026. Say that window in the lesson."]
    R = {p["id"] for p in ets if p["id"][:6] >= "2024T2"}
    for f in sorted(fam, key=score):
        e = [q for q in fam[f] if q["p"] in R]
        if e: L.append(f"- `{f}`: in {len({q['p'] for q in e})} of 10 papers, {sum(q['m'] for q in e):g} marks in total, {min(q['m'] for q in e):g} to {max(q['m'] for q in e):g} marks per part")
    L += ["", "## All families, all years, most important first"]
    for f in sorted(fam, key=score):
        e = [q for q in fam[f] if not q.get("x")]; L.append(f"- `{f}`: {len(e)} end-term questions in {len({q['p'] for q in e})} papers, {sum(q['m'] for q in e):g} marks" + (f", plus {len(fam[f]) - len(e)} quiz questions" if len(e) < len(fam[f]) else ""))
    for f in sorted(fam, key=score):
        L.append(f"\n## Family `{f}`")
        for q in fam[f]:
            no = "HELD OUT: do not embed, do not reuse its numbers" if q["p"] == B["held"] else "DISPUTED KEY: do not embed" if q.get("alt") else "quiz question, end-term embeds preferred" if q.get("x") else "may embed"
            L.append(f"\n### {q['id']} ({P[q['p']]['label']} Q{q['n']}, {q['m']:g} marks, {q['t']}) [{no}]")
            if q.get("g"): L.append("Shared data: " + B["groups"][q["g"]]["s"])
            L.append(q["s"]); L += [f"- {a}. {b}" for a, b in q.get("o", [])]
            if q.get("f"): L.append(f"(has a figure: {q.get('fa')})")
            L.append("**Official answer:** " + (", ".join(q["a"]["L"]) if "L" in q["a"] else f"{q['a']['lo']:g} to {q['a']['hi']:g}")); 
            if q.get("flag"): L.append("**Key note:** " + q["flag"])
            L.append(q["sol"])
    (out / f"{t['id']}.md").write_text("\n".join(L)); print(t["id"], len(qs), sum(map(len, L)))
