"""Compare blind answers with the official key. gate.py [PAPER...]"""
import json, re, sys
from pathlib import Path
W = Path(".work"); names = sys.argv[1:] or sorted(p.stem for p in (W/"out").glob("*.json")); bad = tot = 0
def rng(raw):
    n = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", raw)]
    return (min(n), max(n)) if " to " in raw else (n[0], n[0])
for p in names:
    out = {q["id"]: q for q in json.load(open(W/"out"/f"{p}.json"))["questions"]}; key = json.load(open(W/"keys"/f"{p}.json"))
    src = {q["id"]: q for q in json.load(open(W/"blind"/p/"questions.json"))}; miss = []
    for i, k in key.items():
        if not src[i]["crop"]: continue
        tot += 1; q = out.get(i); n = src[i]["number"]
        if q is None: miss.append(f"  Q{n} MISSING"); continue
        a = q["answer"]
        if "letters" in k:
            if sorted(a["letters"]) != sorted(k["letters"]): miss.append(f"  Q{n} {i} {src[i]['type']} blind={a['letters']} key={k['letters']} {src[i]['marks']}m")
        elif k["raw"]:
            lo, hi = rng(k["raw"][0]); tol = 0.006 if lo != hi else max(0.006, abs(lo)*1e-6)
            if not (lo - tol <= a["value"] <= hi + tol): miss.append(f"  Q{n} {i} SA blind={a['value']} key={k['raw'][0]} {src[i]['marks']}m")
        else: miss.append(f"  Q{n} {i} NO KEY blind={a}")
    bad += len(miss); print(p, "all match" if not miss else f"{len(miss)} mismatch", *miss, sep="\n" if miss else " ")
print(f"{tot-bad}/{tot} match")
