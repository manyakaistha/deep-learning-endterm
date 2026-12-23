"""Compact listing for routing: show.py PAPER [chars]"""
import json, sys, re
p = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 230
o = json.load(open(f".work/out/{p}.json")); s = {q["id"]: q for q in json.load(open(f".work/blind/{p}/questions.json"))}; g = {x["id"]: x["stem"] for x in o["groups"]}; last = None
c = lambda t: re.sub(r"\s+", " ", t)
print("#####", p)
for q in o["questions"]:
    m = s[q["id"]]
    if m["parent_id"] and m["parent_id"] != last: print("  [G]", c(g[m["parent_id"]])[:n+150])
    last = m["parent_id"]; print(m["number"], m["type"], m["marks"], "P" if last else "", c(q["stem"])[:n], q["answer"])
