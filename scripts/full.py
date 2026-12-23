import json,sys
p,*ns=sys.argv[1:]; o=json.load(open(f".work/out/{p}.json")); s={q["id"]:q for q in json.load(open(f".work/blind/{p}/questions.json"))}; k=json.load(open(f".work/keys/{p}.json")); g={x["id"]:x["stem"] for x in o["groups"]}; seen=set()
for q in o["questions"]:
    m=s[q["id"]]
    if str(m["number"]) not in ns: continue
    if m["parent_id"] and m["parent_id"] not in seen: seen.add(m["parent_id"]); print("\n[GROUP]",g[m["parent_id"]])
    print(f"\n=== {p} Q{m['number']} {q['id']} {m['type']} KEY {k[q['id']]} BLIND {q['answer']}\n",q["stem"],"\n",q.get("options") or "","\n>>",q["solution"][:1500],"\n",q.get("option_notes") or "")
