# /// script
# dependencies = ["pillow"]
# ///
"""Contact sheet of masked crops: sheet.py out.png PAPER num [num...]  (use 'all' or c<k> for the k-th comprehension stem)"""
import json, sys
from PIL import Image
o, p, *n = sys.argv[1:]
qs = json.load(open(f".work/blind/{p}/questions.json")); k = 0; pick = []
for q in qs:
    tag = str(q["number"])
    if q["type"] == "COMPREHENSION": k += 1; tag = f"c{k}"
    if q["crop"] and (tag in n or "all" in n): pick.append(Image.open(f".work/blind/{p}/{q['crop']}").convert("RGB"))
W = max(i.width for i in pick); c = Image.new("RGB", (W, sum(i.height + 14 for i in pick)), "#c33"); y = 0
for i in pick: c.paste(i, (0, y)); y += i.height + 14
c.save(o)
