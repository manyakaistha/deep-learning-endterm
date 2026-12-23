# /// script
# requires-python = ">=3.11"
# dependencies = ["pymupdf", "pillow"]
# ///
"""Turn extractor records into blind worker inputs.

For each paper: keep only the Deep Learning section, save the official key separately,
and render one answer-masked crop per question (IDs, ticks and answer block removed).
"""
import io, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont, ImageChops

W = Path(".work"); DPI = 200; Z = DPI / 72
HEAD = re.compile(r"^(Mandatory :|Question Number :|Question Id :|Correct Marks :|Question Label :|Mandatory$|Inscript$|Allowed :|Question Numbers :|Time :|Think Time|Minimum Instruction|Is Question|Single Line|Option Shuffling|Calculator|Response Time|Number of Question|Selectable Option|Sub Question)")
TAIL = re.compile(r"^(Response Type :|Evaluation Required|Possible Answers :|Sub-Section Number|Sub-Section Id|Section Id :)")

def sections(doc):
    out = []
    for p in doc:
        lines = [(l["bbox"], "".join(s["text"] for s in l["spans"]).strip(), l["spans"][0]["size"]) for b in p.get_text("dict")["blocks"] if b["type"] == 0 for l in b["lines"]]
        lines = [l for l in lines if l[1]]
        for i, (bb, t, _) in enumerate(lines):
            if t.startswith("Section Id :"):
                j = i - 1
                title, tb, pg = (lines[j][1], lines[j][0], p.number + 1) if j >= 0 else (None, None, None)
                if title is None:
                    q = doc[p.number - 1]; prev = [l for b in q.get_text("dict")["blocks"] if b["type"] == 0 for l in b["lines"]]
                    title = "".join(s["text"] for s in prev[-1]["spans"]).strip(); tb = prev[-1]["bbox"]; pg = p.number
                out.append((pg, tb[1], title))
    marks = [float(m) for m in re.findall(r"Section Marks :\s*([\d.]+)", "\n".join(p.get_text() for p in doc))]
    return out, marks

def page_mask(page):
    """Masked page image + line list. Coloured text and tick icons are painted white."""
    pix = page.get_pixmap(dpi=DPI); im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples); d = ImageDraw.Draw(im)
    lines = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] == 1:
            x0, y0, x1, y1 = b["bbox"]
            if x1 - x0 < 17 and y1 - y0 < 17 and b["width"] <= 20 and b["height"] <= 20:
                d.rectangle([x0*Z-1, y0*Z-1, x1*Z+1, y1*Z+1], fill="white")
            continue
        for l in b["lines"]:
            t = "".join(s["text"] for s in l["spans"]).strip()
            if t: lines.append((l["bbox"], t))
            for s in l["spans"]:
                if s["color"] != 0 and s["text"].strip():
                    # green and red both have min(r,g,b)=0, so min-channel makes them the same black
                    x0, y0, x1, y1 = s["bbox"]; box = (int(x0*Z)-1, int(y0*Z)-1, int(x1*Z)+2, int(y1*Z)+2)
                    r_, g_, b_ = im.crop(box).split(); m = ImageChops.darker(ImageChops.darker(r_, g_), b_)
                    im.paste(Image.merge("RGB", (m, m, m)), box)
    for b in page.get_text("rawdict")["blocks"]:
        for l in b.get("lines", []):
            chars = [c for s in l["spans"] for c in s["chars"]]; m = re.match(r"\s*\d{9,}\.", "".join(c["c"] for c in chars))
            if m:
                a, z = chars[0]["bbox"], chars[m.end()-1]["bbox"]; d.rectangle([a[0]*Z-1, a[1]*Z-1, z[2]*Z+1, a[3]*Z+1], fill="white")
    for img in page.get_image_info():
        x0, y0, x1, y1 = img["bbox"]
        if img["width"] <= 18 and img["height"] <= 18:
            d.rectangle([x0*Z-1, y0*Z-1, x1*Z+1, y1*Z+1], fill="white")
    return im, lines

def run(name):
    src = W / "ext" / name; r = json.loads((src / "record.json").read_text())
    pdf = next((W / "papers").rglob("Deep Learning.pdf")) if name == "2026T3_Q1" else next((W / "papers").rglob(f"cs3004_{name}.pdf"))
    doc = fitz.open(pdf); secs, marks = sections(doc)
    idx = next((i for i, s in enumerate(secs) if s[2] == "Deep Learning"), None)
    start = secs[idx][:2] if idx is not None else (0, 0)
    end = secs[idx+1][:2] if idx is not None and idx + 1 < len(secs) else (999, 0)
    declared = marks[idx] if idx is not None and idx < len(marks) else None
    masks = {}; out = W / "blind" / name; out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    items, keys, total = [], {}, 0
    for q in r["questions"]:
        pos = (q["spans"][0]["page"], q["spans"][0]["bbox"][1]) if q["spans"] else (q["regions"][0]["page"], q["regions"][0]["bbox"][1])
        if not (start <= pos < end) or q.get("is_wrapper"): continue
        if q["type"] != "COMPREHENSION" and not q.get("marks"): continue
        parts = []; opt = {(o["source"]["page"], round(o["source"]["bbox"][1])): chr(65+i) for i, o in enumerate(q["options"])}
        done = False
        for rg in q["regions"]:
            if done: break
            pn = rg["page"]; y0, y1 = rg["bbox"][1], rg["bbox"][3]
            if (pn, y0) >= end: break
            if pn == end[0]: y1 = min(y1, end[1])
            if pn not in masks: masks[pn] = page_mask(doc[pn-1])
            im, lines = masks[pn]; im = im.copy(); d = ImageDraw.Draw(im)
            for bb, t in sorted(lines, key=lambda l: l[0][1]):
                if bb[3] <= y0 + 1 or bb[1] >= y1 - 1: continue
                if TAIL.match(t): y1 = bb[1]; done = True; break
                if HEAD.match(t) or re.match(r"^Correct Marks", t): d.rectangle([0, bb[1]*Z-2, im.width, bb[3]*Z+2], fill="white")
            for (pg, oy), L in opt.items():
                if pg == pn: d.text((60, oy*Z+2), L + ".", fill="black", font=font)
            if y1 - y0 < 3: continue
            parts.append(im.crop((0, int(y0*Z), im.width, int(y1*Z))))
        crop = None
        if parts:
            H = sum(p.height for p in parts); full = Image.new("RGB", (parts[0].width, H), "white"); y = 0
            for p in parts: full.paste(p, (0, y)); y += p.height
            # squeeze blank runs, trim borders
            g = full.convert("L").point(lambda v: 255 if v < 245 else 0); rows = [g.crop((0, i, g.width, i+1)).getbbox() is not None for i in range(H)]
            keep, blank = [], 0
            for i, on in enumerate(rows):
                blank = 0 if on else blank + 1
                if blank <= 22: keep.append(i)
            if any(rows):
                sq = Image.new("RGB", (full.width, len(keep)), "white"); runs = []; s = keep[0]; pv = s
                for k in keep[1:] + [None]:
                    if k is None or k != pv + 1: runs.append((s, pv + 1)); s = k
                    pv = k
                y = 0
                for a, b in runs: sq.paste(full.crop((0, a, full.width, b)), (0, y)); y += b - a
                bb = ImageChops.difference(sq, Image.new("RGB", sq.size, "white")).getbbox()
                sq = sq.crop((max(0, bb[0]-16), max(0, bb[1]-16), min(sq.width, bb[2]+16), min(sq.height, bb[3]+16)))
                crop = f"{q['id']}.png"; sq.save(out / crop, optimize=True)
        total += q.get("marks") or 0
        items.append({"id": q["id"], "number": q["number"], "parent_id": q.get("parent_id"), "type": q["type"], "marks": q.get("marks"), "page": pos[0], "crop": crop,
            "native_text": q["text"], "options": [{"letter": chr(65+i), "native_text": o["text"]} for i, o in enumerate(q["options"])],
            "visual_assets": [{"path": str((src / a["path"]).resolve()), "w": a["width"], "h": a["height"]} for a in q["assets"] if a["width"] > 700 and a["height"] > 250]})
        if q["type"] != "COMPREHENSION":
            keys[q["id"]] = {"letters": [chr(65+i) for i, o in enumerate(q["options"]) if o.get("correct")]} if q["options"] else {"raw": q["answers"][:1]}
    (out / "questions.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    kd = W / "keys"; kd.mkdir(exist_ok=True); (kd / f"{name}.json").write_text(json.dumps(keys, indent=1))
    bad = [k for k, v in keys.items() if not (v.get("letters") or v.get("raw"))]
    return f"{name:14} n={sum(i['type']!='COMPREHENSION' for i in items):3} marks={total:5} declared={declared} {'OK' if declared==total else 'MISMATCH'} nokey={bad} nocrop={[i['number'] for i in items if not i['crop']]}"

if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.name for p in (W / "ext").iterdir() if p.is_dir())
    with ProcessPoolExecutor(6) as ex:
        for s in ex.map(run, names): print(s)
