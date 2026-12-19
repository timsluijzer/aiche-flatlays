"""Collections: read the season's handover Excel (one row per style, drawing in column A)
and match finished flatlays to the right row."""
import difflib
import io
import os
import re

import openpyxl
from PIL import Image, ImageDraw, ImageFont

from . import pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, "static", "brand", "suisse-bold.ttf")


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def read_excel(path, outdir):
    """Returns (sheet_name, season, collection_name, styles). Each style: dict(row, no, name,
    category, color, drawing) where drawing is a saved PNG path or None. The Excel itself is
    left untouched: it stays the single source of truth."""
    wb = openpyxl.load_workbook(path)
    for ws in wb.worksheets:
        header_row, cols = None, {}
        for r in range(1, 11):
            vals = [str(c.value or "").strip() for c in ws[r]]
            if "Product Name" in vals:
                header_row = r
                cols = {v: i for i, v in enumerate(vals) if v}
                break
        if header_row:
            break
    else:
        raise ValueError("Geen kolom 'Product Name' gevonden in de Excel.")

    drawings = {}
    for im in getattr(ws, "_images", []):
        row = im.anchor._from.row + 1  # 0-based anchor -> Excel row number
        drawings.setdefault(row, im)

    os.makedirs(outdir, exist_ok=True)
    get = lambda vals, key: vals[cols[key]] if key in cols and cols[key] < len(vals) else None
    styles, seasons, colls = [], {}, {}
    for r in range(header_row + 1, ws.max_row + 1):
        vals = [c.value for c in ws[r]]
        name = get(vals, "Product Name")
        if not name:
            continue
        drawing = None
        if r in drawings:
            try:
                img = Image.open(io.BytesIO(drawings[r]._data())).convert("RGB")
                drawing = os.path.join(outdir, f"row{r}.png")
                img.save(drawing)
            except Exception:
                drawing = None
        season, coll = get(vals, "Season"), get(vals, "Collection")
        seasons[season] = seasons.get(season, 0) + 1
        colls[coll] = colls.get(coll, 0) + 1
        styles.append({"row": r, "no": str(get(vals, "No.") or ""), "name": str(name).strip(),
                       "category": str(get(vals, "Category") or ""), "color": str(get(vals, "Color Name") or ""),
                       "style_number": str(get(vals, "Style Number") or ""), "drawing": drawing})
    if not styles:
        raise ValueError("Geen styles gevonden in de Excel.")
    top = lambda d: max((k for k in d if k), key=d.get, default="")
    return ws.title, str(top(seasons)), str(top(colls)), styles


def match_by_name(item_name, styles):
    """Folder named after the product (e.g. 'Military Anorak' or '3 Military Anorak')."""
    n = _norm(item_name)
    if not n:
        return None
    best, score = None, 0.0
    for s in styles:
        sn = _norm(s["name"])
        sc = 1.0 if sn and sn in n else difflib.SequenceMatcher(None, n, sn).ratio()
        if sc > score:
            best, score = s, sc
    return best if score >= 0.86 else None


def contact_sheets(styles, cols=6, rows=6, tile=(300, 190)):
    """Numbered grids of the drawings, so one vision call can see the whole collection cheaply."""
    with_drawing = [s for s in styles if s["drawing"]]
    font = ImageFont.truetype(FONT, 22)
    sheets, per = [], cols * rows
    for start in range(0, len(with_drawing), per):
        chunk = with_drawing[start:start + per]
        sheet = Image.new("RGB", (cols * tile[0], rows * tile[1]), "white")
        d = ImageDraw.Draw(sheet)
        for i, s in enumerate(chunk):
            x, y = (i % cols) * tile[0], (i // cols) * tile[1]
            im = pipeline.load(s["drawing"])
            im.thumbnail((tile[0] - 12, tile[1] - 34))
            sheet.paste(im, (x + (tile[0] - im.width) // 2, y + 30))
            d.rectangle([x, y, x + tile[0] - 1, y + tile[1] - 1], outline=(200, 200, 200))
            d.text((x + 6, y + 4), f"#{s['id']}", fill=(200, 0, 0), font=font)
        sheets.append(sheet)
    return sheets


SHORTLIST_PROMPT = """The first image is a studio photo of one garment (maybe followed by its back). The other images are numbered technical
drawings (front and back) of every style in this collection; the number is printed in red above each drawing.
Which drawings could show this garment? Compare silhouette, pockets, seams, panels, collar, closures and
graphic placement; ignore colour differences between drawing and photo.
Return ONLY JSON: {{"candidates": [n, ...]}} with the up to 4 most likely numbers, best first, or [] if none fit.
Categories in this collection: {cats}"""

DECIDE_PROMPT = """You get photos of ONE real garment (a studio photo and the original phone photo, maybe close-ups),
followed by a few candidate technical drawings (front and back), each with its number.
Several candidates can look alike (e.g. several jeans). Decide using the details that DIFFER between the candidates:
patches and labels (front, waistband, back), embroidery, back pockets, wash and fading pattern, rips, hems, leg shape,
belt loops, stitching colour. Mention which details decided it, using the product names (never the numbers).
Only set "sure" to true when a visible, distinguishing detail confirms the choice and rules out the other candidates.
If the deciding detail is not visible in the photos (e.g. only the back differs and there is no back photo), set "sure" false.
Return ONLY JSON: {{"number": n or null, "sure": true/false, "why": "one short sentence in Dutch"}}"""


def match_by_drawing(result_path, styles, original_path=None, closeup_paths=(), back_path=None):
    """Two steps: shortlist from contact sheets of the whole collection, then a close look at the shortlist
    with the original photo. Returns (style or None, sure, why, shortlist ids)."""
    sheets = contact_sheets(styles)
    if not sheets:
        return None, False, "", []
    by_id = {str(s["id"]): s for s in styles}
    cats = ", ".join(sorted({s["category"] for s in styles if s["category"]}))
    result = pipeline.load(result_path)
    back = pipeline.load(back_path) if back_path else None
    parts = [{"text": "STUDIO PHOTO:"}, pipeline.img_part(result, 1024)]
    if back is not None:
        parts += [{"text": "BACK OF THE SAME GARMENT:"}, pipeline.img_part(back, 1024)]
    for i, sh in enumerate(sheets, 1):
        parts += [{"text": f"DRAWINGS {i}:"}, pipeline.img_part(sh, 1800)]
    parts.append({"text": SHORTLIST_PROMPT.format(cats=cats)})
    d = pipeline.call_json(parts)
    if isinstance(d, list):
        d = d[0] if d else {}
    shortlist = [by_id[str(n).lstrip("#")] for n in (d.get("candidates") or []) if str(n).lstrip("#") in by_id][:4]
    if not shortlist:
        return None, False, "", []
    ids = [x["id"] for x in shortlist]

    parts = [{"text": "STUDIO PHOTO OF THE GARMENT:"}, pipeline.img_part(result, 1400)]
    if back is not None:
        parts += [{"text": "BACK OF THE SAME GARMENT:"}, pipeline.img_part(back, 1400)]
    if original_path:
        parts += [{"text": "ORIGINAL PHONE PHOTO OF THE SAME GARMENT:"}, pipeline.img_part(pipeline.load(original_path), 1400)]
    for p in list(closeup_paths)[:4]:
        parts += [{"text": "CLOSE-UP OF THE SAME GARMENT:"}, pipeline.img_part(pipeline.load(p), 900)]
    for s in shortlist:
        if s["drawing"]:
            parts += [{"text": f"CANDIDATE {s['id']} ({s['name']}):"}, pipeline.img_part(pipeline.load(s["drawing"]), 1200)]
    parts.append({"text": DECIDE_PROMPT})
    d = pipeline.call_json(parts)
    if isinstance(d, list):
        d = d[0] if d else {}
    n = d.get("number")
    s = by_id.get(str(n).lstrip("#")) if n is not None else None
    if s is None:
        s = shortlist[0]
        return s, False, d.get("why", ""), ids
    return s, bool(d.get("sure")), d.get("why", ""), ids
