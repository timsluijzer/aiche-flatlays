"""Flatlay pipeline: phone photo -> studio flatlay with exact labels.

Steps per item:
  1. find labels/details in the original and crop close-ups
  2. generate the flatlay (Gemini image model) with style refs, close-ups and the brand library
  3. paste real label pixels (from the brand library or the original) over AI-drawn labels
  4. vision check against the original; retry with a targeted fix if it fails
  5. deterministic finishing: same canvas, background and margins for every item
"""
import base64
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()  # iPhone HEIC files
except ImportError:  # pragma: no cover
    pass

API = "https://generativelanguage.googleapis.com/v1beta/models"
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "gemini-nano-banana-3")
# Flash: 10K requests/day on Tier 1 (3.1 Pro allows only 250/day, too few for a collection) and much faster
VISION_MODEL = os.environ.get("VISION_MODEL", "gemini-3.8-flash")
BRAND = os.environ.get("BRAND_NAME", "AICHE")  # helps the checker read stylised letters, never sent to the generator


# ---------------------------------------------------------------- cost tracking
# Paid-tier prices in USD per 1M tokens (aistudio.google.com/docs/pricing, Dec 2026).
PRICES = {
    "gemini-3-pro-image": {"in": 2.0, "text_out": 12.0, "image_out": 120.0},
    "gemini-3.1-pro-preview": {"in": 2.0, "text_out": 12.0, "image_out": 12.0},
    "gemini-3.8-flash": {"in": 0.5, "text_out": 3.0, "image_out": 3.0},  # estimate, flash-class pricing
    # Nano Banana 3: ~$0.05 per 2K image
    "gemini-nano-banana-3": {"in": 0.5, "text_out": 3.0, "image_out": 45.0},
}
DEFAULT_PRICE = {"in": 2.0, "text_out": 12.0, "image_out": 120.0}
_ctx = threading.local()
usage_hook = None      # set by the server: fn(item_id, model, cost_usd)
budget_check = None    # set by the server: fn() -> raises when the monthly limit is reached


class BudgetExceeded(RuntimeError):
    pass


class Stopped(RuntimeError):
    """The item was deleted while it was being made."""


def cost_of(model, usage):
    p = PRICES.get(model, DEFAULT_PRICE)
    cost = usage.get("promptTokenCount", 0) * p["in"]
    out = usage.get("candidatesTokenCount", 0)
    image_out = sum(d.get("tokenCount", 0) for d in usage.get("candidatesTokensDetails", [])
                    if d.get("modality") == "IMAGE")
    cost += image_out * p["image_out"] + (out - image_out) * p["text_out"]
    cost += usage.get("thoughtsTokenCount", 0) * p["text_out"]
    return cost / 1_000_000


def api_key():
    return os.environ["GEMINI_API_KEY"]


# ---------------------------------------------------------------- helpers

def load(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def jpeg_b64(im, max_side=2048, quality=92):
    im = im.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def img_part(im, max_side=2048):
    return {"inline_data": {"mime_type": "image/jpeg", "data": jpeg_b64(im, max_side)}}


def call(model, parts, config, retries=4):
    if budget_check:
        budget_check()
    d = _call(model, parts, config, retries)
    if usage_hook:
        try:
            usage_hook(getattr(_ctx, "item", None), model, cost_of(model, d.get("usageMetadata", {})))
        except Exception:
            pass
    return d


def _call(model, parts, config, retries=6):
    body = json.dumps({"contents": [{"role": "user", "parts": parts}], "generationConfig": config}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(f"{API}/{model}:generateContent", data=body,
                                     headers={"Content-Type": "application/json", "x-goog-api-key": api_key()})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                # 429 is Google's per-minute limit: wait it out instead of failing the item
                time.sleep(min(120, (15 if e.code == 429 else 5) * 2 ** attempt))
                continue
            if e.code == 429:
                raise RuntimeError("Google-limiet bereikt (te veel verzoeken tegelijk). Probeer het over een paar minuten opnieuw.") from None
            raise RuntimeError(f"Gemini {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(5 * 2 ** attempt)
                continue
            raise


def call_json(parts):
    d = call(VISION_MODEL, parts, {"responseMimeType": "application/json"})
    text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
    return json.loads(text)


def as_list(v, key="labels"):
    if isinstance(v, list):
        return v
    if isinstance(v, dict):
        for k in (key, "items", "details", "results"):
            if isinstance(v.get(k), list):
                return v[k]
    return []


def box_px(box, w, h, grow=0.0):
    y0, x0, y1, x1 = [c / 1000 for c in box]
    gx, gy = (x1 - x0) * grow, (y1 - y0) * grow
    return (max(0, int((x0 - gx) * w)), max(0, int((y0 - gy) * h)),
            min(w, int((x1 + gx) * w)), min(h, int((y1 + gy) * h)))


def get_box(d, *keys):
    for k in keys:
        if d.get(k):
            return d[k]
    return None


# ---------------------------------------------------------------- 1. close-ups

DETAIL_PROMPT = """This is a phone photo of a garment. Find every brand label, sewn-on patch, embroidery, print,
logo and distinctive small detail with text. Return ONLY JSON:
[{"name": "...", "kind": "woven_label|patch|embroidery|print|other", "box_2d": [ymin, xmin, ymax, xmax]}]
with boxes normalised to 0-1000."""


def detail_crops(orig):
    try:
        items = as_list(call_json([img_part(orig), {"text": DETAIL_PROMPT}]))
    except Exception:
        return []
    out = []
    for it in items:
        box = get_box(it, "box_2d", "box")
        if not box or len(box) != 4:
            continue
        c = orig.crop(box_px(box, orig.width, orig.height, grow=0.35))
        if min(c.size) < 8:
            continue
        c.thumbnail((768, 768))
        if max(c.size) < 512:
            f = 512 / max(c.size)
            c = c.resize((round(c.width * f), round(c.height * f)), Image.LANCZOS)
        out.append((f'{it.get("name", "detail")} ({it.get("kind", "")})', c))
    return out


# ---------------------------------------------------------------- 2. generation

GEN_PROMPT = """You are a professional e-commerce product photographer and retoucher.

IMAGE 1 is a phone photo of a garment (the PRODUCT). The STYLE REFERENCES are other garments: copy only their
background, light, framing and layout, never their design, labels or text.

Produce a new photo of the PRODUCT as a professional flat lay:
- Shot perfectly top-down, garment laid flat, symmetrical, neatly smoothed, centered, {side}, no hanger, no hands, no props.
- Background, lighting, framing, soft shadow and colour grading exactly like the style references: seamless very light
  grey-white studio background, soft even diffused light, subtle natural soft shadow, crisp high-end catalogue look,
  portrait 2:3 frame with generous even margins.
- The garment must be COMPLETE. Where IMAGE 1 is cropped, continue it plausibly and conservatively in the same construction.

FIDELITY IS THE TOP PRIORITY. This is a real product that will be sold:
- Keep the exact same colour, wash, fading, fabric texture, knit/weave pattern, seams, panels, stitching colour, pockets,
  zips, buttons, rivets and hardware as IMAGE 1 and its close-ups.
- Every label, patch, embroidery and print must keep its exact position, size, shape, font, letter case and spelling.
  Do not invent, translate, restyle, move or add any text or logo. Only show labels and logos visible in IMAGE 1 or its
  close-ups; if the garment shows no label, show none.
- Do not add any detail that is not in IMAGE 1.
"""


SIDES = {"front": "front side up",
         "back": "BACK side up (IMAGE 1 shows the back of the garment; show the back, not the front)"}


def generate(orig, refs, details, library, extra="", side="front", pair=None):
    parts = [{"text": "IMAGE 1 (PRODUCT):"}, img_part(orig)]
    if pair is not None:
        parts += [{"text": "FINISHED FLAT LAY OF THE FRONT OF THIS SAME GARMENT. The back must match it exactly in scale, "
                           "position in the frame, silhouette, sleeve and leg placement, and colour:"}, img_part(pair, 1024)]
    for i, r in enumerate(refs, 1):
        parts += [{"text": f"STYLE REFERENCE {i}:"}, img_part(r, 1024)]
    for desc, c in details:
        parts += [{"text": f"CLOSE-UP OF THE PRODUCT - {desc}. Reproduce this exactly:"}, img_part(c, 768)]
    for item in library:
        parts += [{"text": f"BRAND LIBRARY - the real '{item['name']}' of this brand ({item.get('note', '')}). "
                           "Use it only where the product actually has this element, and then reproduce it exactly:"},
                  img_part(item["image"], 768)]
    parts.append({"text": GEN_PROMPT.replace("{side}", SIDES.get(side, SIDES["front"])) + ("\nCORRECTIONS FROM THE PREVIOUS ATTEMPT:\n" + extra if extra else "")})
    d = call(IMAGE_MODEL, parts, {"responseModalities": ["IMAGE"],
                                  "imageConfig": {"aspectRatio": "2:3", "imageSize": "2K"}})
    for p in d["candidates"][0]["content"]["parts"]:
        data = p.get("inlineData") or p.get("inline_data")
        if data:
            return Image.open(io.BytesIO(base64.b64decode(data["data"]))).convert("RGB")
    raise RuntimeError("model returned no image")


# ---------------------------------------------------------------- 3. label paste

MATCH_PROMPT = """IMAGE A is a phone photo of a garment, IMAGE B is a studio photo of the same garment.
{lib}Find every flat sewn-on label or patch (woven label, leather/fabric patch) visible in IMAGE B.
For each return its bounding box in B, its bounding box in A if it is fully visible there (else null),
and the number of the matching BRAND LIBRARY image if one matches exactly (else null).
box_a must be null when the label in A is partly covered (e.g. by a hanger), folded, or too small to read.
Return ONLY JSON: [{{"name": "...", "box_b": [ymin,xmin,ymax,xmax], "box_a": [...] or null, "library": n or null}}]
Boxes normalised to 0-1000."""


def _order(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _quad(img, rect, min_fill=0.15):
    """Corners of the brightest rectangular blob (a light label) inside rect."""
    x0, y0, x1, y1 = rect
    sub = img[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    # labels are light AND colourless; beige or patterned fabric is light but coloured
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
    g = np.clip(hsv[..., 2].astype(np.int16) - 1.5 * hsv[..., 1].astype(np.int16), 0, 255).astype(np.uint8)
    _, th = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(7, int(min(g.shape) * 0.02) | 1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))  # cut thin bridges to the fabric
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    # fill the holes left by the print so the label is one solid blob
    cs0, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    th = np.zeros_like(th)
    cv2.drawContours(th, cs0, -1, 255, -1)
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < min_fill * g.size:
        return None
    # the label's real four corners (photos are often taken at an angle, so not a perfect rectangle)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.03, 0.045, 0.06, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap
            break
    if quad is None or cv2.contourArea(quad) < 0.85 * cv2.contourArea(hull):
        quad = cv2.boxPoints(cv2.minAreaRect(c))
    return _order(quad) + np.array([x0, y0], np.float32)


def _find_label(img, box):
    """The model's box is often off by a label's width. Look around it for light, colourless, label-sized blobs
    that lie fully inside the search area, and take the one closest to the box in position and size."""
    h, w = img.shape[:2]
    bx0, by0, bx1, by1 = box_px(box, w, h)
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    x0, y0, x1, y1 = box_px(box, w, h, grow=1.5)
    sub = img[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
    g = np.clip(hsv[..., 2].astype(np.int16) - 1.5 * hsv[..., 1].astype(np.int16), 0, 255).astype(np.uint8)
    _, th = cv2.threshold(cv2.GaussianBlur(g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, score = None, 1e9
    cxb, cyb = (bx0 + bx1) / 2 - x0, (by0 + by1) / 2 - y0
    for c in cs:
        a = cv2.contourArea(c)
        if not 0.25 * bw * bh < a < 3 * bw * bh:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        if x <= 1 or y <= 1 or x + cw >= sub.shape[1] - 1 or y + ch >= sub.shape[0] - 1:
            continue  # cut off by the search area: not a whole label (or the background)
        if a < 0.75 * cw * ch:
            continue  # not rectangular
        d = np.hypot(x + cw / 2 - cxb, y + ch / 2 - cyb) / max(bw, bh) + abs(np.log(a / (bw * bh)))
        if d < score:
            best, score = (x0 + x - 4, y0 + y - 4, x0 + x + cw + 4, y0 + y + ch + 4), d
    if best is None or score > 2.5:
        return None
    return _quad(img, (max(0, best[0]), max(0, best[1]), min(w, best[2]), min(h, best[3])))


def _same_shape(flat, qb, tol=0.2):
    ra = max(flat.shape[:2]) / max(1, min(flat.shape[:2]))
    wb, hb = np.linalg.norm(qb[0] - qb[1]), np.linalg.norm(qb[0] - qb[3])
    rb = max(wb, hb) / max(1, min(wb, hb))
    return 1 - tol < ra / rb < 1 + tol


def _rectify(img, q):
    wa = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2])))
    ha = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]))
    return cv2.warpPerspective(img, M, (wa, ha))


def _paper(img, k):
    """The label without its print: closing removes dark text, blur keeps only light and weave shading."""
    k = max(5, k | 1)
    bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.GaussianBlur(bg, (0, 0), k / 3)


def _paste(B, flat, qb):
    """Put the REAL print of the label (text, logo) onto the generated label, nothing else.
    1. the source label is cut exactly at its edges (no fabric around it) and split into paper and ink;
    2. the generated label is cleaned to blank paper (its AI text removed), keeping its studio light;
    3. the real ink is laid over it with multiply, warped so the label edges coincide exactly."""
    ha, wa = flat.shape[:2]
    wb, hb = np.linalg.norm(qb[0] - qb[1]), np.linalg.norm(qb[0] - qb[3])
    if (wa > ha) != (wb > hb):  # rotate source to B's orientation
        flat = cv2.rotate(flat, cv2.ROTATE_90_CLOCKWISE)
        ha, wa = flat.shape[:2]
    # trim a thin border so no fabric or stitching from the source photo comes along
    t = max(1, int(round(min(ha, wa) * 0.04)))
    flat = flat[t:ha - t, t:wa - t]
    ha, wa = flat.shape[:2]
    if min(ha, wa) < 6:
        return B, False
    # the print is black/dark thread: dark AND colourless. Coloured pixels (fabric showing at the edge) are not print.
    hsv = cv2.cvtColor(flat, cv2.COLOR_RGB2HSV).astype(np.float32)
    v, sat = hsv[..., 2], hsv[..., 1] / 255
    paper_v = _paper(flat, int(min(ha, wa) * 0.2))
    paper_v = cv2.cvtColor(paper_v, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32) + 1
    dark = np.clip(1 - v / paper_v, 0, 1) * np.clip(1 - (sat - 0.12) / 0.25, 0, 1)
    # anything dark touching the edge of the crop is fabric or shadow, not print: drop it
    seed = ((dark > 0.25).astype(np.uint8) * 255)
    edge = np.zeros((ha + 2, wa + 2), np.uint8)
    for x, y in [(x, 0) for x in range(wa)] + [(x, ha - 1) for x in range(wa)] + \
                [(0, y) for y in range(ha)] + [(wa - 1, y) for y in range(ha)]:
        if seed[y, x] == 255 and edge[y + 1, x + 1] == 0:
            cv2.floodFill(seed, edge, (x, y), 128)
    fabric = cv2.dilate((seed == 128).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if fabric.mean() > 0.2:  # the crop is not the label itself: better no paste than a wrong one
        return B, False
    dark[fabric] = 0
    coloured = sat > 0.3
    dark[coloured] = 0
    dark = np.clip((dark - 0.15) / 0.85, 0, 1)  # weave texture of the paper is not print
    ink = np.repeat((1 - dark)[..., None], 3, axis=2)
    ink = ink ** 1.3  # phone photos are soft; restore the print's contrast
    # map the trimmed source onto the same trimmed area of B's label
    src_q = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]])
    c = qb.mean(0)
    qi = (c + (qb - c) * (1 - 2 * t / max(1, min(ha + 2 * t, wa + 2 * t)))).astype(np.float32)
    h, w = B.shape[:2]
    # work only in the label's own box: full-size float copies of the photo cost too much memory
    x0, y0 = np.floor(qb.min(0)).astype(int) - 3
    x1, y1 = np.ceil(qb.max(0)).astype(int) + 4
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    M = cv2.getPerspectiveTransform(src_q, (qi - np.float32([x0, y0])).astype(np.float32))
    rw, rh = x1 - x0, y1 - y0
    ink_w = cv2.warpPerspective(ink.astype(np.float32), M, (rw, rh), flags=cv2.INTER_CUBIC, borderValue=(1, 1, 1))
    m = cv2.warpPerspective(np.full((ha, wa), 255, np.uint8), M, (rw, rh)) > 200
    if m.sum() < 50:
        return B, False
    lab = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(lab, np.round(qb - np.float32([x0, y0])).astype(np.int32), 255)
    lab = cv2.erode(lab, np.ones((3, 3), np.uint8))
    region = B[y0:y1, x0:x1].astype(np.float32)
    paper = _paper(B[y0:y1, x0:x1], int(min(wb, hb) * 0.25)).astype(np.float32)
    inside = (lab > 0)[..., None]
    out = np.where(inside, paper, region)                                     # AI text gone
    out = np.where(m[..., None], out * ink_w, out)                            # real text on
    a = cv2.GaussianBlur(lab, (3, 3), 0).astype(np.float32)[..., None] / 255
    out = out * a + region * (1 - a)
    res = B.copy()
    res[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)
    return res, True


REDRAW_PROMPT = """IMAGE 1 is a close crop of a studio product photo showing a sewn-on label or patch on a garment.
IMAGE 2 is a photo of the REAL label. Redraw only the label in IMAGE 1 so its woven/printed text, logo, icons and
stitched border are exactly those of IMAGE 2: the same words, spelling, letter case, typeface, letter shapes, positions
and proportions. Do not add or invent any text.
Keep the label's position, size, outline, natural slight fabric curvature, lighting and shadow, and keep the garment
fabric around it exactly as in IMAGE 1. The text must be crisp and readable, woven into the label. Output the same crop."""

SAME_TEXT_PROMPT = """IMAGE 1 shows a label on a garment, IMAGE 2 is the real label.
Do they show exactly the same text, logo and layout (same words, spelling, line breaks, relative positions)?
Ignore lighting, colour and photo quality. Return ONLY JSON: {"same": true/false, "difference": "..."}"""

ASPECTS = {"1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "3:2": 1.5, "2:3": 2 / 3, "16:9": 16 / 9, "9:16": 9 / 16}


def _redraw(B, flat, qb):
    """Crop around the label, have the image model redraw it from the real label at large scale, map the
    redrawn label back onto the exact label corners and verify its text. Returns the new image or None."""
    h, w = B.shape[:2]
    lw, lh = np.ptp(qb[:, 0]), np.ptp(qb[:, 1])
    if min(lw, lh) < 12:
        return None
    ar_name = min(ASPECTS, key=lambda k: abs(np.log(ASPECTS[k] * lh / max(lw, 1))))
    ar = ASPECTS[ar_name]
    cw = max(lw, lh * ar) * 2.2
    ch = cw / ar
    cx, cy = qb.mean(0)
    x0, y0 = int(max(0, cx - cw / 2)), int(max(0, cy - ch / 2))
    x1, y1 = int(min(w, x0 + cw)), int(min(h, y0 + ch))
    crop = Image.fromarray(B[y0:y1, x0:x1])
    up = crop.resize((crop.width * 4, crop.height * 4), Image.LANCZOS)
    ref = Image.fromarray(flat)
    if max(ref.size) < 800:
        k = 800 / max(ref.size)
        ref = ref.resize((int(ref.width * k), int(ref.height * k)), Image.LANCZOS)
    try:
        d = call(IMAGE_MODEL, [{"text": "IMAGE 1:"}, img_part(up, 1024), {"text": "IMAGE 2:"}, img_part(ref, 1024),
                               {"text": REDRAW_PROMPT}],
                 {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": ar_name, "imageSize": "1K"}})
        out = None
        for p in d["candidates"][0]["content"]["parts"]:
            data = p.get("inlineData") or p.get("inline_data")
            if data:
                out = Image.open(io.BytesIO(base64.b64decode(data["data"]))).convert("RGB")
        if out is None:
            return None
    except BudgetExceeded:
        raise
    except Exception:
        return None
    R = np.asarray(out.resize((crop.width * 4, crop.height * 4), Image.LANCZOS))
    # where is the label in the redrawn crop? map its corners exactly onto the label in B
    qr = _quad(R, (0, 0, R.shape[1], R.shape[0]), min_fill=0.03)
    if qr is None:
        return None
    qb_local = (qb - np.float32([x0, y0])) * 4
    if not _same_shape(_rectify(R, qr), qb_local, tol=0.25):
        return None
    big = np.asarray(up)
    M = cv2.getPerspectiveTransform(qr, qb_local.astype(np.float32))
    warped = cv2.warpPerspective(R, M, (big.shape[1], big.shape[0]), flags=cv2.INTER_CUBIC)
    mask = np.zeros(big.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(qb_local).astype(np.int32), 255)
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))  # include the label edge and its little shadow
    a = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32)[..., None] / 255
    merged = (warped * a + big * (1 - a)).astype(np.uint8)
    small = np.asarray(Image.fromarray(merged).resize((crop.width, crop.height), Image.LANCZOS))
    # verify the text before accepting it
    try:
        v = call_json([{"text": "IMAGE 1:"}, img_part(Image.fromarray(merged), 1024),
                       {"text": "IMAGE 2:"}, img_part(ref, 1024), {"text": SAME_TEXT_PROMPT}])
        v = v[0] if isinstance(v, list) else v
        if not v.get("same"):
            return None
    except BudgetExceeded:
        raise
    except Exception:
        return None
    outB = B.copy()
    outB[y0:y1, x0:x1] = small
    return outB


LIB_MISS = "library label not placed"


def fix_labels(orig, gen, library):
    lib_txt = ""
    parts = [{"text": "IMAGE A:"}, img_part(orig), {"text": "IMAGE B:"}, img_part(gen)]
    if library:
        lib_txt = "BRAND LIBRARY images follow the two photos, numbered from 1.\n"
        for i, item in enumerate(library, 1):
            parts += [{"text": f"BRAND LIBRARY {i}: {item['name']}"}, img_part(item["image"], 768)]
    parts.append({"text": MATCH_PROMPT.format(lib=lib_txt)})
    try:
        labels = as_list(call_json(parts))
    except Exception as e:
        return gen, [f"label search failed: {str(e)[:120]}"]
    A, B = np.asarray(orig), np.asarray(gen).copy()
    log = []
    for L in labels:
        name = L.get("name", "label")
        lib_i = L.get("library")
        is_lib = isinstance(lib_i, int) and 1 <= lib_i <= len(library)
        miss = " [" + LIB_MISS + "]" if is_lib else ""
        box_b = get_box(L, "box_b", "box_2d_b")
        if not box_b:
            continue
        qb = _find_label(B, box_b)
        if qb is None:
            log.append(f"{name}: kept AI version (label outline unclear){miss}")
            continue
        flat = None
        if is_lib:
            li = np.asarray(library[lib_i - 1]["image"])
            ql = _quad(li, (0, 0, li.shape[1], li.shape[0]), min_fill=0.15)
            if ql is not None:
                flat = _rectify(li, ql)  # the redraw adapts to the label's shape; the paste fallback checks it
                source = "brand library"
        else:
            box_a = get_box(L, "box_a", "box_2d_a")
            if box_a:
                qa = _quad(A, box_px(box_a, A.shape[1], A.shape[0], grow=0.25))
                if qa is not None:
                    cand = _rectify(A, qa)
                    if _same_shape(cand, qb):  # same shape, so it is the same label
                        flat = cand
                        source = "original photo"
        if flat is None:
            log.append(f"{name}: kept AI version (no clean source){miss}")
            continue
        # preferred: let the image model redraw just the label at large scale, from the real label
        new = _redraw(B, flat, qb)
        if new is None:
            new = _redraw(B, flat, qb)  # the model varies: one more try before falling back
        if new is not None:
            B = new
            log.append(f"{name}: redrawn from {source}")
            continue
        ok = False
        if _same_shape(flat, qb):
            B, ok = _paste(B, flat, qb)
        log.append(f"{name}: replaced from {source}" if ok else f"{name}: could not be replaced{miss}")
    return Image.fromarray(B), log


# ---------------------------------------------------------------- 4. check

CHECK_PROMPT = """You are a strict quality inspector for e-commerce product photos.
IMAGE A is the original phone photo of a real garment. IMAGE B is an AI-made studio flat lay that must show the SAME
garment. Close-ups of A and the brand's real labels (BRAND LIBRARY) may follow; they are the ground truth for details.

Check:
1. Every label/patch/embroidery/print in A is in B at the same place with exactly the same letters, spelling, letter case,
   font style and layout. Flag misspellings, changed fonts, missing text, invented text or logos.
2. Colour, wash/fading, fabric texture, knit or weave pattern match.
3. Construction matches: panels, seams, stitching, pockets (count and shape), zips, buttons, rivets, ribbing, collar.
4. A label partly hidden in A (e.g. by a hanger) may be complete in B if what is visible matches.
5. Nothing is added in B that is not in A. Parts cut off in A may be completed in B if plausible.
6. B is a clean top-down flat lay on a light grey-white background, no hanger.

Answer ONLY with JSON:
{"pass": true/false, "issues": ["short description", ...],
 "fix_instruction": "one precise instruction for the image model to correct all issues, referring to positions"}
pass is true only if there are no label/text issues and no clear product differences.
The brand name on labels is "{brand}"; stylised or embroidered letters that read as "{brand}" are correct."""


def check(orig, gen, details, library, replaced=()):
    parts = [{"text": "IMAGE A (original):"}, img_part(orig), {"text": "IMAGE B (generated):"}, img_part(gen)]
    for desc, c in details:
        parts += [{"text": f"CLOSE-UP FROM A - {desc}:"}, img_part(c, 768)]
    for item in library:
        parts += [{"text": f"BRAND LIBRARY - {item['name']}:"}, img_part(item["image"], 768)]
    note = ""
    if replaced:
        note = ("\nAlready verified: these labels in B were replaced with the real label pixels, so their text is correct "
                "even if it looks soft at this size. Do not report their text: " + "; ".join(replaced))
    parts.append({"text": CHECK_PROMPT.replace("{brand}", getattr(_ctx, "brand", None) or BRAND) + note})
    v = call_json(parts)
    if isinstance(v, list):
        v = v[0] if v else {}
    v.setdefault("pass", False)
    v.setdefault("issues", [])
    return v


# ---------------------------------------------------------------- 5. finishing

CANVAS_W, CANVAS_H = 2000, 3000
MAX_W, MAX_H = 0.80, 0.82
BG_LEFT, BG_RIGHT = 234, 246


def _background():
    ramp = np.linspace(BG_LEFT, BG_RIGHT, CANVAS_W, dtype=np.float32)
    bg = np.repeat(ramp[None, :], CANVAS_H, axis=0)
    return np.clip(np.stack([bg, bg, bg + 1.5], axis=-1), 0, 255).astype(np.uint8)


def finish(im):
    a = np.asarray(im, dtype=np.int16)
    h, w, _ = a.shape
    k = max(4, w // 33)
    bg_row = np.median(np.concatenate([a[:, :k], a[:, -k:]], axis=1), axis=1)[:, None, :]
    diff = np.abs(a - bg_row).max(axis=-1).astype(np.float32)
    alpha = np.clip((diff - 6) / 34, 0, 1)
    mask = Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    ys, xs = np.where(np.asarray(mask) > 128)
    if len(xs) == 0:
        return im
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    pad = int(0.04 * max(x1 - x0, y1 - y0))
    box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    s = min(MAX_W * CANVAS_W / (x1 - x0), MAX_H * CANVAS_H / (y1 - y0))
    crop, mcrop = im.crop(box), mask.crop(box)
    size = (round(crop.width * s), round(crop.height * s))
    crop, mcrop = crop.resize(size, Image.LANCZOS), mcrop.resize(size, Image.LANCZOS)
    canvas = Image.fromarray(_background())
    cx, cy = (x0 + x1) / 2 - box[0], (y0 + y1) / 2 - box[1]
    canvas.paste(crop, (round(CANVAS_W / 2 - cx * s), round(CANVAS_H / 2 - cy * s)), mcrop)
    return canvas


# ---------------------------------------------------------------- orchestration

def process_item(main_path, closeup_paths, refs, library, workdir, tries=3, progress=lambda msg: None, item_id=None,
                 note="", side="front", pair_path=None):
    """Returns dict(status='ok'|'review', result=path, log=[...])."""
    os.makedirs(workdir, exist_ok=True)
    _ctx.item = item_id
    orig = load(main_path)
    progress("labels zoeken")
    details = detail_crops(orig)
    for p in closeup_paths:
        c = load(p)
        c.thumbnail((1024, 1024))
        details.append(("extra close-up supplied by the user", c))
    log, attempts = [], []
    extra = ("Instruction from the team: " + note) if note else ""
    for t in range(1, tries + 1):
        try:
            progress(f"poging {t}: genereren")
            gen = generate(orig, refs, details, library, extra, side,
                           load(pair_path) if pair_path else None)
            gen.save(os.path.join(workdir, f"try{t}_raw.png"))
            progress(f"poging {t}: labels terugplaatsen")
            fixed, lab = fix_labels(orig, gen, library)
            fixed.save(os.path.join(workdir, f"try{t}.png"))
            progress(f"poging {t}: controleren")
            replaced = [l.split(":")[0] for l in lab if "replaced from" in l or "redrawn from" in l]
            verdict = check(orig, fixed, details, library, replaced)
            if any(LIB_MISS in l for l in lab):
                # a label we have a real scan of must be the real one, never the AI's version
                verdict["pass"] = False
                verdict["issues"] = list(verdict.get("issues") or []) + [
                    "Het label uit de merkbibliotheek kon niet worden geplaatst."]
        except (BudgetExceeded, Stopped):
            raise
        except Exception as e:
            log.append({"try": t, "error": str(e)[:300]})
            continue
        log.append({"try": t, "labels": lab, "pass": verdict["pass"], "issues": verdict["issues"]})
        attempts.append((len(verdict["issues"]), t, fixed))
        if verdict["pass"]:
            out = os.path.join(workdir, "result.jpg")
            finish(fixed).save(out, quality=95)
            return {"status": "ok", "result": out, "log": log}
        extra = "\n".join(x for x in [("Instruction from the team: " + note) if note else "",
                                        verdict.get("fix_instruction", "")] if x)
    if not attempts:
        return {"status": "error", "result": None, "log": log}
    _, t, best = min(attempts, key=lambda a: (a[0], a[1]))
    out = os.path.join(workdir, "result.jpg")
    finish(best).save(out, quality=95)
    return {"status": "review", "result": out, "log": log}


VIEWS_PROMPT = """These are {n} phone photos of ONE garment, numbered in order. Classify each photo:
"front" = the whole garment (or most of it) seen from the front, "back" = the whole garment seen from the back,
"detail" = a close-up of a label, button, pocket, fabric or other detail.
Pick at most one front and one back: if several qualify, choose the most complete, least cropped one; the rest are "detail".
Return ONLY JSON: {{"views": ["front" | "back" | "detail", ...]}} with exactly {n} entries in photo order."""


def classify_views(paths):
    """Split one item's photos into front, back and close-ups. Falls back to: first photo = front."""
    if len(paths) < 2:
        return paths[0], None, list(paths[1:])
    parts = []
    for i, p in enumerate(paths, 1):
        parts += [{"text": f"PHOTO {i}:"}, img_part(load(p), 640)]
    parts.append({"text": VIEWS_PROMPT.format(n=len(paths))})
    try:
        d = call_json(parts)
        views = (d[0] if isinstance(d, list) else d).get("views") or []
    except BudgetExceeded:
        raise
    except Exception:
        views = []
    if len(views) != len(paths) or views.count("front") != 1 or views.count("back") > 1:
        if len(views) == len(paths) and views.count("front") == 0 and views.count("back") == 1:
            pass  # only a back photo; treat the back as main below
        else:
            return paths[0], None, list(paths[1:])
    front = next((p for p, v in zip(paths, views) if v == "front"), None)
    back = next((p for p, v in zip(paths, views) if v == "back"), None)
    if front is None:
        front, back = back, None
    rest = [p for p in paths if p not in (front, back)]
    return front, back, rest


GROUP_PROMPT = """These {n} numbered photos were uploaded together. They show one or more garments: whole views
(front or back) and close-ups of details such as labels, buttons, pockets or fabric.
Group the photos by garment: every close-up goes with the garment it belongs to (match fabric, colour, pattern,
labels and construction). A garment's front and back belong together. Photos of different garments never share a group.
Return ONLY JSON: {{"groups": [[photo numbers], ...]}} using every number from 1 to {n} exactly once."""


def group_photos(paths):
    """Split loose photos into garments. Falls back to one garment per photo if the answer is unusable."""
    if len(paths) < 2:
        return [list(paths)]
    parts = []
    for i, p in enumerate(paths, 1):
        parts += [{"text": f"PHOTO {i}:"}, img_part(load(p), 512)]
    parts.append({"text": GROUP_PROMPT.format(n=len(paths))})
    try:
        d = call_json(parts)
        groups = (d[0] if isinstance(d, list) else d).get("groups") or []
        flat = [int(x) for g in groups for x in g]
        if sorted(flat) != list(range(1, len(paths) + 1)):
            raise ValueError("incomplete grouping")
        return [[paths[int(x) - 1] for x in g] for g in groups if g]
    except BudgetExceeded:
        raise
    except Exception:
        return [[p] for p in paths]
