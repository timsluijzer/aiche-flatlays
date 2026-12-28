"""Flatlay web app: team login, drag-and-drop batches, brand library, results + zip."""
import base64
import io
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from itsdangerous import BadSignature, URLSafeTimedSerializer

from . import collection, pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA_DIR", os.path.join(HERE, "..", "data"))
WORKERS = int(os.environ.get("WORKERS", "3"))  # each item holds several full-size images in memory
TRIES = int(os.environ.get("TRIES", "2"))  # a third try rarely fixed what two could not, and costs minutes
SECRET = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif")
os.makedirs(os.path.join(DATA, "uploads"), exist_ok=True)
os.makedirs(os.path.join(DATA, "library"), exist_ok=True)
os.makedirs(os.path.join(DATA, "collections"), exist_ok=True)

app = FastAPI()
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")
signer = URLSafeTimedSerializer(SECRET, salt="session")
pool = ThreadPoolExecutor(WORKERS)
db_lock = threading.Lock()


# ------------------------------------------------------------------ database

def db():
    con = sqlite3.connect(os.path.join(DATA, "app.db"), check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


CON = db()
CON.executescript("""
CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, name TEXT, owner TEXT, created REAL);
CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, batch TEXT, name TEXT, main TEXT, closeups TEXT,
  status TEXT, progress TEXT, result TEXT, log TEXT, created REAL);
CREATE TABLE IF NOT EXISTS library (id TEXT PRIMARY KEY, name TEXT, note TEXT, path TEXT, created REAL);
CREATE TABLE IF NOT EXISTS usage (ts REAL, item TEXT, batch TEXT, model TEXT, cost REAL);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS collections (id TEXT PRIMARY KEY, season TEXT, name TEXT, filename TEXT, xlsx TEXT,
  sheet TEXT, created REAL);
CREATE TABLE IF NOT EXISTS styles (id INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT, row INTEGER, no TEXT,
  name TEXT, category TEXT, color TEXT, style_number TEXT, drawing TEXT);
""")
# columns added after the first release
for table, col in [("batches", "collection TEXT"), ("items", "style INTEGER"), ("items", "match TEXT"),
                   ("items", "note TEXT"), ("items", "cands TEXT"), ("items", "why TEXT"),
                   ("items", "back TEXT"), ("items", "result_back TEXT"), ("items", "st_front TEXT"),
                   ("items", "st_back TEXT"), ("items", "views INTEGER"),
                   ("batches", "grouping INTEGER"), ("batches", "ws TEXT"), ("library", "ws TEXT"),
                   ("collections", "ws TEXT"), ("usage", "ws TEXT")]:
    try:
        CON.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
    except sqlite3.OperationalError:
        pass


def q(sql, args=(), one=False):
    with db_lock:
        cur = CON.execute(sql, args)
        CON.commit()
        rows = cur.fetchall()
    return (rows[0] if rows else None) if one else rows


# workspaces: one per brand, each with its own batches, library, collections, costs and limit
CON.executescript("""
CREATE TABLE IF NOT EXISTS workspaces (id TEXT PRIMARY KEY, name TEXT, brand TEXT, limit_usd REAL, created REAL);
CREATE TABLE IF NOT EXISTS members (email TEXT, ws TEXT, role TEXT, added REAL, PRIMARY KEY (email, ws));
CREATE TABLE IF NOT EXISTS trials (token TEXT PRIMARY KEY, ws TEXT, max_items INTEGER, used INTEGER, created REAL);
""")
HOME_WS = "aiche"
NEW_WS_LIMIT = float(os.environ.get("NEW_WORKSPACE_LIMIT_USD", "25"))
if not q("SELECT 1 FROM workspaces WHERE id=?", (HOME_WS,), one=True):
    _old = q("SELECT value FROM settings WHERE key='monthly_limit'", one=True)
    q("INSERT INTO workspaces VALUES (?,?,?,?,?)", (HOME_WS, "AICHE", os.environ.get("BRAND_NAME", "AICHE"),
      float(_old["value"]) if _old else float(os.environ.get("MONTHLY_LIMIT_USD", "100")), time.time()))
for _t in ("batches", "library", "collections"):
    q(f"UPDATE {_t} SET ws=? WHERE ws IS NULL", (HOME_WS,))
q("UPDATE usage SET ws=(SELECT b.ws FROM batches b WHERE b.id=usage.batch) WHERE ws IS NULL AND batch IS NOT NULL")
q("UPDATE usage SET ws=? WHERE ws IS NULL", (HOME_WS,))


GOOGLE_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
GOOGLE_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")
DOMAIN = os.environ.get("ALLOWED_DOMAIN", "aiche.world").lower()
# admins create workspaces and set their limits; default: everyone with an address on the home domain
ADMINS = {e.strip().lower() for e in os.environ.get("ADMIN_EMAILS", "").split(",") if e.strip()}
BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000").rstrip("/")
DEV_LOGIN = os.environ.get("DEV_LOGIN") == "1"  # local testing only


# ------------------------------------------------------------------ auth (Google; home domain or invited)

def is_admin(email):
    return email in ADMINS if ADMINS else email.endswith("@" + DOMAIN)


def memberships(email):
    """Workspaces this address may open, with its role in each."""
    if is_admin(email):
        return [{"id": r["id"], "name": r["name"], "role": "owner"}
                for r in q("SELECT id, name FROM workspaces ORDER BY id!=?, name", (HOME_WS,))]
    out = [{"id": r["id"], "name": r["name"], "role": r["role"]} for r in q(
        "SELECT w.id, w.name, m.role FROM members m JOIN workspaces w ON w.id=m.ws WHERE m.email=? ORDER BY w.name",
        (email,))]
    if email.endswith("@" + DOMAIN) and not any(m["id"] == HOME_WS for m in out):
        w = q("SELECT name FROM workspaces WHERE id=?", (HOME_WS,), one=True)
        out.insert(0, {"id": HOME_WS, "name": w["name"], "role": "owner"})
    return out


def current_user(request: Request):
    tok = request.cookies.get("session")
    if not tok:
        raise HTTPException(401)
    try:
        email = signer.loads(tok, max_age=60 * 60 * 24 * 30)
    except BadSignature:
        raise HTTPException(401)
    ms = memberships(email)
    if not ms:
        raise HTTPException(401)  # invitation was withdrawn
    pick = next((m for m in ms if m["id"] == request.cookies.get("ws")), ms[0])
    tr = q("SELECT max_items, used FROM trials WHERE ws=?", (pick["id"],), one=True) if email.startswith("proef:") else None
    return {"email": email, "ws": pick["id"], "role": pick["role"], "admin": is_admin(email), "workspaces": ms,
            "trial": dict(tr) if tr else None}


def take_slots(ws, n):
    """Trial workspaces may make a fixed number of items; returns how many of n may still start."""
    with db_lock:
        r = CON.execute("SELECT max_items, used FROM trials WHERE ws=?", (ws,)).fetchone()
        if not r:
            return n
        k = max(0, min(n, r["max_items"] - r["used"]))
        CON.execute("UPDATE trials SET used=used+? WHERE ws=?", (k, ws))
        CON.commit()
    return k


def need_owner(u):
    if u["role"] != "owner":
        raise HTTPException(403, "Alleen de beheerder van deze workspace kan dit.")


def need_admin(u):
    if not u["admin"]:
        raise HTTPException(403, "Alleen AICHE kan dit.")


@app.exception_handler(401)
async def unauth(request: Request, exc):
    if request.url.path.startswith("/api") or request.url.path.startswith("/files"):
        return JSONResponse({"error": "login"}, status_code=401)
    return RedirectResponse("/login")


@app.get("/login", response_class=HTMLResponse)
def login_page():
    return open(os.path.join(HERE, "static", "login.html")).read()


def _session_response(email):
    r = RedirectResponse("/", status_code=303)
    r.set_cookie("session", signer.dumps(email), httponly=True, samesite="lax",
                 secure=BASE_URL.startswith("https"), max_age=60 * 60 * 24 * 30)
    return r


@app.get("/auth/google")
def google_start():
    state = secrets.token_urlsafe(16)
    params = urllib.parse.urlencode({
        "client_id": GOOGLE_ID, "redirect_uri": BASE_URL + "/auth/callback", "response_type": "code",
        "scope": "openid email", "state": state, "prompt": "select_account"})
    r = RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + params)
    r.set_cookie("oauth_state", state, httponly=True, samesite="lax", max_age=600, secure=BASE_URL.startswith("https"))
    return r


@app.get("/auth/callback")
def google_callback(request: Request, code: str = "", state: str = ""):
    if not code or not state or state != request.cookies.get("oauth_state"):
        return RedirectResponse("/login?fout=1")
    data = urllib.parse.urlencode({"code": code, "client_id": GOOGLE_ID, "client_secret": GOOGLE_SECRET,
                                   "redirect_uri": BASE_URL + "/auth/callback",
                                   "grant_type": "authorization_code"}).encode()
    try:
        with urllib.request.urlopen("https://oauth2.googleapis.com/token", data=data, timeout=20) as r:
            tok = json.load(r)
        # id_token came straight from Google over TLS; its payload can be read directly
        payload = tok["id_token"].split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except Exception:
        return RedirectResponse("/login?fout=1")
    email = str(claims.get("email", "")).lower()
    if claims.get("aud") != GOOGLE_ID or not claims.get("email_verified"):
        return RedirectResponse("/login?fout=1")
    if not memberships(email):
        return RedirectResponse("/login?fout=uitnodiging")
    return _session_response(email)


@app.get("/auth/dev")
def dev_login(email: str = ""):
    if not DEV_LOGIN:
        raise HTTPException(404)
    email = (email or "test@" + DOMAIN).lower()
    if not memberships(email):
        return RedirectResponse("/login?fout=uitnodiging")
    return _session_response(email)


@app.get("/t/{token}")
def trial_link(token: str):
    """A trial link: no Google login, straight into its own empty workspace."""
    if not q("SELECT 1 FROM trials WHERE token=?", (token,), one=True):
        return RedirectResponse("/login?fout=proef")
    r = _session_response("proef:" + token)
    r.set_cookie("ws", q("SELECT ws FROM trials WHERE token=?", (token,), one=True)["ws"], httponly=True,
                 samesite="lax", secure=BASE_URL.startswith("https"), max_age=60 * 60 * 24 * 30)
    return r


@app.post("/logout")
def logout():
    r = RedirectResponse("/login", status_code=303)
    r.delete_cookie("session")
    r.delete_cookie("ws")
    return r


@app.get("/", response_class=HTMLResponse)
def index(u=Depends(current_user)):
    return open(os.path.join(HERE, "static", "index.html")).read()


@app.get("/api/me")
def me(u=Depends(current_user)):
    w = q("SELECT * FROM workspaces WHERE id=?", (u["ws"],), one=True)
    return dict(u, name=w["name"], brand=w["brand"])


@app.post("/api/workspace/switch")
def switch_ws(ws: str = Form(...), u=Depends(current_user)):
    if not any(m["id"] == ws for m in u["workspaces"]):
        raise HTTPException(404)
    r = JSONResponse({"ok": True})
    r.set_cookie("ws", ws, httponly=True, samesite="lax", secure=BASE_URL.startswith("https"), max_age=60 * 60 * 24 * 365)
    return r


@app.post("/api/workspace")
def edit_ws(name: str = Form(...), brand: str = Form(""), u=Depends(current_user)):
    need_owner(u)
    if not name.strip():
        raise HTTPException(400, "Naam is leeg")
    q("UPDATE workspaces SET name=?, brand=? WHERE id=?", (name.strip()[:60], (brand.strip() or name.strip())[:60], u["ws"]))
    return {"ok": True}


def norm_email(e):
    e = e.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", e):
        raise HTTPException(400, "Geen geldig e-mailadres")
    return e


@app.get("/api/team")
def team(u=Depends(current_user)):
    rows = [dict(r) for r in q("SELECT email, role, added FROM members WHERE ws=? AND email NOT LIKE 'proef:%' ORDER BY added",
                               (u["ws"],))]
    return {"members": rows, "home": u["ws"] == HOME_WS, "domain": DOMAIN}


@app.post("/api/team")
def invite(email: str = Form(...), role: str = Form("member"), u=Depends(current_user)):
    need_owner(u)
    email = norm_email(email)
    role = "owner" if role == "owner" else "member"
    q("INSERT INTO members VALUES (?,?,?,?) ON CONFLICT(email, ws) DO UPDATE SET role=excluded.role",
      (email, u["ws"], role, time.time()))
    return {"ok": True}


@app.delete("/api/team/{email}")
def remove_member(email: str, u=Depends(current_user)):
    need_owner(u)
    if email.lower() == u["email"]:
        raise HTTPException(400, "Je kunt jezelf niet verwijderen.")
    q("DELETE FROM members WHERE email=? AND ws=?", (email.lower(), u["ws"]))
    return {"ok": True}


def slug(name):
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "merk"
    s, k = base, 2
    while q("SELECT 1 FROM workspaces WHERE id=?", (s,), one=True):
        s, k = f"{base}-{k}", k + 1
    return s


@app.get("/api/admin/workspaces")
def admin_workspaces(u=Depends(current_user)):
    need_admin(u)
    m = month_start()
    return [dict(dict(r), url=f"{BASE_URL}/t/{r['token']}" if r["token"] else None) for r in q("""SELECT w.id, w.name, w.brand, w.limit_usd, w.created,
        (SELECT COALESCE(SUM(cost),0) FROM usage WHERE ws=w.id AND ts>=?) month,
        (SELECT COUNT(*) FROM members WHERE ws=w.id) members,
        (SELECT COUNT(*) FROM items i JOIN batches b ON b.id=i.batch WHERE b.ws=w.id) items,
        (SELECT token FROM trials WHERE ws=w.id) token, (SELECT max_items FROM trials WHERE ws=w.id) max_items
        FROM workspaces w ORDER BY w.id!=?, w.created""", (m, HOME_WS))]


@app.post("/api/admin/workspaces")
def create_ws(name: str = Form(...), owner: str = Form(""), limit: float = Form(NEW_WS_LIMIT), u=Depends(current_user)):
    need_admin(u)
    if not name.strip():
        raise HTTPException(400, "Naam is leeg")
    if limit < 0:
        raise HTTPException(400, "Limiet moet positief zijn")
    wid = slug(name)
    q("INSERT INTO workspaces VALUES (?,?,?,?,?)", (wid, name.strip()[:60], name.strip()[:60], limit, time.time()))
    if owner.strip():
        q("INSERT OR REPLACE INTO members VALUES (?,?,?,?)", (norm_email(owner), wid, "owner", time.time()))
    return {"id": wid}


@app.post("/api/admin/trials")
def create_trial(name: str = Form(...), items: int = Form(2), limit: float = Form(5), u=Depends(current_user)):
    need_admin(u)
    if not name.strip() or items < 1 or limit < 0:
        raise HTTPException(400, "Vul een naam en een aantal items in")
    wid = slug(name)
    q("INSERT INTO workspaces VALUES (?,?,?,?,?)", (wid, name.strip()[:60], name.strip()[:60], limit, time.time()))
    token = secrets.token_urlsafe(18)
    q("INSERT INTO trials VALUES (?,?,?,?,?)", (token, wid, items, 0, time.time()))
    q("INSERT INTO members VALUES (?,?,?,?)", ("proef:" + token, wid, "member", time.time()))
    return {"id": wid, "url": f"{BASE_URL}/t/{token}"}


@app.post("/api/admin/workspaces/{wid}/limit")
def set_ws_limit(wid: str, limit: float = Form(...), u=Depends(current_user)):
    need_admin(u)
    if limit < 0:
        raise HTTPException(400, "Limiet moet positief zijn")
    q("UPDATE workspaces SET limit_usd=? WHERE id=?", (limit, wid))
    resume_paused(wid)
    return {"ok": True}


# ------------------------------------------------------------------ costs and monthly limit

def month_start(now=None):
    t = time.localtime(now or time.time())
    return time.mktime((t.tm_year, t.tm_mon, 1, 0, 0, 0, 0, 0, -1))


def day_start(now=None):
    t = time.localtime(now or time.time())
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


def monthly_limit(ws):
    r = q("SELECT limit_usd FROM workspaces WHERE id=?", (ws,), one=True)
    return r["limit_usd"] if r and r["limit_usd"] is not None else NEW_WS_LIMIT


def spent_since(ts, ws):
    r = q("SELECT COALESCE(SUM(cost),0) c FROM usage WHERE ts>=? AND ws=?", (ts, ws), one=True)
    return r["c"]


def use_ws(ws):
    """Tell the pipeline (this worker thread) whose budget and brand it works for."""
    w = q("SELECT brand FROM workspaces WHERE id=?", (ws,), one=True)
    pipeline._ctx.ws = ws
    pipeline._ctx.brand = (w["brand"] if w else "") or ""


def record_usage(item_id, model, cost):
    batch = None
    if item_id:
        r = q("SELECT batch FROM items WHERE id=?", (item_id,), one=True)
        batch = r["batch"] if r else None
    q("INSERT INTO usage (ts, item, batch, model, cost, ws) VALUES (?,?,?,?,?,?)",
      (time.time(), item_id, batch, model, cost, getattr(pipeline._ctx, "ws", None) or HOME_WS))


def check_budget():
    ws = getattr(pipeline._ctx, "ws", None) or HOME_WS
    if spent_since(month_start(), ws) >= monthly_limit(ws):
        raise pipeline.BudgetExceeded("Maandlimiet bereikt")


pipeline.usage_hook = record_usage
pipeline.budget_check = check_budget


@app.get("/api/costs")
def costs(u=Depends(current_user)):
    m = month_start()
    ws = u["ws"]
    per_batch = [dict(r) for r in q("""SELECT b.id, b.name, COALESCE(SUM(u.cost),0) cost, COUNT(DISTINCT i.id) items
        FROM batches b JOIN items i ON i.batch=b.id LEFT JOIN usage u ON u.item=i.id
        WHERE b.created>=? AND b.ws=? GROUP BY b.id ORDER BY b.created DESC""", (m, ws))]
    return {"today": spent_since(day_start(), ws), "month": spent_since(m, ws), "limit": monthly_limit(ws),
            "per_batch": per_batch, "can_set": u["admin"]}


def resume_paused(ws):
    """Restart items that the monthly limit had paused, once there is room again."""
    if spent_since(month_start(), ws) < monthly_limit(ws):
        for r in q("SELECT i.id FROM items i JOIN batches b ON b.id=i.batch WHERE i.status='paused' AND b.ws=?", (ws,)):
            q("UPDATE items SET status='queued', progress='in de wachtrij' WHERE id=?", (r["id"],))
            pool.submit(run_item, r["id"])


@app.post("/api/settings/limit")
def set_limit(limit: float = Form(...), u=Depends(current_user)):
    return set_ws_limit(u["ws"], limit, u)


# ------------------------------------------------------------------ brand library

def library_items(ws):
    out = []
    for r in q("SELECT * FROM library WHERE ws=? ORDER BY created", (ws,)):
        try:
            out.append({"name": r["name"], "note": r["note"] or "", "image": pipeline.load(r["path"])})
        except Exception:
            pass
    return out


@app.get("/api/library")
def get_library(u=Depends(current_user)):
    return [{"id": r["id"], "name": r["name"], "note": r["note"]}
            for r in q("SELECT * FROM library WHERE ws=? ORDER BY created", (u["ws"],))]


@app.post("/api/library")
async def add_library(name: str = Form(...), note: str = Form(""), file: UploadFile = File(...), u=Depends(current_user)):
    lid = uuid.uuid4().hex[:12]
    ext = os.path.splitext(file.filename or "")[1].lower() or ".jpg"
    path = os.path.join(DATA, "library", lid + ext)
    with open(path, "wb") as f:
        f.write(await file.read())
    try:
        pipeline.load(path)
    except Exception:
        os.remove(path)
        raise HTTPException(400, "Geen geldige afbeelding")
    q("INSERT INTO library (id, name, note, path, created, ws) VALUES (?,?,?,?,?,?)",
      (lid, name.strip(), note.strip(), path, time.time(), u["ws"]))
    return {"id": lid}


@app.delete("/api/library/{lid}")
def del_library(lid: str, u=Depends(current_user)):
    r = q("SELECT path FROM library WHERE id=? AND ws=?", (lid, u["ws"]), one=True)
    if r:
        q("DELETE FROM library WHERE id=?", (lid,))
        try:
            os.remove(r["path"])
        except OSError:
            pass
    return {"ok": True}


@app.get("/files/library/{lid}")
def library_file(lid: str, u=Depends(current_user)):
    r = q("SELECT path FROM library WHERE id=? AND ws=?", (lid, u["ws"]), one=True)
    if not r:
        raise HTTPException(404)
    return FileResponse(r["path"])


# ------------------------------------------------------------------ batches

def style_refs():
    d = os.path.join(HERE, "static", "refs")
    return [pipeline.load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXT)]


RANK = {"ok": 0, "review": 1, "error": 2}


def combined(*states):
    states = [x for x in states if x]
    return max(states, key=lambda x: RANK.get(x, 3)) if states else "error"


def run_item(item_id, sides=("front", "back")):
    it = q("SELECT i.*, b.ws FROM items i JOIN batches b ON b.id=i.batch WHERE i.id=?", (item_id,), one=True)
    if not it:
        return
    ws = it["ws"]
    use_ws(ws)
    q("UPDATE items SET status='running', progress='starten' WHERE id=?", (item_id,))
    def setp(m):
        if not q("SELECT 1 FROM items WHERE id=?", (item_id,), one=True):
            raise pipeline.Stopped()
        q("UPDATE items SET progress=? WHERE id=?", (m, item_id))
    try:
        pipeline._ctx.item = item_id
        if not it["views"]:
            # one folder may hold front, back and close-ups in any order
            setp("voor- en achterkant herkennen")
            front, back, rest = pipeline.classify_views([it["main"]] + json.loads(it["closeups"]))
            q("UPDATE items SET main=?, back=?, closeups=?, views=1 WHERE id=?", (front, back, json.dumps(rest), item_id))
            it = q("SELECT * FROM items WHERE id=?", (item_id,), one=True)
        log = [l for l in json.loads(it["log"] or "[]") if l.get("side") not in sides and "error" not in l]
        work = os.path.join(DATA, "work", item_id)
        closeups = json.loads(it["closeups"])
        for side in sides:
            src = it["main"] if side == "front" else it["back"]
            if not src:
                continue
            pair = it["result"] if side == "back" and it["result"] and os.path.exists(it["result"]) else None
            res = pipeline.process_item(
                src, closeups, style_refs(), library_items(ws), os.path.join(work, side), tries=TRIES,
                progress=lambda m, side=side: setp(("achterkant: " if side == "back" else ("voorkant: " if it["back"] else "")) + m),
                item_id=item_id, note=it["note"] or "", side=side, pair_path=pair)
            log += [dict(l, side=side) for l in res["log"]]
            # the volume is small: keep only the finished photo, not every attempt
            sdir = os.path.join(work, side)
            for f in os.listdir(sdir) if os.path.isdir(sdir) else []:
                if os.path.join(sdir, f) != res["result"]:
                    try:
                        os.remove(os.path.join(sdir, f))
                    except OSError:
                        pass
            col, st = ("result", "st_front") if side == "front" else ("result_back", "st_back")
            q(f"UPDATE items SET {col}=?, {st}=?, log=? WHERE id=?", (res["result"], res["status"], json.dumps(log), item_id))
            it = q("SELECT * FROM items WHERE id=?", (item_id,), one=True)
        status = combined(it["st_front"], it["st_back"] if it["back"] else None)
        q("UPDATE items SET status=?, progress='' WHERE id=?", (status, item_id))
        if it["result"] and it["match"] != "hand":
            match_item(item_id)
    except pipeline.BudgetExceeded:
        q("UPDATE items SET status='paused', progress='maandlimiet bereikt' WHERE id=?", (item_id,))
    except pipeline.Stopped:
        pass
    except Exception as e:
        q("UPDATE items SET status='error', progress=?, log=? WHERE id=?",
          (str(e)[:200], json.dumps([{"error": str(e)[:500]}]), item_id))


def styles_of(cid):
    return [dict(r) for r in q("SELECT * FROM styles WHERE collection=? ORDER BY row", (cid,))]


def match_item(item_id):
    """Link a finished item to its row in the collection Excel: folder name first, else the drawings."""
    it = q("SELECT i.*, b.collection, b.ws FROM items i JOIN batches b ON b.id=i.batch WHERE i.id=?", (item_id,), one=True)
    if not it or not it["collection"] or it["match"] == "hand":
        return
    use_ws(it["ws"])
    styles = styles_of(it["collection"])
    if not styles:
        return
    s = collection.match_by_name(it["name"], styles)
    how, why, cands = "naam", "Mapnaam lijkt op de productnaam.", []
    if not s:
        q("UPDATE items SET progress='koppelen aan Excel' WHERE id=?", (item_id,))
        pipeline._ctx.item = item_id
        try:
            s, sure, why, cands = collection.match_by_drawing(
                it["result"], styles, it["main"], json.loads(it["closeups"]),
                back_path=it["result_back"] if it["result_back"] and os.path.exists(it["result_back"]) else it["back"])
        except pipeline.BudgetExceeded:
            raise
        except Exception:
            s, sure, why, cands = None, False, "", []
        how = "tekening" if sure else "twijfel"
    # an automatic match is only a proposal; the team confirms it (match='hand')
    q("UPDATE items SET style=?, match=?, why=?, cands=?, progress='' WHERE id=?",
      (s["id"] if s else None, how if s else None, why, json.dumps(cands), item_id))


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80] or "item"


@app.post("/api/batches")
async def create_batch(request: Request, u=Depends(current_user)):
    """multipart: files[] with paths[] (relative path, 'map/foto.jpg' groups photos into one item)."""
    if spent_since(month_start(), u["ws"]) >= monthly_limit(u["ws"]):
        raise HTTPException(400, "De maandlimiet van deze workspace is bereikt.")
    form = await request.form()
    files, paths = form.getlist("files"), form.getlist("paths")
    if not files:
        raise HTTPException(400, "Geen foto's")
    bid = uuid.uuid4().hex[:12]
    bdir = os.path.join(DATA, "uploads", bid)
    os.makedirs(bdir)
    groups, loose = {}, []
    for i, f in enumerate(files):
        rel = paths[i] if i < len(paths) and paths[i] else f.filename
        parts = [p for p in rel.replace("\\", "/").split("/") if p]
        if not parts[-1].lower().endswith(IMG_EXT) or parts[-1].startswith("."):
            continue
        # photos in the same (deepest) folder form one item; loose photos are grouped by the AI afterwards
        dst = os.path.join(bdir, uuid.uuid4().hex[:8] + "_" + safe(parts[-1]))
        with open(dst, "wb") as out:
            out.write(await f.read())
        if len(parts) > 1:
            groups.setdefault("/".join(parts[:-1]), []).append((parts[-1].lower(), dst))
        else:
            loose.append((parts[-1].lower(), dst))
    if not groups and not loose:
        raise HTTPException(400, "Geen foto's gevonden (jpg, png, heic)")
    if u["trial"] and u["trial"]["used"] >= u["trial"]["max_items"]:
        raise HTTPException(400, f"De proef is op: je hebt al {u['trial']['max_items']} items gemaakt.")
    name = form.get("name") or time.strftime("Batch %d-%m %H:%M")
    cid = form.get("collection") or None
    if cid and not q("SELECT id FROM collections WHERE id=? AND ws=?", (cid, u["ws"]), one=True):
        cid = None
    q("INSERT INTO batches (id, name, owner, created, collection, ws) VALUES (?,?,?,?,?,?)",
      (bid, name, u["email"], time.time(), cid, u["ws"]))
    keys = sorted(groups)
    keys = keys[:take_slots(u["ws"], len(keys))]
    for key in keys:
        photos = sorted(groups[key])
        add_item(bid, os.path.splitext(key.split("/")[-1])[0], [p for _, p in photos])
    if loose:
        loose.sort()  # phone names are in shooting order, so one garment's photos are next to each other
        q("UPDATE batches SET grouping=1 WHERE id=?", (bid,))
        pool.submit(group_loose, bid, [p for _, p in loose], [n for n, _ in loose], u["ws"])
    return {"id": bid, "items": len(keys)}


def add_item(bid, name, photos):
    iid = uuid.uuid4().hex[:12]
    q("INSERT INTO items (id, batch, name, main, closeups, status, progress, result, log, created) "
      "VALUES (?,?,?,?,?,?,?,?,?,?)",
      (iid, bid, name, photos[0], json.dumps(photos[1:]), "queued", "in de wachtrij", None, "[]", time.time()))
    pool.submit(run_item, iid)


def group_loose(bid, paths, names, ws):
    """Loose photos: let the AI decide which belong to the same garment (in chunks of consecutive photos)."""
    try:
        use_ws(ws)
        pipeline._ctx.item = None
        name_of = dict(zip(paths, names))
        for start in range(0, len(paths), 20):
            for g in pipeline.group_photos(paths[start:start + 20]):
                if take_slots(ws, 1):
                    add_item(bid, os.path.splitext(name_of[g[0]])[0], g)
    except pipeline.BudgetExceeded:
        for p, n in zip(paths, names):
            if take_slots(ws, 1):
                add_item(bid, os.path.splitext(n)[0], [p])
    finally:
        q("UPDATE batches SET grouping=0 WHERE id=?", (bid,))


def own_item(iid, u):
    it = q("SELECT i.* FROM items i JOIN batches b ON b.id=i.batch WHERE i.id=? AND b.ws=?", (iid, u["ws"]), one=True)
    if not it:
        raise HTTPException(404)
    return it


def own_batch(bid, u):
    b = q("SELECT * FROM batches WHERE id=? AND ws=?", (bid, u["ws"]), one=True)
    if not b:
        raise HTTPException(404)
    return b


@app.delete("/api/items/{iid}")
def delete_item(iid: str, u=Depends(current_user)):
    own_item(iid, u)
    q("DELETE FROM items WHERE id=?", (iid,))  # a running job finds its item gone and its updates touch nothing
    return {"ok": True}


@app.get("/api/batches")
def list_batches(u=Depends(current_user)):
    rows = q("""SELECT b.*, COUNT(i.id) n, SUM(i.status='ok') ok, SUM(i.status='review') review,
                SUM(i.status IN ('queued','running')) busy, SUM(i.status='error') err,
                SUM(i.status='paused') paused
                FROM batches b LEFT JOIN items i ON i.batch=b.id WHERE b.ws=?
                GROUP BY b.id ORDER BY b.created DESC LIMIT 100""", (u["ws"],))
    return [dict(r) for r in rows]


@app.get("/api/batches/{bid}")
def get_batch(bid: str, u=Depends(current_user)):
    b = own_batch(bid, u)
    items = [{"id": r["id"], "name": r["name"], "status": r["status"], "progress": r["progress"],
              "closeups": len(json.loads(r["closeups"])), "log": json.loads(r["log"] or "[]"),
              "style": r["style"], "match": r["match"], "note": r["note"] or "", "why": r["why"] or "",
              "cands": json.loads(r["cands"] or "[]"), "has_back": bool(r["back"]),
              "st_front": r["st_front"] or (r["status"] if r["result"] else None), "st_back": r["st_back"]}
             for r in q("SELECT * FROM items WHERE batch=? ORDER BY name", (bid,))]
    cost = q("SELECT COALESCE(SUM(cost),0) c FROM usage WHERE batch=?", (bid,), one=True)["c"]
    styles = [{"id": s["id"], "no": s["no"], "name": s["name"], "color": s["color"], "drawing": bool(s["drawing"])}
              for s in styles_of(b["collection"])] if b["collection"] else []
    coll = q("SELECT season, name FROM collections WHERE id=?", (b["collection"],), one=True) if b["collection"] else None
    return {"batch": dict(b), "items": items, "cost": cost, "styles": styles,
            "collection": dict(coll) if coll else None}


@app.delete("/api/batches/{bid}")
def delete_batch(bid: str, u=Depends(current_user)):
    own_batch(bid, u)
    q("DELETE FROM items WHERE batch=?", (bid,))
    q("DELETE FROM batches WHERE id=?", (bid,))
    return {"ok": True}


@app.post("/api/items/{iid}/retry")
def retry(iid: str, note: str = Form(""), side: str = Form("both"), u=Depends(current_user)):
    own_item(iid, u)
    sides = ("front",) if side == "front" else ("back",) if side == "back" else ("front", "back")
    q("UPDATE items SET status='queued', progress='in de wachtrij', note=? WHERE id=?", (note.strip()[:500], iid))
    pool.submit(run_item, iid, sides)
    return {"ok": True}


@app.post("/api/items/{iid}/upload")
async def upload_own(iid: str, file: UploadFile = File(...), side: str = Form("front"), u=Depends(current_user)):
    """The team's own (Photoshop) version replaces the AI result and counts as final."""
    it = own_item(iid, u)
    if it["status"] in ("queued", "running"):
        raise HTTPException(400, "Dit item is nog bezig.")
    d = os.path.join(DATA, "work", iid)
    os.makedirs(d, exist_ok=True)
    raw = os.path.join(d, "own_upload" + (os.path.splitext(file.filename or "")[1].lower() or ".jpg"))
    with open(raw, "wb") as f:
        f.write(await file.read())
    try:
        im = pipeline.load(raw)
    except Exception:
        raise HTTPException(400, "Geen geldige afbeelding")
    out = os.path.join(d, f"own_{int(time.time())}.jpg")
    im.save(out, quality=95)
    side = "back" if side == "back" else "front"
    log = json.loads(it["log"] or "[]") + [{"own_upload": u["email"], "ts": time.time(), "side": side}]
    col, st = ("result", "st_front") if side == "front" else ("result_back", "st_back")
    q(f"UPDATE items SET {col}=?, {st}='ok', progress='', log=? WHERE id=?", (out, json.dumps(log), iid))
    it = q("SELECT * FROM items WHERE id=?", (iid,), one=True)
    q("UPDATE items SET status=? WHERE id=?", (combined(it["st_front"] or it["status"], it["st_back"] if it["back"] else None), iid))
    if not it["style"]:
        pool.submit(match_item, iid)
    return {"ok": True}


@app.post("/api/items/{iid}/approve")
def approve(iid: str, u=Depends(current_user)):
    """The team accepts the photo as it is: 'check even' becomes final, and a proposed Excel link is confirmed."""
    it = own_item(iid, u)
    if it["status"] in ("queued", "running") or not it["result"]:
        raise HTTPException(400, "Dit item is nog niet klaar.")
    log = json.loads(it["log"] or "[]") + [{"approved": u["email"], "ts": time.time()}]
    q("UPDATE items SET status='ok', st_front='ok', st_back=CASE WHEN back IS NOT NULL THEN 'ok' ELSE st_back END, "
      "match=CASE WHEN style IS NOT NULL THEN 'hand' ELSE match END, log=? WHERE id=?", (json.dumps(log), iid))
    return {"ok": True}


@app.post("/api/items/{iid}/style")
def set_style(iid: str, style: str = Form(""), u=Depends(current_user)):
    it = own_item(iid, u)
    sid = int(style) if style.strip().isdigit() else None
    if sid and not q("""SELECT 1 FROM styles s JOIN collections c ON c.id=s.collection JOIN batches b ON b.collection=c.id
                       WHERE s.id=? AND b.id=?""", (sid, it["batch"]), one=True):
        raise HTTPException(400, "Deze regel hoort niet bij de collectie van deze batch.")
    q("UPDATE items SET style=?, match=? WHERE id=?", (sid, "hand" if sid else None, iid))
    return {"ok": True}


# ------------------------------------------------------------------ collections (season Excel)

@app.get("/api/collections")
def list_collections(u=Depends(current_user)):
    rows = q("""SELECT c.id, c.season, c.name, c.filename, c.created, COUNT(s.id) styles,
                (SELECT COUNT(DISTINCT i.style) FROM items i JOIN styles s2 ON s2.id=i.style
                 WHERE s2.collection=c.id AND i.status='ok' AND i.match='hand') done
                FROM collections c LEFT JOIN styles s ON s.collection=c.id WHERE c.ws=?
                GROUP BY c.id ORDER BY c.created DESC""", (u["ws"],))
    return [dict(r) for r in rows]


@app.post("/api/collections")
async def add_collection(file: UploadFile = File(...), u=Depends(current_user)):
    if not (file.filename or "").lower().endswith((".xlsx", ".xlsm")):
        raise HTTPException(400, "Upload de Excel (.xlsx) van het seizoen.")
    cid = uuid.uuid4().hex[:12]
    d = os.path.join(DATA, "collections", cid)
    os.makedirs(d)
    path = os.path.join(d, "source.xlsx")
    with open(path, "wb") as f:
        f.write(await file.read())
    try:
        sheet, season, name, styles = collection.read_excel(path, os.path.join(d, "drawings"))
    except Exception as e:
        raise HTTPException(400, f"Excel niet gelezen: {e}")
    q("INSERT INTO collections (id, season, name, filename, xlsx, sheet, created, ws) VALUES (?,?,?,?,?,?,?,?)",
      (cid, season, name, file.filename, path, sheet, time.time(), u["ws"]))
    for s in styles:
        q("INSERT INTO styles (collection, row, no, name, category, color, style_number, drawing) VALUES (?,?,?,?,?,?,?,?)",
          (cid, s["row"], s["no"], s["name"], s["category"], s["color"], s["style_number"], s["drawing"]))
    return {"id": cid, "season": season, "name": name, "styles": len(styles)}


@app.get("/api/collections/{cid}")
def get_collection(cid: str, u=Depends(current_user)):
    c = q("SELECT * FROM collections WHERE id=? AND ws=?", (cid, u["ws"]), one=True)
    if not c:
        raise HTTPException(404)
    out = []
    for s in styles_of(cid):
        its = q("""SELECT id, status, match, result_back IS NOT NULL has_back FROM items WHERE style=? AND result IS NOT NULL
                   ORDER BY match='hand' DESC, status='ok' DESC, created DESC""",
                (s["id"],))
        out.append({"id": s["id"], "no": s["no"], "name": s["name"], "category": s["category"], "color": s["color"],
                    "drawing": bool(s["drawing"]), "items": [dict(i, has_back=bool(i["has_back"])) for i in its]})
    return {"collection": {k: c[k] for k in ("id", "season", "name", "filename")}, "styles": out}


@app.delete("/api/collections/{cid}")
def del_collection(cid: str, u=Depends(current_user)):
    if not q("SELECT 1 FROM collections WHERE id=? AND ws=?", (cid, u["ws"]), one=True):
        raise HTTPException(404)
    q("UPDATE items SET style=NULL, match=NULL WHERE style IN (SELECT id FROM styles WHERE collection=?)", (cid,))
    q("DELETE FROM styles WHERE collection=?", (cid,))
    q("UPDATE batches SET collection=NULL WHERE collection=?", (cid,))
    q("DELETE FROM collections WHERE id=?", (cid,))
    return {"ok": True}


@app.get("/files/style/{sid}")
def style_drawing(sid: int, u=Depends(current_user)):
    r = q("SELECT s.drawing FROM styles s JOIN collections c ON c.id=s.collection WHERE s.id=? AND c.ws=?",
          (sid, u["ws"]), one=True)
    if not r or not r["drawing"] or not os.path.exists(r["drawing"]):
        raise HTTPException(404)
    return FileResponse(r["drawing"])


@app.get("/files/item/{iid}/{kind}")
def item_file(iid: str, kind: str, u=Depends(current_user)):
    it = own_item(iid, u)
    path = {"result": it["result"], "result_back": it["result_back"], "original": it["main"],
            "original_back": it["back"]}.get(kind)
    if not path or not os.path.exists(path):
        raise HTTPException(404)
    if kind.startswith("original") and path.lower().endswith((".heic", ".heif")):
        im = pipeline.load(path)
        im.thumbnail((1600, 1600))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return StreamingResponse(io.BytesIO(buf.getvalue()), media_type="image/jpeg")
    return FileResponse(path)


@app.get("/api/batches/{bid}/zip")
def batch_zip(bid: str, which: str = "ok", u=Depends(current_user)):
    own_batch(bid, u)
    states = ("ok",) if which == "ok" else ("ok", "review")
    rows = q("""SELECT i.*, s.no s_no, s.name s_name, s.color s_color, s.style_number s_number FROM items i
                LEFT JOIN styles s ON s.id=i.style AND i.match='hand' WHERE i.batch=? AND i.result IS NOT NULL""", (bid,))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for r in rows:
            if r["status"] in states and os.path.exists(r["result"]):
                folder = "" if r["status"] == "ok" else "check-even/"
                if r["s_name"]:
                    parts = [r["s_number"] or r["s_no"].zfill(3), r["s_name"], r["s_color"]]
                    base = safe("_".join(p for p in parts if p).replace(" ", "-"))
                else:
                    base = safe(r["name"])
                for path, suffix in ((r["result"], "_voor" if r["result_back"] else ""), (r["result_back"], "_achter")):
                    if not path or not os.path.exists(path):
                        continue
                    fn, k = f"{folder}{base}{suffix}.jpg", 2
                    while fn in z.namelist():
                        fn, k = f"{folder}{base}{suffix}_{k}.jpg", k + 1
                    z.write(path, fn)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="flatlays-{bid}.zip"'})


# free space taken by attempt files of earlier versions (only the result is ever shown)
_keep = {r["result"] for r in q("SELECT result FROM items WHERE result IS NOT NULL")} | \
        {r["result_back"] for r in q("SELECT result_back FROM items WHERE result_back IS NOT NULL")}
_busy = {r["id"] for r in q("SELECT id FROM items WHERE status IN ('queued','running')")}
for _root, _dirs, _files in os.walk(os.path.join(DATA, "work")):
    if any(b in _root for b in _busy):
        continue
    for _f in _files:
        _p = os.path.join(_root, _f)
        if _f.startswith("try") and _p not in _keep:
            try:
                os.remove(_p)
            except OSError:
                pass

# resume work that was interrupted by a restart, but not forever: an item that was running during
# several restarts may be what brings the server down
q("CREATE TABLE IF NOT EXISTS resumes (item TEXT PRIMARY KEY, n INTEGER)")
for r in q("SELECT id, status FROM items WHERE status IN ('queued','running')"):
    if r["status"] == "running":
        q("INSERT INTO resumes VALUES (?,1) ON CONFLICT(item) DO UPDATE SET n=n+1", (r["id"],))
        n = q("SELECT n FROM resumes WHERE item=?", (r["id"],), one=True)["n"]
        if n > 2:
            q("UPDATE items SET status='error', progress='server herstartte steeds tijdens dit item; probeer opnieuw' WHERE id=?",
              (r["id"],))
            continue
    pool.submit(run_item, r["id"])
