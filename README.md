# AICHE Flatlays

Web app for the team: drag in phone photos, get consistent studio flatlays with the real labels.

## How it works
1. **Upload**: one folder per garment. The first photo (by name) is the overview, the others are close-ups. Loose photos each become their own item.
2. **Generate**: Gemini (Nano Banana Pro) makes the flatlay, using the style references in `app/static/refs`, close-ups of the labels, and the **brand library**.
3. **Labels**: flat labels and patches are replaced with real pixels, from the brand library when it has a match, otherwise from the original photo.
4. **Check**: a second Gemini model compares the result with the original. If it fails, the item is retried with a targeted fix (3 tries by default). Items that never pass go to "Check even".
5. **Finish**: every image is placed on the same 2000×3000 canvas with the same background and margins.

## Deploy on Railway
1. Create a new project on railway.com, choose *Deploy from GitHub repo*, and pick this repo.
2. Add a **Volume** to the service, mounted at `/data`.
3. Set these variables:

| Variable | Value |
|---|---|
| `GEMINI_API_KEY` | key from aistudio.google.com |
| `SECRET_KEY` | a long random string |
| `DATA_DIR` | `/data` |
| `BASE_URL` | the Railway URL, e.g. `https://aiche-flatlays.up.railway.app` |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | see below |
| `ALLOWED_DOMAIN` | `aiche.world` |
| `WORKERS` (optional) | items processed at once, default 8 |
| `TRIES` (optional) | attempts per item, default 3 |

## Google login
In Google Cloud Console (same Google Workspace), go to *APIs & Services → Credentials → Create credentials → OAuth client ID*:
- Type: Web application
- Authorized redirect URI: `<BASE_URL>/auth/callback`
- On the consent screen choose **Internal**, so only accounts of your own domain can sign in.

The app also checks that the account belongs to `ALLOWED_DOMAIN`.

## Local run
```
pip install -r requirements.txt
GEMINI_API_KEY=... DEV_LOGIN=1 uvicorn app.server:app --reload
# open http://localhost:8000/auth/dev
```
`DEV_LOGIN=1` skips Google. Never set it in production.
