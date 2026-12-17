"""
=====================================================================
 AgriScan AI v3 - Server + Realtime Dashboard
 ESP32-CAM photo bhejta hai -> AI model disease batata hai ->
 result Socket.IO ke zariye dashboard par foran dikhta hai.

 v3 features: Crop selector, Test-Time Augmentation, Grad-CAM heatmap,
              User feedback + training-data export, Telegram alerts

 Local:   python app.py           -> http://localhost:5000
 Cloud:   Dockerfile (Hugging Face Spaces) -> PORT=7860

 Environment variables (optional):
   DEVICE_API_KEY        ESP32 ke liye secret key (khali = koi check nahi)
   ADMIN_PASSWORD        Delete/clear/settings ke liye password (khali = koi check nahi)
   CONFIDENCE_THRESHOLD  default 0.60
   DATA_DIR              database + photos + settings ka folder (default: server folder)
   PORT                  default 5000
=====================================================================
"""
import os
import io
import csv
import json
import time
import sqlite3
import zipfile
import threading
from datetime import datetime, timedelta
from functools import lru_cache

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # Kuch Intel CPUs par oneDNN model ko ~300x dheema kar deta tha

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, request, jsonify, render_template, send_file, send_from_directory, abort
from flask_socketio import SocketIO, emit

from disease_lookup import DiseaseInfo, crop_key
from telegram_alerts import TelegramNotifier
import reports

# ----------------------------- Settings -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", BASE_DIR)
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model", "plant_disease_model.keras"))
LABELS_PATH = os.environ.get("LABELS_PATH", os.path.join(BASE_DIR, "model", "class_names.json"))
INFO_PATH = os.path.join(BASE_DIR, "disease_info.json")
CAPTURE_DIR = os.path.join(DATA_DIR, "captures")
DB_PATH = os.path.join(DATA_DIR, "results.db")
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", 5000))
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", 0.60))
CROP_MATCH_MIN = 0.15     # Crop select ho aur photo us crop jaisi na lage (is se kam) -> uncertain
DEVICE_API_KEY = os.environ.get("DEVICE_API_KEY", "").strip()
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "").strip()
DEVICE_TIMEOUT_SEC = 8
MAX_UPLOAD_MB = 8
UNKNOWN_LABEL = "__unknown__"

os.makedirs(CAPTURE_DIR, exist_ok=True)

# ----------------------------- Model load -----------------------------
if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
    raise SystemExit(
        "\n[ERROR] Model files nahi milin!\n"
        f"  '{MODEL_PATH}'\n  '{LABELS_PATH}'\n"
        "Colab se download ki hui zip ki files 'server/model/' folder mein rakhein.\n")

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    META = json.load(f)
CLASS_NAMES = META["class_names"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMG_SIZE = int(META.get("img_size", 224))

print("[AI] Model load ho raha hai...")
from ai_engine import AIEngine, tf, find_leaf_box, crop_box  # noqa: E402

ENGINE = AIEngine(MODEL_PATH, IMG_SIZE)
if ENGINE.num_classes != len(CLASS_NAMES):
    raise SystemExit("[ERROR] Model aur class_names.json match nahi karte. Dono files ek hi training se honi chahiye.")
print(f"[AI] Speed test: {ENGINE.speed_ms:.0f} ms per photo | Grad-CAM: {'ON' if ENGINE.gradcam_available else 'OFF'}")

INFO = DiseaseInfo(INFO_PATH)
PLANT_DISPLAY = {"Cherry (including sour)": "Cherry", "Corn (maize)": "Corn (Maize)", "Pepper bell": "Bell Pepper"}


@lru_cache(maxsize=None)
def parse_label(raw):
    """'Wheat___Brown_Rust_(Leaf_Rust)' -> plant, disease, healthy, disease_raw"""
    plant_raw, disease_raw = raw.split("___", 1) if "___" in raw else (raw, raw)
    plant = plant_raw.replace("_", " ").replace(",", "").strip()
    plant = PLANT_DISPLAY.get(plant, plant)
    healthy = "healthy" in disease_raw.lower()
    if healthy:
        disease = "Healthy"
    else:
        entry = INFO.lookup(plant_raw, disease_raw)          # library ka saaf naam
        disease = entry["name"] if entry.get("type") != "Unknown" else disease_raw.replace("_", " ").strip()
    return plant, disease, healthy, disease_raw


def info_for(raw_label):
    plant_raw, disease_raw = raw_label.split("___", 1) if "___" in raw_label else (raw_label, raw_label)
    plant, _, healthy, _ = parse_label(raw_label)
    return INFO.lookup(plant_raw, disease_raw, healthy, display_plant=plant)


def label_display(raw):
    if raw == UNKNOWN_LABEL:
        return "Not a supported plant / leaf"
    if raw not in CLASS_INDEX:
        return raw
    p, d, _, _ = parse_label(raw)
    return f"{p} – {d}"


CROPS = sorted({parse_label(c)[0] for c in CLASS_NAMES})
CROP_BY_KEY = {crop_key(c.split("___")[0]): parse_label(c)[0] for c in CLASS_NAMES}
CROP_IDX = {crop: np.array([i for i, c in enumerate(CLASS_NAMES) if parse_label(c)[0] == crop]) for crop in CROPS}
print(f"[AI] Model ready: {len(CLASS_NAMES)} classes, {len(CROPS)} crops, input {IMG_SIZE}x{IMG_SIZE}")

# ----------------------------- Persistent settings -----------------------------
DEFAULT_SETTINGS = {
    "interval": 0,              # auto-capture seconds
    "crop": "",                 # "" = auto-detect, warna e.g. "Wheat"
    "tta": True,                # Test-Time Augmentation
    "auto_crop": True,          # Photo mein patta dhoond kar sirf wahi hissa AI ko dena
    "telegram": {"enabled": False, "token": "", "chat_id": "", "on_diseased": True,
                 "on_uncertain": False, "on_healthy": False, "cooldown_min": 10, "dashboard_url": ""},
}
state_lock = threading.Lock()


def load_settings():
    s = json.loads(json.dumps(DEFAULT_SETTINGS))
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        for k, v in saved.items():
            if k == "telegram" and isinstance(v, dict):
                s["telegram"].update(v)
            elif k in s:
                s[k] = v
    except (OSError, ValueError):
        pass
    if s["crop"] and s["crop"] not in CROPS:
        s["crop"] = ""
    return s


def save_settings():
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp, SETTINGS_PATH)


def public_settings():
    """Dashboard ko bhejne wali settings (Telegram token chhupa kar)"""
    with state_lock:
        t = dict(settings["telegram"])
        tok = t.pop("token", "")
        t["token_set"] = bool(tok)
        t["token_hint"] = (tok[:6] + "…" + tok[-4:]) if len(tok) > 12 else ""
        return {"interval": settings["interval"], "crop": settings["crop"], "tta": settings["tta"],
                "auto_crop": settings["auto_crop"], "telegram": t}


settings = load_settings()
TELEGRAM = TelegramNotifier()

# ----------------------------- Database -----------------------------
db_lock = threading.Lock()


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


NEW_COLUMNS = {"crop_filter": "TEXT", "crop_match": "REAL", "tta": "INTEGER", "feedback": "TEXT",
               "corrected_label": "TEXT", "feedback_time": "TEXT", "heatmap_file": "TEXT", "leaf_box": "TEXT"}
with db_lock, db() as _c:
    _c.execute("""CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, device_id TEXT, image_file TEXT,
        raw_label TEXT, plant TEXT, disease TEXT, healthy INTEGER,
        confidence REAL, uncertain INTEGER, top3 TEXT, inference_ms REAL)""")
    existing = {r["name"] for r in _c.execute("PRAGMA table_info(results)")}
    for col, typ in NEW_COLUMNS.items():                     # purani database ko upgrade
        if col not in existing:
            _c.execute(f"ALTER TABLE results ADD COLUMN {col} {typ}")
    _c.execute("CREATE INDEX IF NOT EXISTS idx_ts ON results(timestamp)")


def status_of(d):
    return "uncertain" if d["uncertain"] else ("healthy" if d["healthy"] else "diseased")


def row_to_dict(r, with_info=False):
    d = dict(r)
    d["healthy"] = bool(d["healthy"])
    d["uncertain"] = bool(d["uncertain"])
    d["top3"] = json.loads(d["top3"])
    d["status"] = status_of(d)
    d["image_url"] = f"/captures/{d['image_file']}"
    d["heatmap_url"] = f"/api/scan/{d['id']}/heatmap.jpg" if ENGINE.gradcam_available and d["raw_label"] in CLASS_INDEX else None
    d["corrected_display"] = label_display(d["corrected_label"]) if d.get("corrected_label") else None
    d["leaf_box"] = json.loads(d["leaf_box"]) if d.get("leaf_box") else None
    if with_info:
        d["info"] = info_for(d["raw_label"])
    return d


def build_filters(args):
    """History/report ke filters -> SQL WHERE"""
    where, params = [], []
    crop = args.get("crop", "").strip()
    status = args.get("status", "").strip()
    q = args.get("q", "").strip()
    fb = args.get("feedback", "").strip()
    date_from = args.get("from", "").strip()
    date_to = args.get("to", "").strip()
    if crop:
        where.append("plant = ?")
        params.append(crop)
    if status == "healthy":
        where.append("uncertain = 0 AND healthy = 1")
    elif status == "diseased":
        where.append("uncertain = 0 AND healthy = 0")
    elif status == "uncertain":
        where.append("uncertain = 1")
    if fb == "correct":
        where.append("feedback = 'correct'")
    elif fb == "wrong":
        where.append("feedback = 'wrong'")
    elif fb == "none":
        where.append("feedback IS NULL")
    if q:
        where.append("(plant LIKE ? OR disease LIKE ? OR device_id LIKE ?)")
        params += [f"%{q}%"] * 3
    if date_from:
        where.append("timestamp >= ?")
        params.append(date_from + " 00:00:00")
    if date_to:
        where.append("timestamp <= ?")
        params.append(date_to + " 23:59:59")
    return (" WHERE " + " AND ".join(where)) if where else "", params


def get_stats():
    with db_lock, db() as conn:
        one = lambda sql, p=(): conn.execute(sql, p).fetchone()[0]
        total = one("SELECT COUNT(*) FROM results")
        uncertain = one("SELECT COUNT(*) FROM results WHERE uncertain=1")
        healthy = one("SELECT COUNT(*) FROM results WHERE uncertain=0 AND healthy=1")
        diseased = one("SELECT COUNT(*) FROM results WHERE uncertain=0 AND healthy=0")
        today = one("SELECT COUNT(*) FROM results WHERE timestamp >= ?", (datetime.now().strftime("%Y-%m-%d 00:00:00"),))
        avg_conf = one("SELECT AVG(confidence) FROM results WHERE uncertain=0") or 0
        avg_ms = one("SELECT AVG(inference_ms) FROM results") or 0
        fb_correct = one("SELECT COUNT(*) FROM results WHERE feedback='correct'")
        fb_wrong = one("SELECT COUNT(*) FROM results WHERE feedback='wrong'")
        top = conn.execute("""SELECT plant || ' – ' || disease AS name, COUNT(*) AS n FROM results
                              WHERE uncertain=0 AND healthy=0 GROUP BY name ORDER BY n DESC LIMIT 8""").fetchall()
        by_crop = conn.execute("""SELECT plant,
                                  SUM(CASE WHEN uncertain=0 AND healthy=1 THEN 1 ELSE 0 END) AS h,
                                  SUM(CASE WHEN uncertain=0 AND healthy=0 THEN 1 ELSE 0 END) AS d,
                                  SUM(CASE WHEN uncertain=1 THEN 1 ELSE 0 END) AS u
                                  FROM results GROUP BY plant ORDER BY COUNT(*) DESC LIMIT 12""").fetchall()
        start = (datetime.now() - timedelta(days=13)).strftime("%Y-%m-%d")
        daily_rows = conn.execute("""SELECT substr(timestamp,1,10) AS day,
                                     SUM(CASE WHEN uncertain=0 AND healthy=1 THEN 1 ELSE 0 END) AS h,
                                     SUM(CASE WHEN uncertain=0 AND healthy=0 THEN 1 ELSE 0 END) AS d,
                                     SUM(CASE WHEN uncertain=1 THEN 1 ELSE 0 END) AS u
                                     FROM results WHERE timestamp >= ? GROUP BY day""", (start + " 00:00:00",)).fetchall()
    dmap = {r["day"]: r for r in daily_rows}
    daily = []
    for i in range(14):
        day = (datetime.now() - timedelta(days=13 - i)).strftime("%Y-%m-%d")
        r = dmap.get(day)
        daily.append({"day": day, "healthy": r["h"] if r else 0, "diseased": r["d"] if r else 0,
                      "uncertain": r["u"] if r else 0})
    verified = fb_correct + fb_wrong
    return {"total": total, "healthy": healthy, "diseased": diseased, "uncertain": uncertain, "today": today,
            "avg_confidence": round(avg_conf, 4), "avg_inference_ms": round(avg_ms, 1),
            "feedback": {"correct": fb_correct, "wrong": fb_wrong, "verified": verified,
                         "accuracy": round(fb_correct / verified, 4) if verified else None},
            "top_diseases": [{"name": r["name"], "count": r["n"]} for r in top],
            "by_crop": [{"crop": r["plant"], "healthy": r["h"], "diseased": r["d"], "uncertain": r["u"]} for r in by_crop],
            "daily": daily}


# ----------------------------- Flask + Socket.IO -----------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")

devices = {}
pending_capture = set()


def device_list():
    now = time.time()
    with state_lock:
        return [{"device_id": k, "online": now - v["last_seen"] < DEVICE_TIMEOUT_SEC,
                 "rssi": v["rssi"], "ip": v["ip"],
                 "last_seen": datetime.fromtimestamp(v["last_seen"]).strftime("%Y-%m-%d %H:%M:%S")}
                for k, v in devices.items()]


def check_device_key():
    if DEVICE_API_KEY and request.headers.get("X-API-Key", request.args.get("key", "")) != DEVICE_API_KEY:
        abort(401, description="Invalid or missing device API key")


def check_admin():
    if ADMIN_PASSWORD:
        given = request.headers.get("X-Admin-Password", "") or (request.get_json(silent=True) or {}).get("password", "")
        if given != ADMIN_PASSWORD:
            abort(403, description="Admin password ghalat hai")


@app.errorhandler(400)
@app.errorhandler(401)
@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(413)
def json_error(e):
    return jsonify({"ok": False, "error": getattr(e, "description", str(e))}), e.code


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/captures/<path:fname>")
def captures(fname):
    return send_from_directory(CAPTURE_DIR, fname, max_age=86400)


# ----------------------------- Prediction -----------------------------
def analyse(img):
    """Photo -> final prediction (TTA + crop selector ke saath)"""
    with state_lock:
        tta, crop, auto_crop = bool(settings["tta"]), settings["crop"], bool(settings["auto_crop"])
    box = find_leaf_box(img) if auto_crop else None
    probs, ms = ENGINE.predict(crop_box(img, box), tta=tta)
    crop_match = None
    if crop and crop in CROP_IDX:
        idx = CROP_IDX[crop]
        crop_match = float(probs[idx].sum())               # photo is crop jaisi kitni lagti hai
        masked = np.zeros_like(probs)
        masked[idx] = probs[idx]
        if masked.sum() > 0:
            probs = masked / masked.sum()
    top = probs.argsort()[::-1][:3]
    top3 = []
    for i in top:
        p, d, h, _ = parse_label(CLASS_NAMES[i])
        top3.append({"plant": p, "disease": d, "healthy": h, "confidence": round(float(probs[i]), 4)})
    return int(top[0]), float(probs[top[0]]), top3, ms, crop, crop_match, tta, box


def handle_image(data, device_id):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"ok": False, "error": "File valid image nahi hai"}), 400
    idx, conf, top3, ms, crop, crop_match, tta, box = analyse(img)

    ts = datetime.now()
    safe_dev = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in device_id)[:40] or "device"
    fname = f"{ts.strftime('%Y%m%d_%H%M%S_%f')}_{safe_dev}.jpg"
    save = img.copy()
    save.thumbnail((1024, 1024))
    save.save(os.path.join(CAPTURE_DIR, fname), "JPEG", quality=88)

    plant, disease, healthy, _ = parse_label(CLASS_NAMES[idx])
    uncertain = conf < CONFIDENCE_THRESHOLD or (crop_match is not None and crop_match < CROP_MATCH_MIN)
    with db_lock, db() as conn:
        cur = conn.execute(
            """INSERT INTO results (timestamp, device_id, image_file, raw_label, plant, disease, healthy,
               confidence, uncertain, top3, inference_ms, crop_filter, crop_match, tta, leaf_box)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ts.strftime("%Y-%m-%d %H:%M:%S"), safe_dev, fname, CLASS_NAMES[idx], plant, disease,
             int(healthy), round(conf, 4), int(uncertain), json.dumps(top3), round(ms, 1),
             crop or None, round(crop_match, 4) if crop_match is not None else None, int(tta),
             json.dumps(box) if box else None))
        row = conn.execute("SELECT * FROM results WHERE id=?", (cur.lastrowid,)).fetchone()

    result = row_to_dict(row, with_info=True)
    socketio.emit("new_result", result)
    socketio.emit("stats", get_stats())
    with state_lock:
        tg = dict(settings["telegram"])
    TELEGRAM.maybe_notify(result, tg, os.path.join(CAPTURE_DIR, fname))
    extra = (f" crop={crop} match={crop_match:.2f}" if crop else "") + (" [leaf auto-cropped]" if box else "")
    print(f"[RESULT] {safe_dev}: {plant} - {disease} ({conf*100:.1f}%) [{result['status'].upper()}] {ms:.0f} ms{extra}")
    return jsonify({"ok": True, "id": result["id"], "plant": plant, "disease": disease, "healthy": healthy,
                    "confidence": round(conf, 4), "uncertain": uncertain})


@app.route("/api/upload", methods=["POST"])
def upload():
    """ESP32-CAM: raw JPEG body + headers X-Device-ID, X-API-Key"""
    check_device_key()
    data = request.get_data()
    if not data and "image" in request.files:
        data = request.files["image"].read()
    if not data:
        return jsonify({"ok": False, "error": "Koi image nahi mili"}), 400
    return handle_image(data, request.headers.get("X-Device-ID", "esp32cam"))


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Dashboard se manual photo upload (multipart 'image')"""
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "Koi image nahi mili"}), 400
    return handle_image(request.files["image"].read(), "manual-upload")


@app.route("/api/command")
def command():
    check_device_key()
    dev = request.args.get("device", "unknown")[:40]
    with state_lock:
        is_new = dev not in devices
        devices[dev] = {"last_seen": time.time(), "rssi": request.args.get("rssi", type=int),
                        "ip": request.args.get("ip", request.remote_addr)}
        capture = dev in pending_capture or "all" in pending_capture
        if capture:
            pending_capture.discard(dev)
            pending_capture.discard("all")
        interval = settings["interval"]
    if is_new:
        print(f"[DEVICE] {dev} connected")
        socketio.emit("devices", device_list())
    return f"capture={1 if capture else 0}&interval={interval}", 200, {"Content-Type": "text/plain"}


# ----------------------------- Scans -----------------------------
def get_row(sid):
    with db_lock, db() as conn:
        r = conn.execute("SELECT * FROM results WHERE id=?", (sid,)).fetchone()
    if not r:
        abort(404, description="Scan nahi mila")
    return r


@app.route("/api/history")
def history():
    page = max(1, request.args.get("page", 1, type=int))
    size = min(max(1, request.args.get("page_size", 20, type=int)), 200)
    where, params = build_filters(request.args)
    with db_lock, db() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM results{where}", params).fetchone()[0]
        rows = conn.execute(f"SELECT * FROM results{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                            params + [size, (page - 1) * size]).fetchall()
    return jsonify({"total": total, "page": page, "page_size": size, "items": [row_to_dict(r) for r in rows]})


@app.route("/api/scan/<int:sid>")
def scan(sid):
    return jsonify(row_to_dict(get_row(sid), with_info=True))


def ensure_heatmap(r):
    """Grad-CAM heatmap banata hai (pehli dafa) aur file ka naam wapis deta hai."""
    if r["heatmap_file"] and os.path.exists(os.path.join(CAPTURE_DIR, r["heatmap_file"])):
        return r["heatmap_file"]
    if not ENGINE.gradcam_available or r["raw_label"] not in CLASS_INDEX:
        return None
    src = os.path.join(CAPTURE_DIR, r["image_file"])
    if not os.path.exists(src):
        return None
    box = json.loads(r["leaf_box"]) if r["leaf_box"] else None
    with Image.open(src) as im:
        full = im.convert("RGB")
    cam = ENGINE.gradcam(crop_box(full, box), CLASS_INDEX[r["raw_label"]])
    if box:
        # poori photo halki + AI wala (crop) hissa heatmap ke saath + box
        from PIL import ImageEnhance, ImageDraw
        W, H = full.size
        x0, y0 = int(box[0] * W), int(box[1] * H)
        overlay = ImageEnhance.Brightness(full).enhance(0.45)
        overlay.paste(cam, (x0, y0))
        ImageDraw.Draw(overlay).rectangle([x0, y0, x0 + cam.size[0] - 1, y0 + cam.size[1] - 1],
                                          outline=(255, 255, 255), width=max(2, W // 200))
    else:
        overlay = cam
    hname = "heat_" + r["image_file"]
    overlay.save(os.path.join(CAPTURE_DIR, hname), "JPEG", quality=88)
    with db_lock, db() as conn:
        conn.execute("UPDATE results SET heatmap_file=? WHERE id=?", (hname, r["id"]))
    return hname


@app.route("/api/scan/<int:sid>/heatmap.jpg")
def heatmap(sid):
    hname = ensure_heatmap(get_row(sid))
    if not hname:
        abort(404, description="Heatmap available nahi")
    return send_from_directory(CAPTURE_DIR, hname, max_age=86400)


@app.route("/api/scan/<int:sid>/feedback", methods=["POST"])
def feedback(sid):
    """Body: {"verdict": "correct" | "wrong" | "clear", "label": "<class>" | "__unknown__"}"""
    get_row(sid)
    body = request.get_json(silent=True) or {}
    verdict = body.get("verdict")
    if verdict == "correct":
        vals = ("correct", None)
    elif verdict == "wrong":
        label = body.get("label", "")
        if label != UNKNOWN_LABEL and label not in CLASS_INDEX:
            abort(400, description="Sahi bimari select karein")
        vals = ("wrong", label)
    elif verdict == "clear":
        vals = (None, None)
    else:
        abort(400, description="verdict: correct / wrong / clear")
    with db_lock, db() as conn:
        conn.execute("UPDATE results SET feedback=?, corrected_label=?, feedback_time=? WHERE id=?",
                     vals + (datetime.now().strftime("%Y-%m-%d %H:%M:%S") if vals[0] else None, sid))
    d = row_to_dict(get_row(sid), with_info=True)
    socketio.emit("scan_updated", d)
    socketio.emit("stats", get_stats())
    return jsonify({"ok": True, "scan": d})


@app.route("/api/classes")
def classes():
    out = [{"label": c, "plant": parse_label(c)[0], "disease": parse_label(c)[1]} for c in CLASS_NAMES]
    out.sort(key=lambda x: (x["plant"], x["disease"] != "Healthy", x["disease"]))
    return jsonify({"classes": out, "unknown_label": UNKNOWN_LABEL})


@app.route("/api/feedback/export.zip")
def export_feedback():
    """Verify kiye gaye scans ko training dataset (folder per class) ki shakal mein export"""
    with db_lock, db() as conn:
        rows = conn.execute("SELECT * FROM results WHERE feedback IS NOT NULL ORDER BY id").fetchall()
    buf = io.BytesIO()
    counts = {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        meta = io.StringIO()
        w = csv.writer(meta)
        w.writerow(["scan_id", "timestamp", "device", "file", "true_label", "model_prediction", "confidence", "feedback"])
        for r in rows:
            true_label = r["raw_label"] if r["feedback"] == "correct" else r["corrected_label"]
            folder = "_not_supported_unknown" if true_label == UNKNOWN_LABEL else true_label
            src = os.path.join(CAPTURE_DIR, r["image_file"])
            if not os.path.exists(src):
                continue
            arc = f"agriscan_feedback_dataset/{folder}/scan_{r['id']}.jpg"
            z.write(src, arc)
            counts[folder] = counts.get(folder, 0) + 1
            w.writerow([r["id"], r["timestamp"], r["device_id"], arc, true_label, r["raw_label"], r["confidence"], r["feedback"]])
        z.writestr("agriscan_feedback_dataset/labels.csv", meta.getvalue())
        z.writestr("agriscan_feedback_dataset/README.txt",
                   "AgriScan AI - user verified images.\n"
                   "Har folder ek class hai (model ke class naam ke mutabiq).\n"
                   "Colab training notebook ke 'Apni photos' step mein ye zip upload karein.\n\n" +
                   "\n".join(f"{v:5d}  {k}" for k, v in sorted(counts.items())))
    name = f"agriscan_feedback_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"
    return send_file(io.BytesIO(buf.getvalue()), mimetype="application/zip", as_attachment=True, download_name=name)


@app.route("/api/scan/<int:sid>", methods=["DELETE"])
def delete_scan(sid):
    check_admin()
    r = get_row(sid)
    with db_lock, db() as conn:
        conn.execute("DELETE FROM results WHERE id=?", (sid,))
    for fn in (r["image_file"], r["heatmap_file"]):
        if fn:
            try:
                os.remove(os.path.join(CAPTURE_DIR, fn))
            except OSError:
                pass
    socketio.emit("deleted", {"id": sid})
    socketio.emit("stats", get_stats())
    return jsonify({"ok": True})


@app.route("/api/stats")
def stats():
    return jsonify(get_stats())


@app.route("/api/library")
def library():
    supported = set()
    for c in CLASS_NAMES:
        if not parse_label(c)[2]:
            e = info_for(c)
            supported.add((e["crop"], e["name"]))
    items = []
    for e in INFO.library():
        items.append(dict(e, crop_display=CROP_BY_KEY.get(e["crop"], e["crop"].title()),
                          in_model=(e["crop"], e["name"]) in supported))
    return jsonify({"note": INFO.note, "items": items})


@app.route("/api/model")
def model_info():
    return jsonify({"classes": len(CLASS_NAMES), "crops": CROPS, "img_size": IMG_SIZE,
                    "architecture": META.get("model", "MobileNetV2"),
                    "val_accuracy": META.get("val_accuracy"), "top3_accuracy": META.get("top3_accuracy"),
                    "train_images": META.get("train_images"), "val_images": META.get("val_images"),
                    "tensorflow_version": tf.__version__, "threshold": CONFIDENCE_THRESHOLD,
                    "speed_ms": round(ENGINE.speed_ms, 1), "gradcam": ENGINE.gradcam_available,
                    "device_key_required": bool(DEVICE_API_KEY), "admin_password_required": bool(ADMIN_PASSWORD)})


@app.route("/api/report.pdf")
def report_pdf():
    where, params = build_filters(request.args)
    with db_lock, db() as conn:
        rows = conn.execute(f"SELECT * FROM results{where} ORDER BY id DESC LIMIT 500", params).fetchall()
    items = [row_to_dict(r) for r in rows]
    filters = {k: request.args.get(k, "") for k in ("crop", "status", "q", "from", "to")}
    pdf = reports.history_report(items, filters, CAPTURE_DIR, model_meta={"classes": len(CLASS_NAMES), "crops": len(CROPS)},
                                 feedback=get_stats()["feedback"])
    name = f"plant_scan_report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True, download_name=name)


@app.route("/api/scan/<int:sid>/report.pdf")
def scan_pdf(sid):
    r = get_row(sid)
    try:
        hname = ensure_heatmap(r)
    except Exception:
        hname = None
    d = row_to_dict(get_row(sid), with_info=True)
    pdf = reports.scan_report(d, CAPTURE_DIR, INFO.note, heatmap_file=hname)
    return send_file(io.BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
                     download_name=f"diagnosis_{sid}.pdf")


@app.route("/api/clear", methods=["POST"])
def clear_history():
    check_admin()
    with db_lock, db() as conn:
        conn.execute("DELETE FROM results")
    for fn in os.listdir(CAPTURE_DIR):
        if fn.endswith(".jpg"):
            os.remove(os.path.join(CAPTURE_DIR, fn))
    socketio.emit("cleared")
    socketio.emit("stats", get_stats())
    return jsonify({"ok": True})


# ----------------------------- Settings API -----------------------------
@app.route("/api/settings")
def get_settings():
    return jsonify(public_settings())


@app.route("/api/settings", methods=["POST"])
def update_settings():
    check_admin()
    body = request.get_json(silent=True) or {}
    with state_lock:
        if "tta" in body:
            settings["tta"] = bool(body["tta"])
        if "auto_crop" in body:
            settings["auto_crop"] = bool(body["auto_crop"])
        if "crop" in body:
            settings["crop"] = body["crop"] if body["crop"] in CROPS else ""
        tg_in = body.get("telegram") or {}
        tg = settings["telegram"]
        for k in ("enabled", "on_diseased", "on_uncertain", "on_healthy"):
            if k in tg_in:
                tg[k] = bool(tg_in[k])
        if "chat_id" in tg_in:
            tg["chat_id"] = str(tg_in["chat_id"]).strip()[:40]
        if "dashboard_url" in tg_in:
            tg["dashboard_url"] = str(tg_in["dashboard_url"]).strip().rstrip("/")[:200]
        if "cooldown_min" in tg_in:
            try:
                tg["cooldown_min"] = max(0, min(1440, float(tg_in["cooldown_min"])))
            except (TypeError, ValueError):
                pass
        if tg_in.get("token"):                         # khali token = purana hi rakho
            tg["token"] = str(tg_in["token"]).strip()[:120]
        if tg_in.get("clear_token"):
            tg["token"] = ""
            tg["enabled"] = False
        save_settings()
    socketio.emit("settings", public_settings())
    return jsonify({"ok": True, "settings": public_settings()})


def _token_from(body):
    with state_lock:
        return (body.get("token") or "").strip() or settings["telegram"]["token"]


@app.route("/api/telegram/detect", methods=["POST"])
def telegram_detect():
    check_admin()
    token = _token_from(request.get_json(silent=True) or {})
    if not token:
        abort(400, description="Pehle bot token daalein")
    return jsonify(TELEGRAM.detect_chat(token))


@app.route("/api/telegram/test", methods=["POST"])
def telegram_test():
    check_admin()
    body = request.get_json(silent=True) or {}
    token = _token_from(body)
    with state_lock:
        chat = (body.get("chat_id") or "").strip() or settings["telegram"]["chat_id"]
    if not token or not chat:
        abort(400, description="Bot token aur chat ID dono chahiye")
    return jsonify(TELEGRAM.send_test(token, chat))


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "classes": len(CLASS_NAMES)})


# ----------------------------- Socket.IO events -----------------------------
@socketio.on("connect")
def on_connect():
    emit("devices", device_list())
    emit("settings", public_settings())


@socketio.on("capture_now")
def on_capture_now(data=None):
    target = str((data or {}).get("device_id", "all"))[:40]
    with state_lock:
        pending_capture.add(target)
    print(f"[DASHBOARD] Capture request -> {target}")


@socketio.on("set_interval")
def on_set_interval(data):
    try:
        val = max(0, min(3600, int((data or {}).get("interval", 0))))
    except (TypeError, ValueError):
        return
    with state_lock:
        settings["interval"] = val
        save_settings()
    socketio.emit("settings", public_settings())
    print(f"[DASHBOARD] Auto-capture interval = {val} sec")


@socketio.on("set_crop")
def on_set_crop(data):
    crop = str((data or {}).get("crop", ""))
    with state_lock:
        settings["crop"] = crop if crop in CROPS else ""
        save_settings()
    socketio.emit("settings", public_settings())
    print(f"[DASHBOARD] Field crop = {settings['crop'] or 'Auto-detect'}")


def device_monitor():
    while True:
        socketio.sleep(2)
        socketio.emit("devices", device_list())


if __name__ == "__main__":
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
        s.close()
    except OSError:
        lan_ip = "YOUR_LAPTOP_IP"
    print("=" * 64)
    print(f" Dashboard (is laptop par):  http://localhost:{PORT}")
    print(f" Dashboard (mobile/network): http://{lan_ip}:{PORT}")
    print(f" ESP32 code mein SERVER_URL = \"http://{lan_ip}:{PORT}\"")
    print(f" Device API key: {'ON' if DEVICE_API_KEY else 'OFF'} | Admin password: {'ON' if ADMIN_PASSWORD else 'OFF'}")
    print(f" Field crop: {settings['crop'] or 'Auto-detect'} | TTA: {'ON' if settings['tta'] else 'OFF'} | "
          f"Auto leaf crop: {'ON' if settings['auto_crop'] else 'OFF'} | "
          f"Telegram: {'ON' if settings['telegram']['enabled'] else 'OFF'}")
    print("=" * 64)
    socketio.start_background_task(device_monitor)
    socketio.run(app, host=HOST, port=PORT, debug=False, allow_unsafe_werkzeug=True)
