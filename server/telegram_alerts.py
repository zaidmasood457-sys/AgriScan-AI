"""
Telegram alerts: bimari milte hi photo + ilaaj ke saath mobile par message.
Sirf Python ki built-in libraries use hoti hain (koi extra install nahi).
"""
import os
import json
import time
import uuid
import html
import threading
import urllib.request
import urllib.error

API_BASE = os.environ.get("TELEGRAM_API_BASE", "https://api.telegram.org")


def _call(token, method, fields=None, file_field=None, timeout=20):
    """Telegram Bot API call. fields: dict, file_field: (name, filename, bytes)"""
    url = f"{API_BASE}/bot{token}/{method}"
    if file_field:
        boundary = uuid.uuid4().hex
        parts = []
        for k, v in (fields or {}).items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        name, fname, data = file_field
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{fname}"\r\n'
                     f'Content-Type: image/jpeg\r\n\r\n'.encode() + data + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    else:
        body = json.dumps(fields or {}).encode()
        headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            res = json.loads(e.read())
        except Exception:
            res = {"ok": False, "description": f"HTTP {e.code}"}
    except Exception as e:
        res = {"ok": False, "description": f"Telegram tak rabta nahi: {e}"}
    return res


class TelegramNotifier:
    def __init__(self):
        self._last_sent = {}           # (plant, disease) -> time
        self._lock = threading.Lock()
        self.last_status = ""

    # ----------------------------------------------------------- helpers
    def detect_chat(self, token):
        """Bot ko bheje gaye aakhri message se chat ID nikalta hai."""
        res = _call(token, "getUpdates", {"limit": 20})
        if not res.get("ok"):
            return {"ok": False, "error": res.get("description", "Token ghalat hai")}
        for upd in reversed(res.get("result", [])):
            msg = upd.get("message") or upd.get("channel_post") or upd.get("my_chat_member") or {}
            chat = msg.get("chat")
            if chat:
                name = chat.get("title") or " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")]))
                return {"ok": True, "chat_id": str(chat["id"]), "name": name or chat.get("username", "")}
        return {"ok": False, "error": "Koi message nahi mila. Telegram mein apne bot ko 'hi' bhejein, phir dobara try karein."}

    def send_test(self, token, chat_id):
        res = _call(token, "sendMessage", {"chat_id": chat_id, "parse_mode": "HTML",
                                           "text": "✅ <b>AgriScan AI</b>\nTelegram alerts kaam kar rahe hain!"})
        return {"ok": bool(res.get("ok")), "error": res.get("description", "")}

    # ----------------------------------------------------------- alerts
    @staticmethod
    def build_caption(r, dashboard_url=""):
        e = html.escape
        info = r.get("info") or {}
        icon = {"diseased": "🔴", "uncertain": "🟠", "healthy": "🟢"}.get(r["status"], "⚪")
        lines = [f"🌿 <b>AgriScan AI alert</b>",
                 f"{icon} <b>{e(r['status'].upper())}</b>: {e(r['plant'])} – <b>{e(r['disease'])}</b>",
                 f"Confidence: {r['confidence'] * 100:.1f}%"]
        if r["status"] == "diseased" and info.get("severity"):
            lines.append(f"Severity: {e(info['severity'])} • Type: {e(info.get('type', '-'))}")
        lines.append(f"📟 {e(r['device_id'])} • 🕒 {e(r['timestamp'])}")
        if r["status"] == "diseased" and info.get("treatment"):
            lines.append("\n<b>Kya karein (What to do):</b>")
            lines += [f"• {e(t)}" for t in info["treatment"][:3]]
        elif r["status"] == "uncertain":
            lines.append("\nConfidence kam hai: patte ki saaf photo dobara lein.")
        if dashboard_url:
            lines.append(f'\n<a href="{e(dashboard_url)}/#/history">Dashboard kholein</a>')
        caption = "\n".join(lines)
        return caption[:1020]                       # Telegram photo caption limit 1024

    def maybe_notify(self, result, cfg, image_path):
        """Settings ke mutabiq alert bhejta hai (background thread mein, server ko rokta nahi)."""
        if not cfg.get("enabled") or not cfg.get("token") or not cfg.get("chat_id"):
            return False
        st = result["status"]
        if not ((st == "diseased" and cfg.get("on_diseased", True)) or
                (st == "uncertain" and cfg.get("on_uncertain", False)) or
                (st == "healthy" and cfg.get("on_healthy", False))):
            return False
        key = (result["plant"], result["disease"], st)
        cooldown = max(0, float(cfg.get("cooldown_min", 10))) * 60
        with self._lock:
            if time.time() - self._last_sent.get(key, 0) < cooldown:
                return False                          # same bimari ka alert abhi bheja tha (spam se bachao)
            self._last_sent[key] = time.time()

        def worker():
            try:
                with open(image_path, "rb") as f:
                    photo = f.read()
            except OSError:
                photo = None
            caption = self.build_caption(result, cfg.get("dashboard_url", "").rstrip("/"))
            if photo:
                res = _call(cfg["token"], "sendPhoto", {"chat_id": cfg["chat_id"], "caption": caption, "parse_mode": "HTML"},
                            file_field=("photo", "scan.jpg", photo), timeout=30)
            else:
                res = _call(cfg["token"], "sendMessage", {"chat_id": cfg["chat_id"], "text": caption, "parse_mode": "HTML"})
            self.last_status = "ok" if res.get("ok") else f"error: {res.get('description')}"
            print(f"[TELEGRAM] Scan #{result['id']} alert: {self.last_status}")

        threading.Thread(target=worker, daemon=True).start()
        return True
