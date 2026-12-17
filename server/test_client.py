"""
ESP32-CAM ke baghair server test karne ke liye (bilkul ESP32 ki tarah raw JPEG bhejta hai).

Istemal:
  python test_client.py leaf.jpg
  python test_client.py leaf.jpg http://192.168.1.100:5000
  python test_client.py leaf.jpg https://username-agriscan.hf.space  MY_API_KEY
"""
import sys
import json
import urllib.request
import urllib.error

if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(1)

image_path = sys.argv[1]
server = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:5000").rstrip("/")
api_key = sys.argv[3] if len(sys.argv) > 3 else ""
if not server.startswith("http"):
    server = f"http://{server}:5000"

with open(image_path, "rb") as f:
    data = f.read()

headers = {"Content-Type": "image/jpeg", "X-Device-ID": "test-client"}
if api_key:
    headers["X-API-Key"] = api_key
req = urllib.request.Request(server + "/api/upload", data=data, method="POST", headers=headers)
try:
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read())
except urllib.error.HTTPError as e:
    print(f"[ERROR] HTTP {e.code}: {e.read().decode(errors='ignore')}")
    if e.code == 401:
        print("API key ghalat ya missing hai: python test_client.py leaf.jpg <server> <API_KEY>")
    sys.exit(1)
except Exception as e:
    print("[ERROR] Server se connect nahi hua:", e)
    print("Check karein: server chal raha hai aur URL sahi hai?")
    sys.exit(1)

print(json.dumps(result, indent=2))
if result.get("ok"):
    print(f"\nResult: {result['plant']} - {result['disease']} ({result['confidence']*100:.1f}%)")
    print("Dashboard par ye result foran aa gaya hoga.")
