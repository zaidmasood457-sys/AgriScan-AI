# 🌿 AgriScan AI v3: Plant Disease Detection (ESP32-CAM + Deep Learning + Realtime Dashboard)

**Semester Final AI Project: Step-by-Step Guide (Roman Urdu)**

---

## 🆕 v3 ke naye features

| Feature | Kahan | Kya karta hai |
|---|---|---|
| **Field crop selector** | Live Monitor → "Field crop", ya Settings | Kisan batata hai ke kaunsi fasal hai, phir AI sirf us fasal ki bimariyon mein se chunta hai. Accuracy barhti hai. Photo us fasal jaisi na lage to "Uncertain" aur warning dikhata hai |
| **Test-Time Augmentation (TTA)** | Settings → AI settings (default ON) | Har photo 4 tarah check hoti hai (original, 2 flips, zoom) aur average liya jata hai. Result zyada stable aata hai |
| **AI focus heatmap (Grad-CAM)** | Har photo par **Photo / AI focus** button | Rang se dikhata hai ke AI ne patte ke kis hisse ko dekh kar faisla kiya (laal = zyada tawajjo). PDF report mein bhi aata hai |
| **Feedback ("Teach the AI")** | Har result ke neeche **✓ Yes / ✗ No** | ✗ par sahi bimari select karein. Analytics mein **Field validation accuracy** (asal photos par accuracy) dikhti hai |
| **Training data export** | Reports → **Download training data** | Verified photos ka dataset (folder per class + labels.csv). Colab notebook ke **Step 4b** mein upload kar ke model ko apni photos par dobara train karein |
| **Telegram alerts** | Devices & Settings → Telegram alerts | Bimari milte hi mobile par photo + bimari + ilaaj. Cooldown se ek hi bimari ke baar baar messages nahi aate |

### 📱 Telegram setup (2 minute)
1. Telegram mein **@BotFather** search karein → `/newbot` bhejein → bot ka naam aur username dein.
2. BotFather jo **token** de (misal `123456789:ABCdef...`), wo dashboard ke **Bot token** mein paste karein.
3. Telegram mein apne naye bot ko kholein aur koi bhi message bhejein (misal "hi").
4. Dashboard par **Detect** dabayein: Chat ID khud aa jayegi.
5. **Send alerts** switch ON karein → **Save** → **Send test message**. Phone par message aa jayega ✅

⚠ Telegram ke liye laptop par internet chahiye. Token kisi ko na dikhayein: dashboard par wo chhupa rehta hai.

### 🔁 Model ko apni photos se behtar karna (feedback loop)
1. Roz ki scanning mein har result par ✓ ya ✗ dabate rahein (50–100 photos kaafi hain).
2. **Reports → Download training data (.zip)**
3. Colab mein `Plant_Disease_Training_v2.ipynb` kholein, zip ko left side 📁 mein drag & drop karein, phir **Run all**.
4. Naya model download kar ke `server/model/` mein replace karein.

Report mein ye **"Human-in-the-loop / Active learning"** ke naam se likh sakte hain.

### Speed note
Kuch Intel laptops par TensorFlow ki oneDNN library model ko bohat dheema kar deti thi (15 second per photo). v3 mein ye khud band hoti hai aur model graph mode mein chalta hai: ~50–150 ms per photo. TTA ON ho to ~3x waqt lagta hai, jo phir bhi 1 second se kam hai. Agar kabhi speed ka masla ho to `python diagnose_speed.py` chalayein.

---

## 🆕 v2 mein kya naya tha?

| Feature | v1 | v2 |
|---|---|---|
| Crops | 14 | **20** (Wheat, Rice, Cotton, Mango, Onion, Chilli add) |
| Classes | 38 | **~80** |
| AI model | MobileNetV2 | **EfficientNetV2-B0** (zyada accurate) |
| Dashboard | 1 page | **6 pages**: Live Monitor, History, Analytics, Disease Library, Reports, Devices |
| Bimari ka ilaaj | ❌ | ✅ Har bimari: wajah, alamaat, ilaaj, bachao |
| PDF report | ❌ | ✅ Poori history ki report + har scan ki diagnosis report |
| Search / filters | ❌ | ✅ Crop, status, tareekh, search |
| Dark mode | ❌ | ✅ |
| Cloud ready | ❌ | ✅ HTTPS, API key, admin password, Dockerfile |

> 💡 **v1 ka model bhi v2 dashboard ke saath chalta hai.** Naya model train hone tak aap purani model files ke saath hi naya dashboard chala sakte hain.

### System Architecture

```
 ┌──────────────┐  har 1-2 sec: "koi command?"     ┌──────────────────────────────┐
 │  ESP32-CAM   │ ───────────────────────────────▶ │  Server (laptop ya cloud)    │
 │  (OV2640)    │ ◀────────── capture=1 ────────── │  Flask + TensorFlow          │
 │              │  JPEG photo (HTTP/HTTPS POST)    │  - EfficientNetV2 AI model   │
 │              │ ───────────────────────────────▶ │  - Disease info database     │
 └──────────────┘        X-API-Key header          │  - SQLite + PDF reports      │
                                                   └──────────────┬───────────────┘
                                                                  │ Socket.IO (realtime)
                                                                  ▼
                                                   ┌──────────────────────────────┐
                                                   │  AgriScan Dashboard          │
                                                   │  (laptop / mobile browser)   │
                                                   └──────────────────────────────┘
```

### Folder structure

```
PlantDiseaseProject/
├── esp32cam_firmware/esp32cam_firmware.ino   ← ESP32-CAM code (v2: local + cloud)
├── training/Plant_Disease_Training_v2.ipynb  ← Colab: 20 crops ka model train
├── server/
│   ├── app.py               ← Server + realtime backend + API
│   ├── ai_engine.py         ← AI: fast prediction, TTA, Grad-CAM heatmap
│   ├── telegram_alerts.py   ← Telegram notifications
│   ├── diagnose_speed.py    ← AI speed ka masla check karne ke liye
│   ├── reports.py           ← PDF reports
│   ├── disease_info.json    ← 66 bimariyon ki maloomat (ilaaj, bachao)
│   ├── disease_lookup.py    ← AI result ↔ bimari info match
│   ├── test_client.py       ← ESP32 ke baghair test
│   ├── requirements.txt
│   ├── Dockerfile           ← Cloud deployment ke liye
│   ├── model/               ← Colab wali model files yahan
│   ├── templates/dashboard.html
│   └── static/js/           ← Socket.IO + Chart.js (offline chalte hain)
└── README.md
```

---

## 🌾 STEP 1: Datasets (khud download hote hain, kuch karna nahi)

| Crop | Source | Classes | License |
|---|---|---|---|
| 14 crops (Tomato, Potato, Corn, Apple, Grape…) | PlantVillage, Kaggle `vipoooool/new-plant-diseases-dataset` | 38 | Research use |
| **Wheat (Gandum)** | Kaggle `kushagra3204/wheat-plant-diseases` (~14,000 images) | ~15 (rusts, smut, septoria, blast, aphid, mite…) | Kaggle page dekhein |
| **Rice (Chawal)** | Hugging Face `Project-AgML/rice_leaf_disease_classification` | 6 | — |
| **Cotton (Kapas)** | Hugging Face `Project-AgML/cotton_leaf_disease_classification` | 5 | CC BY-NC 4.0 |
| **Mango (Aam)** | Hugging Face `Project-AgML/MangoLeafBD_disease_classification` | 8 | CC BY-NC |
| **Onion (Pyaz)** | Hugging Face `Project-AgML/COLD_onion_leaf_disease_classification` | 3–4 | CC BY 4.0 |
| **Chilli (Mirch)** | Hugging Face `Project-AgML/COLD_chili_leaf_disease_classification` | 5 | CC BY 4.0 |

**Notebook khud ye kaam karta hai:**
- Sab datasets ko ek format (`Crop___Disease`) mein jorta hai
- Har class ko 80% train / 20% validation mein baant'ta hai
- Bari classes ko 900 images tak limit karta hai (balance + fast training)
- 40 se kam images wali class hata deta hai (misal: Onion Purple Blotch ki sirf 18 images hain)
- Kam images wali classes ko **class weights** se zyada ahmiyat deta hai
- Agar koi ek dataset download na ho to baaqi ke saath training jaari rehti hai

> NC (Non-Commercial) license ka matlab: student/research project ke liye theek hai, bechne wale product mein use nahi kar sakte.

---

## 🧠 STEP 2: Model Train karna (Google Colab)

1. https://colab.research.google.com → **File → Upload notebook** → `training/Plant_Disease_Training_v2.ipynb`
2. **Runtime → Change runtime type → T4 GPU** → Save
3. **Runtime → Run all**
4. Kaggle login maange to Step 4 cell mein `# kagglehub.login()` ka `#` hata kar dobara chalayein.
5. Total time: **1.5 – 2 ghante**. Tab band mat karein.
6. Aakhir mein **`plant_model_files_v2.zip`** download hogi. Agar atak jaye: left side 📁 → file par right-click → **Download**.
   ⚠ Download hone se pehle Runtime restart **mat** karein.

**Zip mein (report ke liye bhi):**
| File | Kaam |
|---|---|
| `plant_disease_model.keras` + `class_names.json` | Server ke liye (zaroori) |
| `training_curves.png` | Accuracy / loss graph |
| `confusion_matrix.png` | Kaunsi bimari kis se confuse hoti hai |
| `crop_accuracy.png` / `.csv` | **Har crop ki alag accuracy** |
| `classification_report.txt` | Precision, recall, F1 har class ke liye |
| `dataset_summary.csv` | Har class mein kitni images |

---

## 💻 STEP 3: Server chalana (laptop)

```bash
cd PlantDiseaseProject/server
venv\Scripts\activate              # (Linux/Mac: source venv/bin/activate). Naya ho to pehle: python -m venv venv
pip install -r requirements.txt
```
Model files `server/model/` mein rakhein (purani files replace kar dein):
```
server/model/plant_disease_model.keras
server/model/class_names.json
```
Chalayein:
```bash
python app.py
```
```
[AI] Model ready: 80 classes, 20 crops, input 224x224
 Dashboard (is laptop par):  http://localhost:5000
 ESP32 code mein SERVER_URL = "http://192.168.1.105:5000"
```

### (Optional) Security on karna
Local par zaroori nahi. Cloud par zaroor lagayein (deployment wale step mein):
```bash
# Windows (Command Prompt)
set DEVICE_API_KEY=meri-secret-key-123
set ADMIN_PASSWORD=admin-password
python app.py
```
- **DEVICE_API_KEY**: sirf wahi ESP32 photo bhej sakega jis ke code mein ye key ho
- **ADMIN_PASSWORD**: history delete/clear karne ke liye password maangega

---

## 🖥 STEP 4: Dashboard ke pages

| Page | Kya hai |
|---|---|
| **Live Monitor** | KPI cards, latest diagnosis (photo, confidence, top-3, **foran kya karein**), Capture Now, auto-capture, photo upload, recent scans |
| **Scan History** | Search, crop/status/tareekh filters, pages, kisi bhi scan par click → poori detail + PDF |
| **Analytics** | 14 din ka trend, healthy vs diseased, crop-wise chart, sab se zyada bimariyan, avg confidence, AI speed |
| **Disease Library** | 66 bimariyan: alamaat, wajah, ilaaj, bachao. Crop ke hisaab se filter, search. "AI detectable" badge |
| **Reports** | Tareekh/crop/status choose karein → professional **PDF report** download |
| **Devices & Settings** | ESP32 online/offline, WiFi signal, IP, server settings, ESP32 connect karne ki info |

Upar right par 🌙 button se **dark mode**.

---

## 📷 STEP 5: ESP32-CAM firmware v2

`esp32cam_firmware/esp32cam_firmware.ino` kholein, sirf SETTINGS badlein:

```cpp
const char* WIFI_SSID      = "ApniWiFi";
const char* WIFI_PASSWORD  = "ApnaPassword";
const char* SERVER_URL     = "http://192.168.1.105:5000";  // python app.py wala URL
const char* DEVICE_API_KEY = "";                           // server par key set ki ho to wahi
```
Cloud ke liye baad mein sirf `SERVER_URL` badlega (misal `https://username-agriscan.hf.space`). Code khud HTTPS use karega.

Upload settings pehle jaisi: **AI Thinker ESP32-CAM**, Partition **Huge APP**, Serial Monitor **115200**.

Serial Monitor par ye dikhega:
```
=== AgriScan AI v2 - ESP32-CAM ===
[CFG] Mode: LOCAL (HTTP)
[CAM] Camera ready
[WiFi] Connected! IP: 192.168.1.50
```

---

## 🚀 STEP 6: Final Demo

1. `python app.py` → dashboard kholein
2. ESP32-CAM power on → top bar par **"1 camera online"**
3. Patta safed kaghaz par rakhein → **Capture Now**
4. Result + ilaaj foran dashboard par. **PDF** button se diagnosis report
5. Analytics aur Reports pages teacher ko dikhayein

### 📸 Achhe result ke liye
- ✅ **Ek patta**, camera se 10–20 cm, frame ka zyada hissa bhare
- ✅ Saada background (safed/grey kaghaz), achhi roshni / flash
- ❌ Poora paudha, bohat saare patte, dhundli photo
- **60% se kam confidence = "UNCERTAIN"**: dashboard dobara photo lene ko kahega

---

## 🛠 Troubleshooting (naye masail)

| Masla | Hal |
|---|---|
| Colab: koi dataset `[FAIL]` | Baaqi datasets ke saath training chalti rahegi. Kaggle wala ho to `kagglehub.login()` karein. Hugging Face wala ho to cell dobara chalayein |
| Colab: RAM/disk full | `MAX_TRAIN_PER_CLASS = 600` kar dein, ya `USE` mein koi crop `False` |
| `ModuleNotFoundError: reportlab` | `pip install -r requirements.txt` dobara chalayein |
| ESP32: `401: DEVICE_API_KEY ghalat` | ESP32 code mein wahi key daalein jo server par set hai |
| Delete par "Admin password ghalat" | `ADMIN_PASSWORD` wala password daalein |
| Dashboard mein crop list khali | Model files `server/model/` mein hain? Server restart karein |
| PDF download nahi hota | Browser ka popup/download block check karein |

(v1 ke baaqi troubleshooting points bhi apply hote hain: brownout, camera init, firewall, 5 GHz WiFi.)

---

## 📝 Report / Presentation ke liye

- **Hardware:** ESP32-CAM (AI Thinker, OV2640, 4MB PSRAM), 640×480 JPEG
- **Communication:** WiFi; HTTP/HTTPS POST (image), HTTP polling (commands); WebSocket/Socket.IO (dashboard)
- **Security:** Device API key (header), admin password, upload size limit (8 MB)
- **AI:** EfficientNetV2-B0 (ImageNet pretrained), transfer learning + fine-tuning (aakhri 80 layers), augmentation (flip, rotation, zoom, translation, brightness, contrast), class weights
- **Data:** 7 public datasets merge, ~20 crops, ~80 classes, stratified 80/20 split
- **Metrics:** Validation accuracy, **Top-3 accuracy**, per-crop accuracy, precision/recall/F1, confusion matrix
- **Backend:** Python, Flask, Flask-SocketIO, TensorFlow/Keras, SQLite, ReportLab (PDF)
- **Frontend:** HTML/CSS/JS single-page app, Socket.IO, Chart.js, dark mode, responsive (mobile)
- **Knowledge base:** 66 bimariyon ki info (cause, symptoms, treatment, prevention)
- **Explainable AI:** Grad-CAM heatmaps (last conv layer gradients → class activation map)
- **Robustness:** Test-Time Augmentation (4-view averaging), crop-conditioned prediction (probability masking + crop-match check)
- **Human-in-the-loop:** user feedback → field-validation accuracy → training-data export → retraining
- **Notifications:** Telegram Bot API (photo + diagnosis + treatment), cooldown anti-spam
- **Optimization:** oneDNN disabled + `tf.function` graph mode: inference 29 s → ~0.13 s on Intel i5 7th gen

**Limitations (honestly likhein):** Datasets mostly lab/field photos hain jo ESP32-CAM se mukhtalif hain; kuch crops (onion, chilli) ki images kam hain isliye un ki accuracy kam ho sakti hai; ilaaj ki info general hai: chemical use se pehle local agriculture officer se mashwara zaroori.

**Future work:** Apni ESP32 photos se fine-tuning, Urdu interface, SMS/WhatsApp alerts, soil sensors, TinyML.

---

## ☁️ Next: Cloud Deployment
`server/Dockerfile` tayyar hai (Hugging Face Spaces, free). Deployment ke steps agle phase mein.
