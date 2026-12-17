# AgriScan AI: Plant Disease Detection

AgriScan AI is an end-to-end plant disease detection system. An ESP32-CAM captures a leaf photo, sends it to a server, and a deep learning model identifies the disease. The result, along with treatment guidance, appears on a realtime web dashboard.

This project was developed as a semester final project in Artificial Intelligence.

## Key Features

- **Realtime monitoring:** Live diagnosis results pushed to the dashboard through Socket.IO.
- **Multi-crop support:** 20 crops and 94 disease classes, selectable from the dashboard.
- **Deep learning model:** EfficientNetV2-B0 with transfer learning and fine-tuning.
- **Test-Time Augmentation (TTA):** Each prediction is averaged over four views of the image for more stable results.
- **Crop-aware prediction:** Predictions are restricted to diseases that belong to the selected crop.
- **Explainable AI:** Grad-CAM heatmaps show which part of the leaf the model focused on.
- **Automatic leaf cropping:** The leaf region is detected and cropped before analysis, which improves heatmap accuracy on small leaf photos.
- **Human-in-the-loop feedback:** Users can correct a prediction, and corrections can be exported as training data for retraining.
- **Disease knowledge base:** 66 disease entries covering symptoms, causes, treatment, and prevention.
- **PDF reports:** Single-scan and history reports can be downloaded.
- **Telegram alerts:** Diagnosis notifications with a photo, sent to a Telegram chat, with a cooldown to prevent spam.
- **Security:** Device API key for uploads, admin password for destructive actions, and an 8 MB upload size limit.
- **Docker support:** The server can be deployed in a container.

## System Architecture

```
┌──────────────┐  Polls for commands every 1–2 s  ┌──────────────────────────────┐
│  ESP32-CAM   │ ───────────────────────────────▶ │  Server (laptop or cloud)    │
│  (OV2640)    │ ◀────────── capture=1 ────────── │  Flask + TensorFlow          │
│              │  JPEG photo (HTTP/HTTPS POST)    │  - EfficientNetV2-B0 model   │
│              │ ───────────────────────────────▶ │  - Disease knowledge base    │
└──────────────┘   X-API-Key / X-Device-ID        │  - SQLite + PDF reports      │
                                                  │  - Telegram notifications    │
                                                  └──────────────┬───────────────┘
                                                                 │ Socket.IO (realtime)
                                                                 ▼
                                                  ┌──────────────────────────────┐
                                                  │  AgriScan Dashboard          │
                                                  │  (laptop or mobile browser)  │
                                                  └──────────────────────────────┘
```

## Supported Crops

| Crop | Source | Classes |
|---|---|---|
| Tomato, Potato, Corn, Apple, Grape, and others (14 crops) | PlantVillage (Kaggle: `vipoooool/new-plant-diseases-dataset`) | 38 |
| Wheat | Kaggle: `kushagra3204/wheat-plant-diseases` | Rusts, smut, septoria, blast, aphid, mite, and others |
| Rice | Hugging Face: `Project-AgML/rice_leaf_disease_classification` | 6 |
| Cotton | Hugging Face: `Project-AgML/cotton_leaf_disease_classification` | 5 |
| Mango | Hugging Face: `Project-AgML/MangoLeafBD_disease_classification` | 8 |
| Onion | Hugging Face: `Project-AgML/COLD_onion_leaf_disease_classification` | 3–4 |
| Chilli | Hugging Face: `Project-AgML/COLD_chili_leaf_disease_classification` | 5 |

The training notebook merges these datasets into a single format (`Crop___Disease`), splits each class 80/20 into training and validation sets, limits very large classes to 900 images, removes classes with fewer than 40 images, and applies class weights to smaller classes.

**Final model:** 94 classes, 20 crops, 91.6% validation accuracy.

## Project Structure

```
PlantDiseaseProject/
├── esp32cam_firmware/
│   └── esp32cam_firmware.ino             ESP32-CAM firmware
├── training/
│   └── Plant_Disease_Training_v2.ipynb   Google Colab training notebook
├── server/
│   ├── app.py                     Flask server, realtime backend, and API
│   ├── ai_engine.py               Prediction, TTA, Grad-CAM, leaf cropping
│   ├── telegram_alerts.py         Telegram notifications
│   ├── reports.py                 PDF reports
│   ├── disease_info.json          Disease knowledge base (66 entries)
│   ├── disease_lookup.py          Matches model labels to knowledge base entries
│   ├── diagnose_speed.py          Inference speed diagnostic
│   ├── test_client.py             Test uploads without an ESP32
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── start_server.bat           Windows launcher
│   ├── model/                     Model files go here (see below)
│   ├── templates/dashboard.html
│   └── static/js/                 Socket.IO and Chart.js (served locally)
└── README.md
```

## Model Files

The trained model file (`plant_disease_model.keras`) and `class_names.json` are not stored in this repository because the model file is large. To run the server, place both files in `server/model/`.

There are two ways to get them:

1. **Train the model:** Open `training/Plant_Disease_Training_v2.ipynb` in Google Colab, set the runtime to a T4 GPU, and run all cells. Training takes about 1.5 to 2 hours. At the end, download `plant_model_files_v2.zip` and copy its contents to `server/model/`.
2. **Get the files from the project owner.**

The training output also includes `training_curves.png`, `confusion_matrix.png`, `crop_accuracy.csv`, `classification_report.txt`, and `dataset_summary.csv`.

## Setup: Local Server

Requirements: Python 3.11 or newer.

```bash
cd server
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux or macOS
pip install -r requirements.txt
python app.py
```

On Windows you can also double-click `start_server.bat`.

The dashboard runs at `http://localhost:5000`.

## Setup: ESP32-CAM

1. Open `esp32cam_firmware/esp32cam_firmware.ino` in the Arduino IDE.
2. Set the board to **AI Thinker ESP32-CAM**, the partition scheme to **Huge APP**, and the Serial Monitor baud rate to **115200**.
3. Replace the placeholder values with your own settings:

```cpp
const char* WIFI_SSID      = "YOUR_WIFI_NAME";      // 2.4 GHz network only
const char* WIFI_PASSWORD  = "YOUR_WIFI_PASSWORD";
const char* SERVER_URL     = "http://192.168.1.105:5000";  // or the cloud HTTPS URL
const char* DEVICE_API_KEY = "";                    // must match the server, if set
```

Do not commit real WiFi credentials or API keys to a public repository. Keep a local copy of the firmware with your real values, and keep the copy in the repository with placeholders.

4. Upload the sketch. The Serial Monitor should show a successful WiFi connection and camera initialization.

## Dashboard Pages

| Page | Description |
|---|---|
| Live Monitor | KPI cards, latest diagnosis with top-3 predictions and recommended actions, manual capture, auto-capture, photo upload, recent scans |
| Scan History | Search, filters by crop, status, and date, and detailed scan views with PDF download |
| Analytics | 14-day trend, healthy vs. diseased counts, crop-wise charts, most common diseases, average confidence, and AI speed |
| Disease Library | 66 disease entries with symptoms, causes, treatment, and prevention, filterable by crop |
| Reports | Generate PDF reports by date, crop, and status |
| Devices & Settings | ESP32 status, WiFi signal, IP address, server settings, and Telegram configuration |

## Deployment

AgriScan AI is deployed on an AWS EC2 virtual server, running in a Docker container with automatic HTTPS.

**Live demo:** https://agriscan-zaid.duckdns.org

### Architecture

```
Internet ──▶ Caddy (reverse proxy, HTTPS on ports 80/443)
                 │
                 ▼
            AgriScan container (Flask + TensorFlow, port 5000)
                 │
                 ▼
            Persistent data volume (SQLite database, captures, heatmaps)
```

| Component | Details |
|---|---|
| Cloud provider | Amazon Web Services (EC2) |
| Operating system | Ubuntu 24.04 LTS |
| Instance type | t3.small |
| Storage | 30 GB gp3 |
| Region | Asia Pacific (Sydney), ap-southeast-2 |
| Container | Docker, built from `server/Dockerfile` |
| Reverse proxy | Caddy 2, with automatic Let's Encrypt certificates |
| Domain | DuckDNS, `agriscan-zaid.duckdns.org` |

### Prerequisites

- An AWS account with an EC2 instance running Ubuntu 24.04.
- A security group that allows SSH (port 22) from your IP address only, and HTTP (80) and HTTPS (443) from anywhere.
- A DuckDNS domain pointing to the instance's public IP address.
- The model files (`plant_disease_model.keras` and `class_names.json`) in `server/model/`.

### Step 1: Connect to the server

```bash
ssh -i your-key.pem ubuntu@<PUBLIC_IP>
```

### Step 2: Install Docker

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2
sudo usermod -aG docker ubuntu
```

Log out and log back in so the group change takes effect.

### Step 3: Add swap memory

TensorFlow needs more memory than the t3.small instance has, so add a 4 GB swap file:

```bash
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### Step 4: Upload the project

From your own computer, copy the project to the server:

```bash
scp -i your-key.pem agriscan.zip ubuntu@<PUBLIC_IP>:~
```

On the server:

```bash
sudo apt install -y unzip
unzip agriscan.zip -d ~/agriscan
sudo chown -R ubuntu:ubuntu ~/agriscan
chmod -R u+rwX ~/agriscan
```

Make sure the model files are in `~/agriscan/server/model/`.

### Step 5: Build the Docker image

```bash
cd ~/agriscan/server
docker build -t agriscan .
```

### Step 6: Create the data folder and start the container

The container runs as user ID 1000, so the data folder must be owned by that user:

```bash
mkdir -p ~/agriscan-data
sudo chown -R 1000:1000 ~/agriscan-data

docker run -d --name agriscan --restart always \
  -p 5000:5000 \
  -e PORT=5000 \
  -e ADMIN_PASSWORD=<choose-a-strong-password> \
  -v ~/agriscan-data:/app/data \
  agriscan
```

Check that the server is running:

```bash
curl http://localhost:5000/healthz
```

The response should be `{"classes":94,"ok":true}`.

### Step 7: Set up HTTPS with Caddy

Create the Caddy configuration file:

```bash
cat > ~/Caddyfile <<'EOF'
agriscan-zaid.duckdns.org {
  reverse_proxy localhost:5000
}
EOF
```

Start Caddy. It uses host networking so it can reach the AgriScan container on port 5000:

```bash
docker run -d --name caddy --restart always --network host \
  -v ~/Caddyfile:/etc/caddy/Caddyfile \
  -v caddy_data:/data \
  caddy:2
```

Caddy requests the HTTPS certificate automatically. Once it is issued, check:

```bash
curl https://agriscan-zaid.duckdns.org/healthz
```

### Step 8: Configure the ESP32-CAM

Set `SERVER_URL` in the firmware to the HTTPS address:

```cpp
const char* SERVER_URL = "https://agriscan-zaid.duckdns.org";
```

Upload the firmware. The dashboard should show the device as online.

### Updating the application

After changing the code:

```bash
cd ~/agriscan/server
docker build -t agriscan .
docker stop agriscan && docker rm agriscan
docker run -d --name agriscan --restart always \
  -p 5000:5000 -e PORT=5000 \
  -e ADMIN_PASSWORD=<your-password> \
  -v ~/agriscan-data:/app/data agriscan
```

The data folder is kept between updates, so scan history is not lost.

### Stopping and restarting

To save credits, stop the instance from the AWS EC2 console when it is not needed. Note that the public IP address changes after a stop and start unless an Elastic IP is attached, so the DuckDNS record must be updated with the new address.

### Troubleshooting

| Problem | Solution |
|---|---|
| Container keeps restarting with `PermissionError` on `/app/data` | Run `sudo chown -R 1000:1000 ~/agriscan-data` and restart the container |
| Docker build fails with "can't stat static/js" | Run `sudo chown -R ubuntu:ubuntu ~/agriscan && chmod -R u+rwX ~/agriscan` |
| Caddy shows "Unexpected '}'" in its logs | The Caddyfile has a syntax error. Rewrite it with the multi-line format shown in Step 7 |
| ESP32 shows connection refused | Check that `SERVER_URL` uses `https://` and the correct domain, and that the container is running |
| Website does not open after restart | The public IP may have changed. Update the DuckDNS record |

## Security

- **DEVICE_API_KEY:** Only devices that send the matching key in the `X-API-Key` header can upload photos. Set this environment variable on the server when the server is publicly reachable.
- **ADMIN_PASSWORD:** Required to delete or clear scan history.
- **Upload limit:** Uploads larger than 8 MB are rejected.

Example for Windows Command Prompt:

```bat
set DEVICE_API_KEY=your-secret-key
set ADMIN_PASSWORD=your-admin-password
python app.py
```

## Telegram Alerts (Optional)

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy the token it gives you.
2. Send any message to your new bot so it can detect your chat.
3. Open the dashboard, go to Devices & Settings, paste the token, and press **Detect** to find your chat ID.
4. Press **Save**, then **Send test message** to confirm.

The bot token is stored in `server/settings.json`, which is excluded from version control. Never share the token publicly.

## Accuracy and Limitations

- The training datasets are mostly lab and field photos. Images from the ESP32-CAM may differ in lighting, focus, and framing, so real-world accuracy can be lower than the validation accuracy.
- Some crops, such as onion and chilli, have fewer training images, so their accuracy may be lower.
- Predictions below 60% confidence are reported as **UNCERTAIN**, and the dashboard asks for a new photo.
- Treatment information is general. Consult a local agriculture officer before applying any chemical treatment.

## Best Results

- Photograph one leaf at a time, about 10 to 20 cm from the camera, filling most of the frame.
- Use a plain background such as white or grey paper, with good lighting.
- Avoid photos of whole plants, many leaves, or blurry images.

## Dataset Licenses

Some datasets are released under non-commercial licenses (CC BY-NC, CC BY-NC 4.0). This project is for academic and research use only and must not be used in a commercial product.

## Future Work

- Fine-tuning on photos taken with the ESP32-CAM.
- Urdu language interface.
- SMS and WhatsApp alerts.
- Soil sensor integration.
- Edge inference with TinyML.

## Author

Zaid Masood
