/*
 * =====================================================================
 *  AgriScan AI v2 - ESP32-CAM Firmware
 *  Board  : AI Thinker ESP32-CAM (OV2640 camera)
 *  Kaam   : Plant ki photo le kar server (laptop ya cloud) ko bhejna.
 *
 *  Local server : SERVER_URL = "http://192.168.1.100:5000"
 *  Cloud server : SERVER_URL = "https://username-agriscan.hf.space"
 *
 *  Sirf neeche "SETTINGS" wala hissa change karna hai.
 * =====================================================================
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// ========================= SETTINGS (YAHAN CHANGE KAREIN) =========================
const char* WIFI_SSID      = "Pixel";              // WiFi ka naam (sirf 2.4 GHz)
const char* WIFI_PASSWORD  = "zaidbutt111";          // WiFi ka password
const char* SERVER_URL     = "https://agriscan-zaid.duckdns.org";   // Akhir mein "/" mat lagayein
const char* DEVICE_API_KEY = "";                            // Server ka DEVICE_API_KEY (local par khali chhor dein)
const char* DEVICE_ID      = "esp32cam-01";                 // Dashboard par ye naam dikhega
const bool  USE_FLASH      = true;                          // Photo ke waqt flash LED
// ==================================================================================

#define FLASH_LED_PIN 4

// AI Thinker ESP32-CAM camera pins (change mat karein)
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

int captureIntervalSec = 0;              // Dashboard se set hota hai (0 = sirf button)
unsigned long lastPollMs = 0;
unsigned long lastCaptureMs = 0;
unsigned long pollEveryMs = 1000;        // Cloud (https) par 2000 ho jata hai
bool isHttps = false;
int failedPolls = 0;

WiFiClient plainClient;
WiFiClientSecure secureClient;

// HTTP ya HTTPS ke hisaab se connection shuru karta hai
bool beginRequest(HTTPClient& http, const String& url) {
  if (isHttps) {
    secureClient.setInsecure();          // Certificate check skip (student project ke liye theek)
    return http.begin(secureClient, url);
  }
  return http.begin(plainClient, url);
}

void addAuthHeaders(HTTPClient& http) {
  http.addHeader("X-Device-ID", DEVICE_ID);
  if (strlen(DEVICE_API_KEY) > 0) http.addHeader("X-API-Key", DEVICE_API_KEY);
}

// ----------------------------- Camera -----------------------------
bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;      // 640x480
    config.jpeg_quality = 10;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
    config.grab_mode    = CAMERA_GRAB_LATEST;
  } else {
    Serial.println("[WARN] PSRAM nahi mili - chhoti photo use hogi");
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 12;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[ERROR] Camera init failed: 0x%x\n", err);
    return false;
  }
  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_lenc(s, 1);
    // Photo ulti aaye to in lines ka comment hatayein:
    // s->set_vflip(s, 1);
    // s->set_hmirror(s, 1);
  }
  return true;
}

// ----------------------------- WiFi -----------------------------
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.printf("[WiFi] '%s' se connect ho raha hai", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("[WiFi] Connected! IP: ");
    Serial.println(WiFi.localIP());
    Serial.printf("[WiFi] Signal: %d dBm | Server: %s\n", WiFi.RSSI(), SERVER_URL);
  } else {
    Serial.println("[WiFi] Connect nahi hua. 5 second baad restart...");
    delay(5000);
    ESP.restart();
  }
}

// ----------------------------- Photo le kar bhejna -----------------------------
void captureAndSend() {
  if (USE_FLASH) {
    digitalWrite(FLASH_LED_PIN, HIGH);
    delay(150);
  }
  camera_fb_t* fb = esp_camera_fb_get();       // purana frame phenk do
  if (fb) esp_camera_fb_return(fb);
  fb = esp_camera_fb_get();
  if (USE_FLASH) digitalWrite(FLASH_LED_PIN, LOW);

  if (!fb) {
    Serial.println("[ERROR] Photo capture fail hui");
    return;
  }
  Serial.printf("[CAM] Photo: %u bytes (%ux%u). Bhej raha hoon...\n", fb->len, fb->width, fb->height);

  HTTPClient http;
  if (!beginRequest(http, String(SERVER_URL) + "/api/upload")) {
    Serial.println("[ERROR] Server URL ghalat hai");
    esp_camera_fb_return(fb);
    return;
  }
  http.setTimeout(30000);
  http.addHeader("Content-Type", "image/jpeg");
  addAuthHeaders(http);

  int code = http.POST(fb->buf, fb->len);
  esp_camera_fb_return(fb);

  if (code == 200) {
    Serial.println("[SERVER] " + http.getString());
  } else if (code == 401) {
    Serial.println("[ERROR] 401: DEVICE_API_KEY ghalat hai (server wali key daalein)");
  } else {
    Serial.printf("[ERROR] Upload fail, HTTP %d (%s)\n", code, http.errorToString(code).c_str());
  }
  http.end();
}

// ----------------------------- Dashboard commands -----------------------------
// Server jawab: "capture=1&interval=10"
bool pollServer() {
  HTTPClient http;
  String url = String(SERVER_URL) + "/api/command?device=" + DEVICE_ID +
               "&rssi=" + String(WiFi.RSSI()) + "&ip=" + WiFi.localIP().toString();
  if (!beginRequest(http, url)) return false;
  http.setTimeout(isHttps ? 8000 : 3000);
  addAuthHeaders(http);
  int code = http.GET();

  bool doCapture = false;
  if (code == 200) {
    failedPolls = 0;
    String body = http.getString();
    doCapture = body.indexOf("capture=1") >= 0;
    int idx = body.indexOf("interval=");
    if (idx >= 0) {
      int v = body.substring(idx + 9).toInt();
      if (v != captureIntervalSec) {
        captureIntervalSec = v;
        Serial.printf("[CMD] Auto-capture interval: %d sec\n", captureIntervalSec);
      }
    }
  } else {
    failedPolls++;
    if (code == 401) Serial.println("[ERROR] 401: DEVICE_API_KEY ghalat hai");
    else if (failedPolls % 10 == 1)
      Serial.printf("[WARN] Server se rabta nahi (HTTP %d %s)\n", code, http.errorToString(code).c_str());
  }
  http.end();
  return doCapture;
}

// ----------------------------- Setup & Loop -----------------------------
void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== AgriScan AI v2 - ESP32-CAM ===");

  isHttps = String(SERVER_URL).startsWith("https://");
  pollEveryMs = isHttps ? 2000 : 1000;
  Serial.printf("[CFG] Mode: %s\n", isHttps ? "CLOUD (HTTPS)" : "LOCAL (HTTP)");

  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);

  if (!initCamera()) {
    Serial.println("[ERROR] Camera start nahi hua. Ribbon cable check karein. Restart...");
    delay(5000);
    ESP.restart();
  }
  Serial.println("[CAM] Camera ready");
  connectWiFi();
  lastCaptureMs = millis();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[WiFi] Connection gaya, dobara connect...");
    connectWiFi();
    return;
  }
  if (millis() - lastPollMs >= pollEveryMs) {
    lastPollMs = millis();
    if (pollServer()) {
      Serial.println("[CMD] Dashboard: Capture Now");
      captureAndSend();
      lastCaptureMs = millis();
    }
  }
  if (captureIntervalSec > 0 &&
      millis() - lastCaptureMs >= (unsigned long)captureIntervalSec * 1000UL) {
    captureAndSend();
    lastCaptureMs = millis();
  }
  delay(10);
}
