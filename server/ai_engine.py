"""
AI Engine: model load, fast prediction, Test-Time Augmentation (TTA) aur Grad-CAM heatmap.
v1 (MobileNetV2) aur v2 (EfficientNetV2) dono models ke saath chalta hai.
"""
import os
import time
import threading

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # Kuch Intel CPUs par oneDNN model ko ~300x dheema karta tha

import numpy as np
import tensorflow as tf
from PIL import Image

keras = tf.keras


def _jet(v):
    """0..1 values -> RGB 'jet' colours (blue = kam, red = zyada)"""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def _otsu(values):
    """Otsu threshold for a 1-D array of 0..255 values"""
    hist = np.bincount(values.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    sum_all = np.dot(np.arange(256), hist)
    w_b = sum_b = 0.0
    best_t, best_var = 0, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def find_leaf_box(img, pad=0.12):
    """
    Saade background par patta dhoond kar us ka box deta hai (fractions 0..1: x0, y0, x1, y1).
    Patta na mile ya pehle se frame bhar raha ho to None.
    Tareeqa: background ka rang (photo ke beech wale hisse ke kinaron se) -> har pixel ka us se farq
    + saturation -> Otsu threshold -> sab se bara jura hua hissa -> box.
    """
    w0, h0 = img.size
    small = img.convert("RGB").copy()
    small.thumbnail((160, 160))
    a = np.asarray(small, dtype=np.float32)
    h, w, _ = a.shape
    # background rang: andar wale frame (10% andar) ke kinare -> table/kinare ki kali patti ka asar kam
    m = max(2, int(min(h, w) * 0.1))
    ring = np.concatenate([a[m, m:w - m], a[h - m - 1, m:w - m], a[m:h - m, m], a[m:h - m, w - m - 1]])
    bg = np.median(ring, axis=0)
    dist = np.linalg.norm(a - bg, axis=2)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6) * 255
    score = np.clip(0.7 * dist + 0.5 * sat, 0, 255)
    t = _otsu(score)
    if t < 25:                                   # background aur patta mein farq hi nahi
        return None
    mask = score > t
    # sirf beech wale hisse ka sab se bara jura hua component (kinare ki table/saaye ignore)
    from collections import deque
    seen = np.zeros_like(mask)
    best, best_size = None, 0
    cy, cx = h / 2, w / 2
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                q = deque([(y, x)]); seen[y, x] = True
                ys, xs = [], []
                while q:
                    py, px = q.popleft(); ys.append(py); xs.append(px)
                    for ny, nx in ((py + 1, px), (py - 1, px), (py, px + 1), (py, px - 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; q.append((ny, nx))
                ys, xs = np.array(ys), np.array(xs)
                touches = int(ys.min() == 0) + int(ys.max() == h - 1) + int(xs.min() == 0) + int(xs.max() == w - 1)
                # kinaron ko chhoone wale hisse (table, saaye) ko kam ahmiyat
                size = len(ys) * (0.03 if touches >= 2 else 0.6 if touches == 1 else 1.0)
                # beech ke qareeb wale ko thori tarjeeh
                size *= 1.0 - 0.4 * min(1.0, np.hypot(ys.mean() - cy, xs.mean() - cx) / np.hypot(cy, cx))
                if size > best_size:
                    best_size, best = size, (ys, xs)
    if best is None:
        return None
    ys, xs = best
    area = len(ys) / float(h * w)
    if area < 0.01:                              # bohat chhota -> shayad noise
        return None
    y0, y1 = np.percentile(ys, 1), np.percentile(ys, 99) + 1
    x0, x1 = np.percentile(xs, 1), np.percentile(xs, 99) + 1
    bw, bh = x1 - x0, y1 - y0
    if bw * bh > 0.80 * w * h:                   # patta pehle hi frame bhar raha hai
        return None
    side = max(bw, bh) * (1 + 2 * pad)           # square box + padding
    mx_, my_ = (x0 + x1) / 2, (y0 + y1) / 2
    side = min(side, max(w, h))
    bx0 = min(max(0.0, mx_ - side / 2), max(0.0, w - side))
    by0 = min(max(0.0, my_ - side / 2), max(0.0, h - side))
    bx1, by1 = min(w, bx0 + side), min(h, by0 + side)
    return tuple(round(float(v), 4) for v in (bx0 / w, by0 / h, bx1 / w, by1 / h))


def crop_box(img, box):
    if not box:
        return img
    w, h = img.size
    return img.crop((int(box[0] * w), int(box[1] * h), int(round(box[2] * w)), int(round(box[3] * h))))


class AIEngine:
    def __init__(self, model_path, img_size):
        self.size = img_size
        self.model = keras.models.load_model(model_path)
        self.num_classes = int(self.model.output_shape[-1])
        self.lock = threading.Lock()

        spec = tf.TensorSpec([None, img_size, img_size, 3], tf.float32)
        self._infer = tf.function(lambda a: self.model(a, training=False), input_signature=[spec])

        self._cam_ready = self._build_gradcam()

        # warm-up: pehli call par graph compile hota hai
        self._infer(tf.zeros((1, img_size, img_size, 3)))
        self._infer(tf.zeros((4, img_size, img_size, 3)))
        t0 = time.perf_counter()
        for _ in range(3):
            self._infer(tf.zeros((1, img_size, img_size, 3))).numpy()
        self.speed_ms = (time.perf_counter() - t0) / 3 * 1000

    # ------------------------------------------------------------------ prediction
    def _to_array(self, img):
        return np.asarray(img.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32)

    def predict(self, img, tta=True):
        """PIL image -> (probabilities, milliseconds). TTA: 4 versions ka average."""
        x = self._to_array(img)
        batch = [x]
        if tta:
            w, h = img.size
            zoom = img.crop((int(w * 0.06), int(h * 0.06), int(w * 0.94), int(h * 0.94)))
            batch += [x[:, ::-1], x[::-1, :], self._to_array(zoom)]
        t0 = time.perf_counter()
        with self.lock:
            probs = self._infer(tf.constant(np.stack(batch))).numpy()
        ms = (time.perf_counter() - t0) * 1000
        return probs.mean(axis=0), ms

    # ------------------------------------------------------------------ Grad-CAM
    def _build_gradcam(self):
        """Model ko 3 hisson mein todta hai: preprocessing -> CNN backbone -> classifier head"""
        try:
            layers = [l for l in self.model.layers if not isinstance(l, keras.layers.InputLayer)]
            idx = max(range(len(layers)),
                      key=lambda i: len(layers[i].layers) if isinstance(layers[i], keras.Model) else -1)
            backbone = layers[idx]
            if not isinstance(backbone, keras.Model) or len(backbone.output.shape) != 4:
                raise ValueError("CNN backbone nahi mila")
            pre, head = layers[:idx], layers[idx + 1:]
            spec = [tf.TensorSpec([1, self.size, self.size, 3], tf.float32), tf.TensorSpec([], tf.int32)]

            @tf.function(input_signature=spec)
            def cam_fn(x, cls):
                h = x
                for l in pre:
                    h = l(h, training=False)
                with tf.GradientTape() as tape:
                    feats = backbone(h, training=False)
                    tape.watch(feats)
                    out = feats
                    for l in head:
                        if l is head[-1] and isinstance(l, keras.layers.Dense):
                            out = tf.matmul(out, l.kernel) + l.bias          # softmax se pehle ke logits
                        else:
                            out = l(out, training=False)
                    score = tf.gather(out[0], cls)
                grads = tape.gradient(score, feats)
                weights = tf.reduce_mean(grads, axis=(1, 2))
                cam = tf.nn.relu(tf.reduce_sum(feats * weights[:, None, None, :], axis=-1))[0]
                return cam / (tf.reduce_max(cam) + 1e-8)

            self._cam_fn = cam_fn
            cam_fn(tf.zeros((1, self.size, self.size, 3)), tf.constant(0))   # warm-up
            return True
        except Exception as e:  # heatmap optional hai; prediction phir bhi chalegi
            print(f"[AI] Grad-CAM disabled: {e}")
            return False

    @property
    def gradcam_available(self):
        return self._cam_ready

    def gradcam(self, img, class_idx, alpha=0.6):
        """PIL image + class -> PIL image jis par heatmap overlay ho (laal = AI ne yahan dekha)."""
        if not self._cam_ready:
            raise RuntimeError("Grad-CAM is model ke liye available nahi")
        x = self._to_array(img)[None, ...]
        with self.lock:
            cam = self._cam_fn(tf.constant(x), tf.constant(int(class_idx), tf.int32)).numpy()
        w, h = img.size
        cam_img = Image.fromarray(np.uint8(np.clip(cam, 0, 1) * 255)).resize((w, h), Image.BICUBIC)
        c = np.asarray(cam_img, dtype=np.float32) / 255.0
        base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        # sirf wazeh attention (>20%) par rang; baaqi photo saaf dikhe
        a = (alpha * np.power(np.clip((c - 0.2) / 0.8, 0, 1), 0.7))[..., None]
        out = base * (1 - a) + _jet(c) * a
        return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))
