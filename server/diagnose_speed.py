"""
AI speed ka masla dhoondne ke liye.  Istemal (server folder mein, venv on):
    python diagnose_speed.py
2-4 minute lagenge. Aakhir mein jo output aaye uska screenshot bhej dein.
"""
import os
import sys
import json
import time
import platform
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model", "plant_disease_model.keras")


def child(mode):
    """Alag process mein ek setting ke saath model ki speed naapta hai."""
    if mode == "no_onednn":
        os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import numpy as np
    import tensorflow as tf
    if mode == "fixed_threads":
        n = max(1, (os.cpu_count() or 2) // 2)
        tf.config.threading.set_intra_op_parallelism_threads(n)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    t0 = time.perf_counter()
    a = tf.random.uniform((1000, 1000))
    for _ in range(5):
        tf.matmul(a, a).numpy()
    matmul_ms = (time.perf_counter() - t0) / 5 * 1000
    model = tf.keras.models.load_model(MODEL)
    infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    x = tf.zeros((1, 224, 224, 3))
    infer(x)
    t0 = time.perf_counter()
    for _ in range(2):
        infer(x).numpy()
    print(json.dumps({"mode": mode, "matmul_ms": round(matmul_ms, 1),
                      "photo_ms": round((time.perf_counter() - t0) / 2 * 1000), "tf": tf.__version__}))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(sys.argv[1])
        sys.exit(0)

    print("=" * 60)
    print("System:", platform.platform())
    print("Python:", sys.version.split()[0], "|", platform.machine(), "| bits:", platform.architecture()[0])
    print("CPU:", os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()))
    print("Native arch:", os.environ.get("PROCESSOR_ARCHITEW6432") or os.environ.get("PROCESSOR_ARCHITECTURE", "?"))
    print("Logical CPUs:", os.cpu_count())
    print("=" * 60)
    if not os.path.exists(MODEL):
        sys.exit("Model file nahi mili: " + MODEL)

    for mode in ["default", "no_onednn", "fixed_threads"]:
        print(f"\nTesting '{mode}' ... (intezar karein)")
        r = subprocess.run([sys.executable, __file__, mode], capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if line:
            d = json.loads(line[-1])
            print(f"  matmul test: {d['matmul_ms']} ms | AI per photo: {d['photo_ms']} ms | TF {d['tf']}")
        else:
            print("  FAILED:", (r.stderr or "")[-400:])
    print("\nIs poore output ka screenshot bhej dein.")
