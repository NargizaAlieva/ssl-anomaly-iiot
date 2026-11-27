import argparse
import collections
import json
import os
import time

import numpy as np
import onnxruntime as ort
import paho.mqtt.client as mqtt

WIN = 2048


class Detector:

    def __init__(self, bundle_dir, n=3, m=5):
        b = np.load(os.path.join(bundle_dir, "bundle.npz"))
        self.bank, self.threshold = b["bank"], float(b["threshold"])
        self.mean, self.std, self.k = float(b["mean"]), float(b["std"]), int(b["k"])
        self.sess = ort.InferenceSession(os.path.join(bundle_dir, "encoder.onnx"),
                                         providers=["CPUExecutionProvider"])
        self.buffer = np.zeros(0, dtype=np.float32)
        self.recent = collections.deque(maxlen=m)
        self.n, self.alarm, self.count = n, False, 0

    def reset(self):
        self.buffer = np.zeros(0, dtype=np.float32)
        self.recent.clear()
        self.alarm = False

    def feed(self, samples, t_pub, source):
        self.buffer = np.concatenate([self.buffer, np.asarray(samples, dtype=np.float32)])
        results = []
        while len(self.buffer) >= WIN:
            window, self.buffer = self.buffer[:WIN], self.buffer[WIN:]
            t0 = time.perf_counter()
            x = ((window - self.mean) / self.std).reshape(1, 1, WIN)
            e = self.sess.run(None, {"window": x})[0][0]
            score = float(1 - np.sort(self.bank @ e)[-self.k:].mean())
            infer_ms = (time.perf_counter() - t0) * 1000
            anomalous = score > self.threshold
            self.recent.append(anomalous)
            alarm = sum(self.recent) >= self.n
            changed, self.alarm = alarm != self.alarm, alarm
            results.append({"window": self.count, "source": source, "score": round(score, 5),
                            "anomalous": bool(anomalous), "alarm": alarm, "alarm_changed": changed,
                            "infer_ms": round(infer_ms, 2),
                            "latency_ms": round((time.time() - t_pub) * 1000, 2)})
            self.count += 1
        return results


def summary(log, out_csv):
    import pandas as pd
    df = pd.DataFrame(log)
    df.to_csv(out_csv, index=False)
    print("\n=== summary ===")
    print(f"windows: {len(df)}  |  inference median {df.infer_ms.median():.1f} ms, "
          f"max {df.infer_ms.max():.1f} ms  |  end-to-end latency median {df.latency_ms.median():.1f} ms, "
          f"95th pct {df.latency_ms.quantile(0.95):.1f} ms  (window = 171 ms)")
    print(df.groupby("source", sort=False).agg(windows=("score", "size"), anomalous_share=("anomalous", "mean"),
                                               alarm_share=("alarm", "mean")).round(3).to_string())
    print("saved", out_csv)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", default="deploy")
    p.add_argument("--host", default="localhost")
    p.add_argument("--n", type=int, default=3, help="alarm if N of the last M windows are anomalous")
    p.add_argument("--m", type=int, default=5)
    p.add_argument("--log", default=os.path.join("results", "realtime_log.csv"))
    args = p.parse_args()

    det = Detector(args.bundle, args.n, args.m)
    log = []
    print(f"detector ready: threshold {det.threshold:.4f}, alarm rule {args.n} of {args.m}")

    def on_connect(client, userdata, flags, reason_code, properties):
        client.subscribe("plant/motor1/raw")
        print("connected, waiting for data on plant/motor1/raw ...")

    def on_message(client, userdata, msg):
        data = json.loads(msg.payload)
        if data.get("end"):
            if log:
                summary(log, args.log)
                log.clear()
            det.reset()
            return
        for r in det.feed(data["x"], data["t_pub"], data["source"]):
            log.append(r)
            client.publish("plant/motor1/score", json.dumps(r))
            if r["alarm_changed"]:
                client.publish("plant/motor1/alarm", json.dumps(
                    {"window": r["window"], "source": r["source"], "alarm": r["alarm"]}), retain=True)
            flag = "ALARM" if r["alarm"] else ("anomalous" if r["anomalous"] else "ok")
            print(f"window {r['window']:4d}  {r['source']:8}  score {r['score']:.4f}  {flag:9}  "
                  f"infer {r['infer_ms']:5.1f} ms  latency {r['latency_ms']:6.1f} ms")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="edge-detector")
    client.on_connect, client.on_message = on_connect, on_message
    client.connect(args.host, 1883)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()