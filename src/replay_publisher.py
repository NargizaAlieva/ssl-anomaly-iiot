import argparse
import json
import time

import paho.mqtt.client as mqtt

from data.cwru import load_signal, split_by_time

FS = 12000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", default=["99.mat", "107.mat", "98.mat", "132.mat"],
                   help="recordings to play one after another (normal 2 HP, inner race 2 HP, ...)")
    p.add_argument("--part", choices=["train", "val", "test", "all"], default="test")
    p.add_argument("--chunk", type=int, default=1024, help="samples per message (85 ms)")
    p.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    p.add_argument("--host", default="localhost")
    p.add_argument("--topic", default="plant/motor1/raw")
    args = p.parse_args()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="replay-publisher")
    client.connect(args.host, 1883)
    client.loop_start()

    seq = 0
    period = args.chunk / FS / args.speed
    for name in args.files:
        x = load_signal(name)
        if args.part != "all":
            x = split_by_time(x)[args.part]
        n_chunks = len(x) // args.chunk
        print(f"playing {name}: {n_chunks} chunks, {n_chunks * args.chunk / FS:.1f} s")
        next_t = time.perf_counter()
        for i in range(n_chunks):
            chunk = x[i * args.chunk:(i + 1) * args.chunk]
            msg = {"seq": seq, "t_pub": time.time(), "source": name, "x": chunk.round(6).tolist()}
            client.publish(args.topic, json.dumps(msg), qos=0)
            seq += 1
            next_t += period
            time.sleep(max(0.0, next_t - time.perf_counter()))

    time.sleep(0.5)
    client.publish(args.topic, json.dumps({"end": True}))
    time.sleep(0.5)
    client.loop_stop()
    client.disconnect()
    print(f"done: {seq} chunks sent")


if __name__ == "__main__":
    main()