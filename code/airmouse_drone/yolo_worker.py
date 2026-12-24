import argparse
from contextlib import redirect_stdout
import json
import struct
import sys
import cv2
import numpy as np
from survivor_core import plausible_survivor_box


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--confidence", type=float, default=0.50)
    args = p.parse_args()
    with redirect_stdout(sys.stderr):
        import torch
        from ultralytics import YOLO

        model = YOLO(args.weights)
        names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        if names != ["survivor_dummy"]:
            raise ValueError(f"Expected exactly survivor_dummy; found {names}")
        device = "cpu"
    print(json.dumps({"ready": True, "device": device}), flush=True)
    stream = sys.stdin.buffer
    while True:
        header = stream.read(8)
        if not header:
            return
        if len(header) != 8:
            raise EOFError("Invalid frame header")
        width, height = struct.unpack(">II", header)
        size = width * height * 3
        if size > 10_000_000:
            raise ValueError("Frame too large")
        payload = stream.read(size)
        if len(payload) != size:
            raise EOFError("Incomplete frame")
        frame = np.frombuffer(payload, np.uint8).reshape(height, width, 3).copy()
        with redirect_stdout(sys.stderr):
            result = model.predict(
                frame, imgsz=416, conf=args.confidence, classes=[0], device=device, verbose=False
            )[0]
        boxes = []
        for box in result.boxes:
            boxes.append(
                {
                    "class": "survivor_dummy",
                    "confidence": float(box.conf[0].item()),
                    "xyxy": [float(v) for v in box.xyxy[0].tolist()],
                }
            )

        boxes = [b for b in boxes if plausible_survivor_box(b["xyxy"], width, height)]
        for b in boxes:
            x1, y1, x2, y2 = map(round, b["xyxy"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 195, 250), 2)
            cv2.putText(
                frame,
                f"Survivor dummy {b['confidence']:.2f}",
                (x1, max(14, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (20, 195, 250),
                2,
                cv2.LINE_AA,
            )
        print(json.dumps(boxes), flush=True)
        sys.stdout.buffer.write(frame.tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
