"""Serve the pill inspection camera demo on the local machine."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
from matplotlib import colormaps
from PIL import Image, UnidentifiedImageError
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classification.pill_demo import PillDemo, add_model_arguments
from src.runner import normalize_array

HOST = "127.0.0.1"
MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_FRAME_PIXELS = 1024 * 1024
FRAME_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG"}


def image_url(image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render_heatmap(prediction):
    colors = colormaps["magma"](normalize_array(prediction.heatmap), bytes=True)[..., :3]
    overlay = Image.fromarray(np.ascontiguousarray(colors))
    return Image.blend(prediction.detector_view, overlay, 0.65)


def make_handler(demo, page):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json_response(self, status, payload):
            self.respond(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/":
                self.respond(200, page, "text/html; charset=utf-8")
            elif route == "/api/config":
                self.json_response(200, {"threshold": demo.threshold})
            else:
                self.json_response(404, {"error": "Page not found."})

        def do_POST(self):
            if urlsplit(self.path).path != "/api/predict":
                self.json_response(404, {"error": "Endpoint not found."})
                return
            image_format = FRAME_FORMATS.get(self.headers.get_content_type())
            if image_format is None:
                self.json_response(415, {"error": "Send a PNG or JPEG camera frame."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                raw_threshold = self.headers.get("X-Anomaly-Threshold")
                threshold = float(raw_threshold) if raw_threshold is not None else None
                if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
                    raise ValueError
            except ValueError:
                self.json_response(400, {"error": "Invalid frame size or threshold."})
                return
            if not 0 < size <= MAX_FRAME_BYTES:
                self.json_response(413, {"error": "Frame is empty or larger than 4 MB."})
                return
            try:
                with Image.open(BytesIO(self.rfile.read(size)), formats=(image_format,)) as source:
                    if source.width * source.height > MAX_FRAME_PIXELS:
                        self.json_response(413, {"error": "Frame resolution is too large."})
                        return
                    frame = source.convert("RGB")
            except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
                self.json_response(400, {"error": "Could not read the camera frame."})
                return
            try:
                with lock:
                    started = perf_counter()
                    prediction = demo.predict(frame, threshold=threshold)
                    payload = prediction.summary()
                    payload.update(
                        heatmap=image_url(render_heatmap(prediction)),
                        crop=image_url(frame.crop(prediction.roi)) if prediction.roi is not None else None,
                        elapsed_ms=round((perf_counter() - started) * 1000),
                    )
            except Exception:
                logging.exception("Camera frame inference failed")
                self.json_response(500, {"error": "Inference failed. Check the terminal for details."})
                return
            self.json_response(200, payload)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4, help="Number of PyTorch CPU threads.")
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.port <= 65535:
        parser.error("threads must be positive and port must be between 1 and 65535")
    torch.set_num_threads(args.threads)
    page = Path(__file__).with_name("pill_demo.html").read_bytes()
    print("Loading PatchCore and preparing the CLIP classifier...", flush=True)
    demo = PillDemo(args)
    demo.prepare_classifier()
    with ThreadingHTTPServer((HOST, args.port), make_handler(demo, page)) as server:
        print(f"Camera demo ready at http://{HOST}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
