import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch

import data as D
import listen as L
from model import GPT

TYPES = {".html": "text/html", ".json": "application/json", ".png": "image/png"}
S = {}


def answer(req):
    notes = np.array(req["notes"], dtype=np.float64)
    notes = notes[np.argsort(notes[:, 0], kind="stable")][-48:]
    call = D.encode(notes[:, 0], notes[:, 1], notes[:, 2], notes[:, 3])
    others = np.stack([L.canonical(p[-len(call):]) for p in S["pool"]])
    c, o = (torch.from_numpy(a).long().to(S["dev"]) for a in (call, others))
    gen = torch.Generator().manual_seed(int(req["seed"]))
    resp = L.sample(S["model"], c[None], int(req["length"]), float(req["temperature"]), gen)[0]
    gain = L.listening(S["model"], c[None], resp[None], o[None])[0]
    threads = L.threads(S["model"], c, resp, o[:8])
    start, pitch, dur, vel = D.decode(resp.cpu().numpy())
    return {"response": [[round(float(notes[-1, 0] + a), 3), int(b), round(float(d), 3), int(v)]
                         for a, b, d, v in zip(start, pitch, dur, vel)],
            "bits_per_note": gain.mean().item(), "per_note": gain.tolist(),
            "attribution": threads.sum(1).tolist(), "threads": [[round(v, 2) for v in row] for row in threads.tolist()]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        rel = "static/index.html" if self.path == "/" else self.path.lstrip("/").split("?")[0]
        path = os.path.realpath(rel)
        inside = any(path.startswith(os.path.realpath(d) + os.sep) for d in ("static", "results"))
        if not inside or not os.path.isfile(path):
            self.send_error(404)
            return
        self.reply(open(path, "rb").read(), TYPES.get(os.path.splitext(path)[1], "application/octet-stream"))

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply(json.dumps(answer(req)).encode(), "application/json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/model.pt")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    S["dev"] = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    S["model"] = GPT(D.VOCAB)
    S["model"].load_state_dict(torch.load(args.weights, map_location="cpu"))
    S["model"].to(S["dev"]).eval()
    S["pool"] = np.array(json.load(open("static/samples.json"))["pool"], dtype=np.uint8)
    print("model on", S["dev"])
    print(f"open http://localhost:{args.port}")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
