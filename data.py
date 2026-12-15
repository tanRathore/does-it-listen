import argparse
import csv
import os
import zlib

import numpy as np

SOW = 0
N_SHIFT, N_PITCH, N_DUR, N_VEL = 73, 88, 60, 16
SHIFT0 = 1
PITCH0 = SHIFT0 + N_SHIFT
DUR0 = PITCH0 + N_PITCH
VEL0 = DUR0 + N_DUR
VOCAB = VEL0 + N_VEL


def encode(start, pitch, dur, vel):
    start, dur = np.asarray(start, dtype=np.float64), np.asarray(dur, dtype=np.float64)
    pitch, vel = np.asarray(pitch, dtype=np.int64), np.asarray(vel, dtype=np.int64)
    order = np.lexsort((pitch, start))
    start, pitch, dur, vel = start[order], pitch[order], dur[order], vel[order]
    gap = np.diff(start, prepend=start[:1])
    out = np.zeros((len(start), 4), dtype=np.uint8)
    out[:, 0] = SHIFT0 + np.minimum(N_SHIFT - 1, np.rint(8 * np.log2(1 + gap / 0.01)))
    out[:, 1] = PITCH0 + np.clip(pitch - 21, 0, N_PITCH - 1)
    out[:, 2] = DUR0 + np.minimum(N_DUR - 1, np.rint(6 * np.log2(1 + np.maximum(dur, 0) / 0.01)))
    out[:, 3] = VEL0 + np.clip(vel // 8, 0, N_VEL - 1)
    return out.reshape(-1)


def decode(tokens):
    t = np.asarray(tokens, dtype=np.int64).reshape(-1, 4)
    start = np.cumsum(0.01 * (2 ** ((t[:, 0] - SHIFT0) / 8) - 1))
    pitch = t[:, 1] - PITCH0 + 21
    dur = 0.01 * (2 ** ((t[:, 2] - DUR0) / 6) - 1)
    vel = 8 * (t[:, 3] - VEL0) + 4
    return start, pitch, dur, vel


def held_out(folder):
    return zlib.crc32(folder.encode()) % 10 == 0


def main():
    import symusic

    ap = argparse.ArgumentParser()
    ap.add_argument("--asap", default="data/asap")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.asap, "metadata.csv"))))
    splits = {"train": [], "test": []}
    for r in rows:
        score = symusic.Score(os.path.join(args.asap, r["midi_performance"]), ttype="second")
        n = [tr.notes.numpy() for tr in score.tracks if len(tr.notes)]
        tok = encode(*(np.concatenate([x[k] for x in n]) for k in ("time", "pitch", "duration", "velocity")))
        splits["test" if held_out(r["folder"]) else "train"].append((tok, r["composer"], r["folder"]))

    for name, perfs in splits.items():
        tokens = np.concatenate([p[0] for p in perfs])
        offsets = np.cumsum([0] + [len(p[0]) for p in perfs])
        np.savez(os.path.join(args.out, name + ".npz"), tokens=tokens, offsets=offsets,
                 composer=np.array([p[1] for p in perfs]), piece=np.array([p[2] for p in perfs]))
        print(name, len(perfs), "performances", len({p[2] for p in perfs}), "pieces", len(tokens) // 4, "notes")


if __name__ == "__main__":
    main()
