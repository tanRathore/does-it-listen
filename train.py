import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from model import GPT


def windows(split, n, rng, notes=96):
    tok, off = split["tokens"], split["offsets"]
    room = (off[1:] - off[:-1]) // 4 - notes
    ok = np.flatnonzero(room > 0)
    perf = rng.choice(ok, n, p=room[ok] / room[ok].sum())
    start = off[perf] + 4 * rng.integers(0, room[perf])
    x = tok[start[:, None] + np.arange(4 * notes)]
    return np.concatenate([np.full((n, 1), D.SOW, np.uint8), x], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="weights/model.pt")
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train, test = dict(np.load("data/train.npz")), dict(np.load("data/test.npz"))
    val = torch.from_numpy(windows(test, 256, np.random.default_rng(1))).long().to(dev)

    model = GPT(D.VOCAB).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), "device", dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=max(0.05, 2 / args.steps))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        x = torch.from_numpy(windows(train, args.batch, rng)).long().to(dev)
        loss = F.cross_entropy(model(x[:, :-1]).reshape(-1, D.VOCAB), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                v = np.mean([F.cross_entropy(model(c[:, :-1]).reshape(-1, D.VOCAB), c[:, 1:].reshape(-1)).item()
                             for c in val.split(64)])
            model.train()
            print(f"step {step} loss {loss.item():.3f} val {v:.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
            torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
    main()
