import argparse
import json
import os

import numpy as np
import torch

import data as D
import listen as L
from measure import ci, pairs, strangers
from model import GPT

TICKS, MAX_TIME, MAX_DUR, MAX_NOTE = 100, 10000, 1000, 16512
DUR0, NOTE0 = MAX_TIME, MAX_TIME + MAX_DUR
REST = NOTE0 + MAX_NOTE
AUTOREGRESS = REST + 1 + MAX_TIME + MAX_DUR + MAX_NOTE + 1


def notes(tokens, after=0):
    start, pitch, dur, _ = D.decode(tokens)
    return [(after + int(round(TICKS * a)), min(int(round(TICKS * c)), MAX_DUR - 1), int(b)) for a, b, c in zip(start, pitch, dur)]


def phrase(call, resp):
    head = notes(call) if len(call) else []
    at = head[-1][0] if head else 0
    if isinstance(resp, list):
        tail = []
        for gap, dur, pitch in resp:
            at += gap
            tail.append((at, dur, pitch))
        return head, tail
    return head, notes(resp, at) if len(resp) else []


def flatten(events, prev=0):
    out = []
    for t, d, p in events:
        t = min(t, MAX_TIME - 1)
        while t > prev + TICKS:
            prev += TICKS
            out += [prev, DUR0, REST]
        out += [t, DUR0 + d, NOTE0 + p]
        prev = t
    return out


def batch(seqs, dev):
    x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x.to(dev)


def masked(logits, kind, floor):
    rest = logits[..., REST:REST + 1]
    if kind == 0:
        part = logits[..., :MAX_TIME].masked_fill(torch.arange(MAX_TIME, device=logits.device) < floor[..., None], -float("inf"))
    else:
        part = logits[..., DUR0:NOTE0] if kind == 1 else logits[..., NOTE0:REST]
    return torch.log_softmax(torch.cat([part, rest], -1).float(), -1)


def index(tok, kind):
    return torch.where(tok == REST, [MAX_TIME, MAX_DUR, MAX_NOTE][kind], tok - [0, DUR0, NOTE0][kind]).clamp_min(0)


def resp_logp(model, calls, resps, step=24):
    out = []
    for i in range(0, len(calls), step):
        pairs_ = [phrase(c, r) for c, r in zip(calls[i:i + step], resps[i:i + step])]
        seqs = [[AUTOREGRESS] + flatten(h + r) for h, r in pairs_]
        first = [1 + len(flatten(h)) for h, _ in pairs_]
        x = batch(seqs, model.device)
        with torch.no_grad():
            logits = model(x).logits[:, :-1]
        total = torch.zeros(len(seqs), device=x.device)
        for kind in range(3):
            tgt = x[:, 1 + kind::3]
            floor = torch.cat([torch.zeros_like(tgt[:, :1]), x[:, 1::3][:, :tgt.shape[1] - 1]], 1)
            lp = masked(logits[:, kind::3], kind, floor).gather(2, index(tgt, kind)[..., None])[..., 0]
            pos = 1 + kind + 3 * torch.arange(tgt.shape[1], device=x.device)
            keep = (pos[None] >= torch.tensor(first, device=x.device)[:, None]) & (pos[None] < torch.tensor([len(s) for s in seqs], device=x.device)[:, None])
            total += torch.where(keep, lp, 0.0).sum(1)
        out.append(total / np.log(2))
    return torch.cat(out).cpu().numpy()


def listening(model, calls, resps, others, n=16):
    k = others.shape[1]
    own = resp_logp(model, calls, resps)
    alt = resp_logp(model, others.reshape(-1, others.shape[-1]), [r for r in resps for _ in range(k)])
    return (own - alt.reshape(-1, k).mean(1)) / n


def sample(model, calls, n, temperature=1.0, gen=None, limit=80):
    heads = [notes(c) if len(c) else [] for c in calls]
    seqs = [[AUTOREGRESS] + flatten(h) for h in heads]
    last = [h[-1][0] if h else 0 for h in heads]
    prev = list(last)
    got = [[] for _ in calls]
    for _ in range(limit):
        live = [i for i, g in enumerate(got) if len(g) < n and last[i] < MAX_TIME - 2 * TICKS]
        if not live:
            break
        new = [[] for _ in live]
        for kind in range(3):
            u = torch.rand((len(calls), [MAX_TIME, MAX_DUR, MAX_NOTE][kind] + 1), generator=gen).clamp_min(1e-12)
            for a in range(0, len(live), 32):
                part = live[a:a + 32]
                x = batch([seqs[i] + new[a + j] for j, i in enumerate(part)], model.device)
                size = torch.tensor([len(seqs[i]) + len(new[a + j]) for j, i in enumerate(part)], device=x.device)
                with torch.no_grad():
                    logits = model(x).logits[torch.arange(len(part), device=x.device), size - 1]
                lp = masked(logits, kind, torch.tensor([last[i] for i in part], device=x.device)) / temperature
                if kind == 2:
                    lp[:, 128:MAX_NOTE] = -float("inf")
                pick = (lp - torch.log(-torch.log(u[part].to(x.device)))).argmax(-1).cpu().tolist()
                for j, v in enumerate(pick):
                    new[a + j].append(REST if v == [MAX_TIME, MAX_DUR, MAX_NOTE][kind] else v + [0, DUR0, NOTE0][kind])
        for j, i in enumerate(live):
            t, d, p = new[j]
            if REST in (t, d):
                t, d, p = last[i] + TICKS, DUR0, REST
            seqs[i] += [t, d, p]
            last[i] = t
            if p != REST:
                got[i].append((t - prev[i], d - DUR0, p - NOTE0))
                prev[i] = t
    return got


def tokens(events, n):
    out = np.zeros((n, 4), dtype=np.uint8)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = D.SHIFT0, D.PITCH0 + 39, D.DUR0, D.VEL0 + 8
    for i, (gap, dur, pitch) in enumerate(events[:n]):
        out[i, 0] = D.SHIFT0 + min(D.N_SHIFT - 1, np.rint(8 * np.log2(1 + gap / TICKS / 0.01)))
        out[i, 1] = D.PITCH0 + np.clip(pitch - 21, 0, D.N_PITCH - 1)
        out[i, 2] = D.DUR0 + min(D.N_DUR - 1, np.rint(6 * np.log2(1 + dur / TICKS / 0.01)))
    return out.reshape(-1)


def small(path, dev):
    model = GPT(D.VOCAB)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["stanford-crfm/music-small-800k", "stanford-crfm/music-medium-800k"])
    ap.add_argument("--weights", default="weights/model.pt")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results/amt.json")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    rng = np.random.default_rng(0)
    test = dict(np.load("data/test.npz"))
    calls, real, piece = pairs(test, args.n, 16, 16, rng)
    others = calls[strangers(piece, 16, rng)]
    parrot = calls.copy()
    parrot[:, 0] = real[:, 0]
    markov = np.stack([L.continuator(c, 16, rng) for c in calls])
    up = np.stack([L.transpose(c, 6) for c in calls])
    mine = small(args.weights, dev)

    def T(a):
        return torch.from_numpy(np.ascontiguousarray(a)).long().to(dev)

    def judge_small(resps):
        return torch.cat([L.listening(mine, T(calls[i:i + 20]), T(resps[i:i + 20]), T(others[i:i + 20])).mean(1)
                          for i in range(0, len(calls), 20)]).cpu().numpy()

    gen = torch.Generator().manual_seed(0)
    played = {"small model": L.sample(mine, T(calls), 16, 1.0, gen).cpu().numpy()}
    res = {"n": args.n, "answers": "piano notes only", "players": {}, "tritone": {}}
    judges = {"small model": lambda resps: judge_small(np.stack([tokens(r, 16) for r in resps]) if isinstance(resps, list) else resps)}
    for name in args.models:
        print("loading", name, flush=True)
        model = AutoModelForCausalLM.from_pretrained(name).to(dev).eval()
        short = name.rstrip("/").split("/")[-1]
        gen.manual_seed(1)
        a = sample(model, calls, 16, 1.0, gen)
        gen.manual_seed(1)
        b = sample(model, up, 16, 1.0, gen)
        played[short] = a
        played[short + ", call hidden"] = sample(model, calls[:, :0], 16, 1.0, gen)
        pa, pb = (np.array([[p for _, _, p in r] + [60] * (16 - len(r)) for r in v]) for v in (a, b))
        shift = np.array([int(np.argmax([(np.roll(np.bincount(x % 12, minlength=12), k) * np.bincount(y % 12, minlength=12)).sum()
                                         for k in range(12)])) for x, y in zip(pa, pb)])
        res["tritone"][short] = {"followed": float((shift == 6).mean()), "unchanged": float((shift == 0).mean()),
                                 "register_shift": float((pb.mean(1) - pa.mean(1)).mean()),
                                 "short_answers": int(sum(len(r) < 16 for r in a))}
        judges[short] = lambda resps, m=model: listening(m, calls, resps, others)
        print(short, "tritone", res["tritone"][short], flush=True)
    played.update({"real pianist": real, "parrot": parrot, "markov chain": markov})
    for who, resps in played.items():
        flat = np.stack([tokens(r, 16) for r in resps]) if isinstance(resps, list) else resps
        res["players"][who] = {"copy_rate": float(np.mean([L.copy_rate(c, r) for c, r in zip(calls, flat)])), "judged_by": {}}
        for judge, fn in judges.items():
            res["players"][who]["judged_by"][judge] = ci(fn(resps), rng)
            print(f"{who} judged by {judge}: {res['players'][who]['judged_by'][judge][0]:.2f} bits per note", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
