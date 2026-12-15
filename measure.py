import argparse
import json
import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data as D
import listen as L
from model import GPT


def pairs(split, n, call, resp, rng):
    tok, off = split["tokens"], split["offsets"]
    room = (off[1:] - off[:-1]) // 4 - call - resp
    ok = np.flatnonzero(room > 0)
    perf = rng.choice(ok, n, p=room[ok] / room[ok].sum())
    start = off[perf] + 4 * rng.integers(0, room[perf])
    x = tok[start[:, None] + np.arange(4 * (call + resp))]
    calls = np.stack([L.canonical(c) for c in x[:, :4 * call]])
    return calls, x[:, 4 * call:], split["piece"][perf]


def strangers(piece, k, rng):
    return np.stack([rng.choice(np.flatnonzero(piece != p), k) for p in piece])


def kin(split, n, call, resp, k, rng):
    tok, off = split["tokens"], split["offsets"]
    notes = (off[1:] - off[:-1]) // 4
    perf = rng.choice(np.flatnonzero(notes > 4 * (call + resp)), n)
    at = rng.integers(0, notes[perf] - call - resp)
    x = tok[(off[perf] + 4 * at)[:, None] + np.arange(4 * (call + resp))]
    far = [[L.canonical(tok[off[p] + 4 * s + np.arange(4 * call)])
            for s in rng.choice(np.setdiff1d(np.arange(notes[p] - call), np.arange(a - call, a + call + resp)), k)]
           for p, a in zip(perf, at)]
    return np.stack([L.canonical(c) for c in x[:, :4 * call]]), x[:, 4 * call:], np.array(far), split["piece"][perf]


def ci(x, rng, n=1000):
    m = rng.choice(x, (n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/model.pt")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT(D.VOCAB)
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(dev).eval()
    test = dict(np.load("data/test.npz"))
    rng = np.random.default_rng(0)
    gen = torch.Generator().manual_seed(0)

    def T(a):
        return torch.from_numpy(np.ascontiguousarray(a)).long().to(dev)

    def score(c, r, o, step=20):
        return torch.cat([L.listening(model, c[i:i + step], r[i:i + step], o[i:i + step])
                          for i in range(0, len(c), step)]).cpu().numpy()

    calls, real, piece = pairs(test, args.n, 16, 16, rng)
    c, others = T(calls), T(calls[strangers(piece, 16, rng)])
    parrot = calls.copy()
    parrot[:, 0] = real[:, 0]
    systems = {"real pianist": real}
    for temp in (0.7, 1.0, 1.3):
        systems[f"model t={temp}"] = L.sample(model, c, 16, temp, gen).cpu().numpy()
        print("sampled at temperature", temp, flush=True)
    systems["deaf model"] = L.sample(model, c[:, :0], 16, 1.0, gen).cpu().numpy()
    systems["parrot"] = parrot
    systems["continuator"] = np.stack([L.continuator(x, 16, rng) for x in calls])

    res = {"n": args.n, "call_notes": 16, "response_notes": 16, "other_phrases": 16, "systems": {}}
    gains = {}
    for name, r in systems.items():
        gains[name] = score(c, T(r), others)
        res["systems"][name] = {
            "bits_per_note": ci(gains[name].mean(1), rng),
            "copy_rate": float(np.mean([L.copy_rate(a, b) for a, b in zip(calls, r)])),
        }
        print(f"{name}: {res['systems'][name]['bits_per_note'][0]:.2f} bits per note, "
              f"copy rate {res['systems'][name]['copy_rate']:.2f}", flush=True)
    res["by_response_note"] = {k: gains[k].mean(0).tolist() for k in ("real pianist", "model t=1.0")}

    m = min(150, args.n)
    long_calls, long_real, long_piece = pairs(test, m, 64, 16, rng)
    idx = strangers(long_piece, 16, rng)
    res["by_call_length"] = {}
    for k in (1, 2, 4, 8, 16, 32, 64):
        ck = np.stack([L.canonical(x[-4 * k:]) for x in long_calls])
        res["by_call_length"][k] = ci(score(T(ck), T(long_real), T(ck[idx]), 10).mean(1), rng)
        print(f"last {k} notes of the call: {res['by_call_length'][k][0]:.2f} bits per note", flush=True)

    res["attribution"] = {}
    for name in ("real pianist", "model t=1.0"):
        a = torch.stack([L.attribution(model, c[i], T(systems[name][i]), others[i, :8])
                         for i in range(min(100, args.n))]).cpu().numpy()
        res["attribution"][name] = a.mean(0).tolist()
        print(f"{name}: last 4 call notes carry {a.mean(0)[-4:].sum() / a.mean(0).sum():.0%} of the attribution",
              flush=True)

    gen.manual_seed(1)
    a = L.sample(model, c, 16, 1.0, gen).cpu().numpy().reshape(args.n, -1, 4)[:, :, 1].astype(int) - D.PITCH0
    gen.manual_seed(1)
    up = T(np.stack([L.transpose(x, 6) for x in calls]))
    b = L.sample(model, up, 16, 1.0, gen).cpu().numpy().reshape(args.n, -1, 4)[:, :, 1].astype(int) - D.PITCH0
    shift = []
    for pa, pb in zip(a, b):
        ha, hb = np.bincount((pa + 21) % 12, minlength=12), np.bincount((pb + 21) % 12, minlength=12)
        shift.append(int(np.argmax([(np.roll(ha, k) * hb).sum() for k in range(12)])))
    shift = np.array(shift)
    res["tritone"] = {"followed": float((shift == 6).mean()), "unchanged": float((shift == 0).mean()),
                      "register_shift": float((b.mean(1) - a.mean(1)).mean())}
    print(f"tritone test: followed {res['tritone']['followed']:.0%}, unchanged {res['tritone']['unchanged']:.0%}, "
          f"register moved {res['tritone']['register_shift']:.1f} semitones")

    calls2, real2, near, piece2 = kin(test, args.n, 16, 16, 16, rng)
    c2, far = T(calls2), T(calls2[strangers(piece2, 16, rng)])
    gen.manual_seed(2)
    res["same_piece"] = {}
    for name, r in (("real pianist", T(real2)), ("model t=1.0", L.sample(model, c2, 16, 1.0, gen))):
        res["same_piece"][name] = {"other_pieces": ci(score(c2, r, far).mean(1), rng),
                                   "same_performance": ci(score(c2, r, T(near)).mean(1), rng)}
        print(f"{name}: {res['same_piece'][name]['other_pieces'][0]:.2f} bits per note against other pieces, "
              f"{res['same_piece'][name]['same_performance'][0]:.2f} against other passages of the same performance", flush=True)

    json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)

    plt.figure(figsize=(6.5, 4.5))
    for name, s in res["systems"].items():
        v, lo, hi = s["bits_per_note"]
        plt.errorbar(v, s["copy_rate"], xerr=[[v - lo], [hi - v]], fmt="o", capsize=3, label=name)
    plt.axvline(0, color="0.7", lw=1)
    plt.xlabel("listening (bits per response note)")
    plt.ylabel("copy rate (response pitch trigrams found in the call)")
    plt.legend(loc="center left")
    plt.savefig(os.path.join(args.out, "map.png"), dpi=130, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ks = list(res["by_call_length"])
    mid = np.array([res["by_call_length"][k] for k in ks])
    ax[0].errorbar(ks, mid[:, 0], yerr=[mid[:, 0] - mid[:, 1], mid[:, 2] - mid[:, 0]], fmt="o-", capsize=3)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("call notes the model is allowed to hear")
    ax[0].set_ylabel("listening (bits per response note)")
    for name, v in res["attribution"].items():
        ax[1].plot(range(-len(v), 0), v, "o-", label=name)
    ax[1].set_xticks(range(-16, 0, 3))
    ax[1].set_xlabel("call note (-1 is the last one played)")
    ax[1].set_ylabel("bits of the response explained by this note")
    ax[1].legend()
    fig.savefig(os.path.join(args.out, "context.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    phrases, _, where = pairs(test, 12, 20, 0, np.random.default_rng(7))
    pool, _, _ = pairs(test, 16, 48, 0, np.random.default_rng(8))
    out = {"pool": pool.tolist(), "phrases": []}
    for tok, p in zip(phrases, where):
        s, pitch, dur, vel = D.decode(tok)
        out["phrases"].append({"piece": str(p), "notes": [[round(float(a), 3), int(b), round(float(d), 3), int(v)]
                                                           for a, b, d, v in zip(s, pitch, dur, vel)]})
    json.dump(out, open("static/samples.json", "w"))
    print("wrote", os.path.join(args.out, "results.json"), "and static/samples.json")


if __name__ == "__main__":
    main()
