import numpy as np
import torch
import torch.nn.functional as F

import data as D

LO = [D.SHIFT0, D.PITCH0, D.DUR0, D.VEL0]
HI = [D.PITCH0, D.DUR0, D.VEL0, D.VOCAB]


def resp_logp(model, call, resp):
    sow = torch.full((resp.shape[0], 1), D.SOW, dtype=torch.long, device=resp.device)
    x = torch.cat([sow, call, resp], 1)
    with torch.no_grad():
        lp = F.log_softmax(model(x[:, :-1]), -1)[:, call.shape[1]:]
    lp = lp.gather(2, resp[:, :, None])[:, :, 0] / np.log(2)
    return lp.view(resp.shape[0], -1, 4).sum(2)


def listening(model, call, resp, others):
    b, k = others.shape[:2]
    own = resp_logp(model, call, resp)
    alt = resp_logp(model, others.reshape(b * k, -1), resp.repeat_interleave(k, 0))
    return own - alt.view(b, k, -1).mean(1)


def threads(model, call, resp, others):
    n, k = call.shape[0] // 4, others.shape[0]
    v = call.repeat(n, k, 1)
    for i in range(n):
        v[i, :, 4 * i:4 * i + 4] = others[:, 4 * i:4 * i + 4]
    own = resp_logp(model, call[None], resp[None])[0]
    alt = resp_logp(model, v.view(n * k, -1), resp.repeat(n * k, 1))
    return own - alt.view(n, k, -1).mean(1)


def attribution(model, call, resp, others):
    return threads(model, call, resp, others).sum(1)


def sample(model, call, notes, temperature=1.0, gen=None):
    x = torch.cat([torch.full((call.shape[0], 1), D.SOW, dtype=torch.long, device=call.device), call], 1)
    for j in range(4 * notes):
        with torch.no_grad():
            logits = model(x)[:, -1] / temperature
        logits[:, :LO[j % 4]] = -float("inf")
        logits[:, HI[j % 4]:] = -float("inf")
        u = torch.rand(logits.shape, generator=gen).clamp_min(1e-12).to(logits.device)
        x = torch.cat([x, (logits - torch.log(-torch.log(u))).argmax(-1, keepdim=True)], 1)
    return x[:, 1 + call.shape[1]:]


def canonical(tokens):
    return D.encode(*D.decode(tokens))


def transpose(call, semitones):
    c = np.array(call).reshape(-1, 4)
    c[:, 1] = D.PITCH0 + np.clip(c[:, 1].astype(np.int64) - D.PITCH0 + semitones, 0, D.N_PITCH - 1)
    return c.reshape(-1)


def continuator(call, notes, rng, order=4):
    c = np.asarray(call).reshape(-1, 4)
    pitch = c[:, 1].tolist()
    hist = list(range(len(c)))
    out = []
    for _ in range(notes):
        nxt = int(rng.integers(len(c)))
        for k in range(min(order, len(c) - 1), 0, -1):
            suffix = [pitch[i] for i in hist[-k:]]
            cands = [j + k for j in range(len(c) - k) if pitch[j:j + k] == suffix]
            if cands:
                nxt = cands[rng.integers(len(cands))]
                break
        hist.append(nxt)
        out.append(c[nxt])
    return np.concatenate(out)


def copy_rate(call, resp, n=3):
    cp, rp = np.asarray(call).reshape(-1, 4)[:, 1], np.asarray(resp).reshape(-1, 4)[:, 1]
    seen = {tuple(cp[i:i + n]) for i in range(len(cp) - n + 1)}
    return float(np.mean([tuple(rp[i:i + n]) in seen for i in range(len(rp) - n + 1)]))
