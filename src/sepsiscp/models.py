"""Base risk models: LightGBM on engineered features; GRU and TCN on hourly sequences (GPU when present)."""
from __future__ import annotations

import os
import time

import numpy as np

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                  n_estimators=2000, verbose=-1)


def fit_lgbm(Xtr, ytr, Xva, yva, seed, n_jobs=-1, params=None):
    import lightgbm as lgb
    prm = dict(LGB_PARAMS, **(params or {}))
    m = lgb.LGBMClassifier(random_state=seed, n_jobs=n_jobs, **prm)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def fit_domain_classifier(Xs, Xt, seed, n_jobs=-1, max_rows=300_000):
    """LightGBM classifier of target (1) versus source (0) hours, for density-ratio weights (Eq. 4)."""
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    if len(Xs) > max_rows:
        Xs = Xs[rng.choice(len(Xs), max_rows, replace=False)]
    if len(Xt) > max_rows:
        Xt = Xt[rng.choice(len(Xt), max_rows, replace=False)]
    X = np.concatenate([Xs, Xt]); d = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.05, num_leaves=31, n_estimators=300,
                           min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                           random_state=seed, n_jobs=n_jobs, verbose=-1)
    m.fit(X, d)
    return m, len(Xs) / len(Xt)


# ---------------------------------------------------------------- sequence models (PyTorch)
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_seq_model(kind: str, d_in: int, hidden: int = 64):
    torch, nn = _torch()

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(d_in, hidden)
            self.rnn = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.2)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):
            h, _ = self.rnn(torch.relu(self.inp(x)))
            return self.out(h).squeeze(-1)

    class CausalConv(nn.Module):
        def __init__(self, c, dil):
            super().__init__()
            self.pad = 2 * dil
            self.conv = nn.Conv1d(c, c, 3, dilation=dil)
            self.norm = nn.LayerNorm(c)  # per time step over channels: no statistics across time (causal)
            self.drop = nn.Dropout(0.2)

        def forward(self, x):
            y = self.conv(nn.functional.pad(x, (self.pad, 0)))
            y = self.norm(y.transpose(1, 2)).transpose(1, 2)
            return x + self.drop(torch.relu(y))

    class TCN(nn.Module):  # receptive field 1 + 2*(1+2+4+8+16) = 63 h
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(d_in, hidden, 1)
            self.blocks = nn.Sequential(*[CausalConv(hidden, d) for d in (1, 2, 4, 8, 16)])
            self.out = nn.Conv1d(hidden, 1, 1)

        def forward(self, x):
            h = self.blocks(self.inp(x.transpose(1, 2)))
            return self.out(h).squeeze(1)

    return {"gru": GRUNet, "tcn": TCN}[kind]()


def _batches(starts, ends, bs, rng=None, max_len=336):
    order = np.argsort(ends - starts)
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    if rng is not None:
        rng.shuffle(chunks)
    for ch in chunks:
        yield ch


def _pad(X, y, starts, ends, idx, max_len, device):
    torch, _ = _torch()
    L = int(min(max((ends[idx] - starts[idx]).max(), 1), max_len))
    xb = np.zeros((len(idx), L, X.shape[1]), np.float32)
    yb = np.zeros((len(idx), L), np.float32); mb = np.zeros((len(idx), L), np.float32)
    for j, i in enumerate(idx):
        s, e = starts[i], min(ends[i], starts[i] + max_len)
        xb[j, :e - s] = X[s:e]; yb[j, :e - s] = y[s:e]; mb[j, :e - s] = 1
    t = lambda a: torch.from_numpy(a).to(device)
    return t(xb), t(yb), t(mb)


def fit_seq(kind, X, y, st_tr, en_tr, st_va, en_va, seed, epochs=int(os.environ.get("SEQ_EPOCHS", 30)), patience=5, bs=64, lr=1e-3,
            max_len=336, log=print):
    torch, nn = _torch()
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_seq_model(kind, X.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_w = torch.tensor(5.0, device=dev)
    rng = np.random.default_rng(seed)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for idx in _batches(st_tr, en_tr, bs, rng, max_len):
            xb, yb, mb = _pad(X, y, st_tr, en_tr, idx, max_len, dev)
            logit = model(xb)
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, yb, pos_weight=pos_w,
                                                                    reduction="none") * mb).sum() / mb.sum()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss) * len(idx)
        vl = _eval_loss(model, X, y, st_va, en_va, max_len, dev)
        log(f"[{kind}] seed {seed} epoch {ep} train {tot / len(st_tr):.4f} val {vl:.4f} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def _eval_loss(model, X, y, st, en, max_len, dev):
    torch, nn = _torch()
    model.eval(); tot = n = 0.0
    with torch.no_grad():
        for idx in _batches(st, en, 256, None, max_len):
            xb, yb, mb = _pad(X, y, st, en, idx, max_len, dev)
            l = nn.functional.binary_cross_entropy_with_logits(model(xb), yb, reduction="none") * mb
            tot += float(l.sum()); n += float(mb.sum())
    return tot / n


def predict_seq(model, X, starts, ends, max_len=336):
    """Hourly risk for every stay; stays longer than max_len are scored with a sliding causal window."""
    torch, _ = _torch()
    dev = next(model.parameters()).device
    out = np.zeros(len(X), np.float32)
    model.eval()
    long = [i for i in range(len(starts)) if ends[i] - starts[i] > max_len]
    short = np.array([i for i in range(len(starts)) if ends[i] - starts[i] <= max_len], dtype=int)
    with torch.no_grad():
        for idx in _batches(starts[short], ends[short], 256, None, max_len):
            gi = short[idx]
            xb, _, _ = _pad(X, np.zeros(len(X), np.float32), starts, ends, gi, max_len, dev)
            pr = torch.sigmoid(model(xb)).cpu().numpy()
            for j, i in enumerate(gi):
                out[starts[i]:ends[i]] = pr[j, :ends[i] - starts[i]]
        for i in long:
            s, e = starts[i], ends[i]
            for t in range(s, e):
                w0 = max(s, t - max_len + 1)
                xb = torch.from_numpy(X[w0:t + 1][None]).to(dev)
                out[t] = float(torch.sigmoid(model(xb))[0, -1])
    return out
