import io
import json
import math
from pathlib import Path

import numpy as np

from .tokenizer import CharTokenizer


class Config:
    def __init__(self, vocab_size, d_model=64, n_layers=2, n_heads=2,
                 context=64, d_hidden=None, use_pos=False):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.context = context
        self.d_hidden = d_hidden if d_hidden is not None else 4 * d_model
        self.use_pos = use_pos

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def layernorm_forward(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    xhat = (x - mean) / std
    y = gamma * xhat + beta
    return y, (y, xhat, gamma, std)


def layernorm_backward(dy, cache):
    y, xhat, gamma, std = cache
    dxhat = dy * gamma
    dgamma = (dy * xhat).sum(axis=tuple(range(dxhat.ndim - 1)))
    dbeta = dy.sum(axis=tuple(range(dy.ndim - 1)))
    m1 = dxhat.mean(axis=-1, keepdims=True)
    m2 = (dxhat * xhat).mean(axis=-1, keepdims=True)
    dx = (dxhat - m1 - xhat * m2) / std
    return dx, dgamma, dbeta


def softmax(x, axis=-1):
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def gelu_backward(x):
    c = np.sqrt(2.0 / np.pi)
    inner = c * (x + 0.044715 * x ** 3)
    tanh = np.tanh(inner)
    sech2 = 1.0 - tanh ** 2
    return 0.5 * (1.0 + tanh) + 0.5 * x * sech2 * c * (1.0 + 3 * 0.044715 * x ** 2)


class Transformer:
    def __init__(self, config, rng=None):
        self.config = config
        rng = rng if rng is not None else np.random.default_rng(0)
        d, v = config.d_model, config.vocab_size
        h = config.d_hidden
        self.params = {}
        self.params["emb"] = rng.normal(0, 0.02, (v, d))
        if self.config.use_pos:
            self.params["pos"] = rng.normal(0, 0.02, (config.context, d))
        for i in range(config.n_layers):
            p = {}
            p["ln1_g"] = np.ones(d)
            p["ln1_b"] = np.zeros(d)
            p["wqkv"] = rng.normal(0, 0.02, (d, 3 * d))
            p["bqkv"] = np.zeros(3 * d)
            p["wo"] = rng.normal(0, 0.02 / np.sqrt(2 * config.n_layers), (d, d))
            p["bo"] = np.zeros(d)
            p["ln2_g"] = np.ones(d)
            p["ln2_b"] = np.zeros(d)
            p["w1"] = rng.normal(0, 0.02, (d, h))
            p["b1"] = np.zeros(h)
            p["w2"] = rng.normal(0, 0.02, (h, d))
            p["b2"] = np.zeros(d)
            for name, value in p.items():
                self.params[f"l{i}_{name}"] = value
        self.params["lnf_g"] = np.ones(d)
        self.params["lnf_b"] = np.zeros(d)
        self.params["wout"] = rng.normal(0, 0.02, (d, v))
        self.params["bout"] = np.zeros(v)

    def _mask(self, t, b):
        m = np.triu(np.ones((t, t), dtype=bool), k=1)
        return np.where(m, -1e9, 0.0)[None, None, :, :]

    def forward(self, ids, cache=None):
        cfg = self.config
        b, t = ids.shape
        d, h = cfg.d_model, cfg.n_heads
        dh = d // h
        params = self.params
        x = params["emb"][ids]
        if "pos" in params:
            x = x + params["pos"][None, :t, :]
        stores = [] if cache is None else cache
        stores.append({"ids": ids})
        mask = self._mask(t, b)
        for i in range(cfg.n_layers):
            p = {k.split(f"l{i}_")[1]: v for k, v in params.items()
                 if k.startswith(f"l{i}_")}
            ln1, ln1c = layernorm_forward(x, p["ln1_g"], p["ln1_b"])
            qkv = ln1 @ p["wqkv"] + p["bqkv"]
            q, k, v_ = np.split(qkv, 3, axis=-1)
            q = q.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
            k = k.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
            v_ = v_.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
            scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh) + mask
            attn_w = softmax(scores)
            heads = attn_w @ v_
            merged = heads.transpose(0, 2, 1, 3).reshape(b, t, d)
            proj = merged @ p["wo"] + p["bo"]
            x = x + proj
            ln2, ln2c = layernorm_forward(x, p["ln2_g"], p["ln2_b"])
            h1 = ln2 @ p["w1"] + p["b1"]
            a1 = gelu(h1)
            h2 = a1 @ p["w2"] + p["b2"]
            x = x + h2
            stores.append({
                "ln1c": ln1c, "ln2c": ln2c, "q": q, "k": k, "v": v_,
                "attn_w": attn_w, "merged": merged, "h1": h1, "a1": a1,
                "x_in": None,
            })
            stores[-1]["x_in"] = x - proj - h2
        lnf, lnfc = layernorm_forward(x, params["lnf_g"], params["lnf_b"])
        logits = lnf @ params["wout"] + params["bout"]
        stores.append({"lnfc": lnfc})
        return logits

    def loss_and_grads(self, ids, targets):
        b, t = ids.shape
        cfg = self.config
        d, h = cfg.d_model, cfg.n_heads
        dh = d // h
        params = self.params
        stores = []
        logits = self.forward(ids, cache=stores)
        probs = softmax(logits.reshape(-1, cfg.vocab_size))
        flat = targets.reshape(-1)
        n = flat.size
        picked = probs[np.arange(n), flat]
        loss = -np.log(picked + 1e-12).mean()

        grads = {k: np.zeros_like(v) for k, v in params.items()}
        dlogits = probs.copy()
        dlogits[np.arange(n), flat] -= 1.0
        dlogits /= n
        dlogits = dlogits.reshape(b, t, cfg.vocab_size)

        lnfc = stores[-1]["lnfc"]
        grads["wout"] += (lnfc[0].reshape(-1, d).T
                          @ dlogits.reshape(-1, cfg.vocab_size))
        grads["bout"] += dlogits.sum(axis=(0, 1))
        dlnf, dg, db = layernorm_backward(dlogits @ params["wout"].T, lnfc)
        grads["lnf_g"] += dg
        grads["lnf_b"] += db
        dx = dlnf

        for i in reversed(range(cfg.n_layers)):
            p = {k.split(f"l{i}_")[1]: v for k, v in params.items()
                 if k.startswith(f"l{i}_")}
            g = grads
            st = stores[1 + i]
            x_in = st["x_in"]
            dh2 = dx
            g[f"l{i}_b2"] += dh2.sum(axis=(0, 1))
            g[f"l{i}_w2"] += (st["a1"].reshape(-1, cfg.d_hidden).T
                              @ dh2.reshape(-1, d))
            da1 = dh2 @ p["w2"].T
            dh1 = da1 * gelu_backward(st["h1"])
            g[f"l{i}_b1"] += dh1.sum(axis=(0, 1))
            g[f"l{i}_w1"] += (st["ln2c"][0].reshape(-1, d).T
                              @ dh1.reshape(-1, cfg.d_hidden))
            dln2, dg2, db2 = layernorm_backward(dh1 @ p["w1"].T, st["ln2c"])
            g[f"l{i}_ln2_g"] += dg2
            g[f"l{i}_ln2_b"] += db2
            dx = dx + dln2

            dproj = dx
            g[f"l{i}_bo"] += dproj.sum(axis=(0, 1))
            g[f"l{i}_wo"] += (st["merged"].reshape(-1, d).T
                              @ dproj.reshape(-1, d))
            dmerged = dproj @ p["wo"].T
            dheads = dmerged.reshape(b, t, h, dh).transpose(0, 2, 1, 3)
            dattn_w = dheads @ st["v"].transpose(0, 1, 3, 2)
            dv = st["attn_w"].transpose(0, 1, 3, 2) @ dheads
            dscores = st["attn_w"] * (
                dattn_w - (dattn_w * st["attn_w"]).sum(axis=-1, keepdims=True))
            dscores /= np.sqrt(dh)
            dq = dscores @ st["k"]
            dk = dscores.transpose(0, 1, 3, 2) @ st["q"]
            dqkv = np.concatenate([
                dq.transpose(0, 2, 1, 3).reshape(b, t, d),
                dk.transpose(0, 2, 1, 3).reshape(b, t, d),
                dv.transpose(0, 2, 1, 3).reshape(b, t, d),
            ], axis=-1)
            g[f"l{i}_bqkv"] += dqkv.sum(axis=(0, 1))
            g[f"l{i}_wqkv"] += (st["ln1c"][0].reshape(-1, d).T
                                @ dqkv.reshape(-1, 3 * d))
            dln1, dg1, db1 = layernorm_backward(dqkv @ p["wqkv"].T, st["ln1c"])
            g[f"l{i}_ln1_g"] += dg1
            g[f"l{i}_ln1_b"] += db1
            dx = dx + dln1

        ids_flat = stores[0]["ids"]
        demb = np.zeros_like(params["emb"])
        np.add.at(demb, ids_flat.reshape(-1), dx.reshape(-1, d))
        grads["emb"] += demb
        if "pos" in params:
            dpos = np.zeros_like(params["pos"])
            dpos[:ids_flat.shape[1]] = dx.sum(axis=0)
            grads["pos"] += dpos
        return loss, grads

    def load_params(self, path):
        payload = self._read_parts(path)
        data = np.load(io.BytesIO(payload), allow_pickle=False)
        for key in self.params:
            self.params[key] = data[key]

    def save(self, path, tokenizer, max_part_bytes=90 * 1024 * 1024):
        path = Path(path)
        buffer = io.BytesIO()
        meta = {"config": self.config.to_dict(),
                "tokenizer": tokenizer.chars()}
        arrays = {k: v.astype(np.float32) for k, v in self.params.items()}
        np.savez(buffer, **arrays,
                 meta_json=np.array(json.dumps(meta)))
        payload = buffer.getvalue()
        n_parts = max(1, math.ceil(len(payload) / max_part_bytes))
        part_size = math.ceil(len(payload) / n_parts)
        for i in range(n_parts):
            with open(f"{path}.part{i:03d}", "wb") as f:
                f.write(payload[i * part_size:(i + 1) * part_size])
        with open(f"{path}.json", "w", encoding="utf-8") as f:
            json.dump({"parts": n_parts, "bytes": len(payload)}, f)

    @staticmethod
    def _read_parts(path):
        path = Path(path)
        with open(f"{path}.json", "r", encoding="utf-8") as f:
            info = json.load(f)
        return b"".join(
            open(f"{path}.part{i:03d}", "rb").read()
            for i in range(info["parts"]))

    @classmethod
    def load(cls, path, context=None):
        payload = cls._read_parts(path)
        data = np.load(io.BytesIO(payload), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        config = Config.from_dict(meta["config"])
        if context:
            config.context = context
        model = cls(config)
        for key in model.params:
            model.params[key] = data[key]
        tokenizer = CharTokenizer(meta["tokenizer"])
        return model, tokenizer
