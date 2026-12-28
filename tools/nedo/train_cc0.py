#!/usr/bin/env python3
"""100% CC0-1.0 multi-family NeDO (Neural Deformation Operator) cloth & soft-body trainer.

Trains the NeDO residual MLP aligned to `src/nedo.rt`:
    16D [rel(3), vn(3), sdf/diag, nc(3), v*0.5(3), lyr, g_norm, stiff] -> 16-H SiLU + L res(H-H) + H-3
Default architecture: H=188, L=3 (110,359 params, 220,750 B as f16 with 32B header + CRC32).
Auto backend priority: torch(MPS/CPU) -> mlx(Apple Silicon GPU) -> numpy(Adam) -> python(stdlib).
Zero SMPL / SMPL-X / non-commercial / copyleft assets.
"""
import argparse
import json
import math
import operator
import random
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_cc0 import IN_DIM, OUT_DIM, evaluate_predictions, generate_dataset

MAGIC = b"NEDO"
VERSION = 1
MAX_H = 256
MAX_L = 6
MAX_BYTES = 2 * 1024 * 1024
FAMILY_FLAGS = {"unified": 0, "cloth": 1, "softbody": 2}


def param_count(h: int, layers: int) -> int:
    return (IN_DIM + 1) * h + layers * h * (h + 1) + OUT_DIM * h + OUT_DIM


def detect_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    for name, mod in (("torch", "torch"), ("mlx", "mlx.core"), ("numpy", "numpy")):
        try:
            __import__(mod)
            return name
        except ImportError:
            pass
    return "python"


def _silu(x: float) -> float:
    c = -40.0 if x < -40.0 else (40.0 if x > 40.0 else x)
    return x / (1.0 + math.exp(-c))


def _silu_grad(x: float) -> float:
    c = -40.0 if x < -40.0 else (40.0 if x > 40.0 else x)
    s = 1.0 / (1.0 + math.exp(-c))
    return s * (1.0 + x * (1.0 - s))


def _init_weights_list(h: int, layers: int, seed: int):
    rng = random.Random(seed + 1337)
    mat = lambda r, c, s: [[rng.gauss(0.0, s) for _ in range(c)] for _ in range(r)]
    w_in = mat(h, IN_DIM, 1.0 / math.sqrt(IN_DIM))
    b_in = [0.0] * h
    w_res = [mat(h, h, 0.08 / math.sqrt(h)) for _ in range(layers)]
    b_res = [[0.0] * h for _ in range(layers)]
    w_out = mat(OUT_DIM, h, 0.05 / math.sqrt(h))
    b_out = [0.0] * OUT_DIM
    return w_in, b_in, w_res, b_res, w_out, b_out


def train_python(ds, h: int, layers: int, epochs: int, lr: float, seed: int, _bs: int):
    mul = operator.mul
    w_in, b_in, w_res, b_res, w_out, b_out = _init_weights_list(h, layers, seed)
    x_tr, y_tr, x_va, y_va = ds["x_train"], ds["y_train"], ds["x_val"], ds["y_val"]

    def fwd_one(x):
        z_in = [b_in[o] + sum(map(mul, w_in[o], x)) for o in range(h)]
        cur = [_silu(v) for v in z_in]
        zs, hs = [], [cur]
        for l in range(layers):
            wl, bl = w_res[l], b_res[l]
            zl = [bl[r] + sum(map(mul, wl[r], cur)) for r in range(h)]
            nxt = [cur[r] + _silu(zl[r]) for r in range(h)]
            zs.append(zl)
            hs.append(nxt)
            cur = nxt
        out = [b_out[c] + sum(map(mul, w_out[c], cur)) for c in range(OUT_DIM)]
        return out, z_in, zs, hs

    def mse_of(xs, ys):
        tot = 0.0
        for x, y in zip(xs, ys):
            o = fwd_one(x)[0]
            for c in range(OUT_DIM):
                d = o[c] - y[c]
                tot += d * d
        return tot / (len(xs) * OUT_DIM)

    tr_init, va_init = mse_of(x_tr, y_tr), mse_of(x_va, y_va)
    inv_n = 2.0 / OUT_DIM
    for ep in range(epochs):
        step_lr = lr * (0.85 ** ep)
        for x, y in zip(x_tr, y_tr):
            out, z_in, zs, hs = fwd_one(x)
            dout = [(out[c] - y[c]) * inv_n for c in range(OUT_DIM)]
            h_last = hs[-1]
            dh = [0.0] * h
            for c in range(OUT_DIM):
                gc = dout[c]
                b_out[c] -= step_lr * gc
                row = w_out[c]
                for j in range(h):
                    dh[j] += row[j] * gc
                    row[j] -= step_lr * gc * h_last[j]
            for l in range(layers - 1, -1, -1):
                zl, hp, wl, bl = zs[l], hs[l], w_res[l], b_res[l]
                dz = [dh[r] * _silu_grad(zl[r]) for r in range(h)]
                dh_prev = dh[:]
                for r in range(h):
                    gr = dz[r]
                    if abs(gr) < 1e-12:
                        continue
                    bl[r] -= step_lr * gr
                    row, sg = wl[r], step_lr * gr
                    for j in range(h):
                        dh_prev[j] += row[j] * gr
                        row[j] -= sg * hp[j]
                dh = dh_prev
            for o in range(h):
                go = dh[o] * _silu_grad(z_in[o])
                b_in[o] -= step_lr * go
                row, sg = w_in[o], step_lr * go
                for j in range(IN_DIM):
                    row[j] -= sg * x[j]

    preds_tr = [fwd_one(x)[0] for x in x_tr]
    preds_va = [fwd_one(x)[0] for x in x_va]
    flat = [v for row in w_in for v in row] + b_in
    for l in range(layers):
        flat += [v for row in w_res[l] for v in row] + b_res[l]
    flat += [v for row in w_out for v in row] + b_out
    return flat, tr_init, va_init, preds_tr, preds_va, "cpu-stdlib"


def train_numpy(ds, h: int, layers: int, epochs: int, lr: float, seed: int, batch_size: int):
    import numpy as np

    rng = np.random.default_rng(seed + 1337)
    X_tr = np.asarray(ds["x_train"], dtype=np.float32)
    Y_tr = np.asarray(ds["y_train"], dtype=np.float32)
    X_va = np.asarray(ds["x_val"], dtype=np.float32)
    Y_va = np.asarray(ds["y_val"], dtype=np.float32)

    params = [
        rng.normal(0.0, 1.0 / math.sqrt(IN_DIM), (h, IN_DIM)).astype(np.float32),
        np.zeros(h, dtype=np.float32),
    ]
    for _ in range(layers):
        params.append(rng.normal(0.0, 0.08 / math.sqrt(h), (h, h)).astype(np.float32))
        params.append(np.zeros(h, dtype=np.float32))
    params.append(rng.normal(0.0, 0.05 / math.sqrt(h), (OUT_DIM, h)).astype(np.float32))
    params.append(np.zeros(OUT_DIM, dtype=np.float32))

    m_acc = [np.zeros_like(p) for p in params]
    v_acc = [np.zeros_like(p) for p in params]

    def silu_np(z):
        c = np.clip(z, -40.0, 40.0)
        s = 1.0 / (1.0 + np.exp(-c))
        return z * s, s * (1.0 + z * (1.0 - s))

    def fwd(X_):
        z_in = X_ @ params[0].T + params[1]
        a_in, g_in = silu_np(z_in)
        hs, gs, cur = [a_in], [], a_in
        for l in range(layers):
            zl = cur @ params[2 + 2 * l].T + params[3 + 2 * l]
            al, gl = silu_np(zl)
            cur = cur + al
            hs.append(cur)
            gs.append(gl)
        out = cur @ params[-2].T + params[-1]
        return out, g_in, hs, gs

    tr_init = float(np.mean((fwd(X_tr)[0] - Y_tr) ** 2))
    va_init = float(np.mean((fwd(X_va)[0] - Y_va) ** 2))
    n_tr, step_t = len(X_tr), 0
    bs = max(1, min(batch_size, n_tr))
    for ep in range(epochs):
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        perm = rng.permutation(n_tr)
        for s0 in range(0, n_tr, bs):
            idx = perm[s0 : s0 + bs]
            xb, yb = X_tr[idx], Y_tr[idx]
            out, g_in, hs, gs = fwd(xb)
            dout = (out - yb) * (2.0 / (len(xb) * OUT_DIM))
            grads = [None] * len(params)
            grads[-2] = dout.T @ hs[-1]
            grads[-1] = np.sum(dout, axis=0)
            dh = dout @ params[-2]
            for l in range(layers - 1, -1, -1):
                dz = dh * gs[l]
                grads[2 + 2 * l] = dz.T @ hs[l]
                grads[3 + 2 * l] = np.sum(dz, axis=0)
                dh = dh + dz @ params[2 + 2 * l]
            dz_in = dh * g_in
            grads[0] = dz_in.T @ xb
            grads[1] = np.sum(dz_in, axis=0)
            step_t += 1
            b1c, b2c = 1.0 - 0.9 ** step_t, 1.0 - 0.999 ** step_t
            for i in range(len(params)):
                m_acc[i] = 0.9 * m_acc[i] + 0.1 * grads[i]
                v_acc[i] = 0.999 * v_acc[i] + 0.001 * (grads[i] * grads[i])
                params[i] -= cur_lr * (m_acc[i] / b1c) / (np.sqrt(v_acc[i] / b2c) + 1e-8)

    preds_tr, preds_va = fwd(X_tr)[0], fwd(X_va)[0]
    flat = np.concatenate([p.ravel() for p in params]).astype(np.float32).tolist()
    return flat, tr_init, va_init, preds_tr.tolist(), preds_va.tolist(), "cpu-numpy"


def train_mlx(ds, h: int, layers: int, epochs: int, lr: float, seed: int, batch_size: int):
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    rng = np.random.default_rng(seed + 1337)
    X_tr_np = np.asarray(ds["x_train"], dtype=np.float32)
    X_tr = mx.array(X_tr_np)
    Y_tr = mx.array(np.asarray(ds["y_train"], dtype=np.float32))
    X_va = mx.array(np.asarray(ds["x_val"], dtype=np.float32))
    Y_va = mx.array(np.asarray(ds["y_val"], dtype=np.float32))

    params = [
        mx.array(rng.normal(0.0, 1.0 / math.sqrt(IN_DIM), (h, IN_DIM)).astype(np.float32)),
        mx.zeros((h,), dtype=mx.float32),
    ]
    for _ in range(layers):
        params.append(mx.array(rng.normal(0.0, 0.08 / math.sqrt(h), (h, h)).astype(np.float32)))
        params.append(mx.zeros((h,), dtype=mx.float32))
    params.append(mx.array(rng.normal(0.0, 0.05 / math.sqrt(h), (OUT_DIM, h)).astype(np.float32)))
    params.append(mx.zeros((OUT_DIM,), dtype=mx.float32))

    def forward(p, x):
        z = nn.silu(x @ p[0].T + p[1])
        for l in range(layers):
            z = z + nn.silu(z @ p[2 + 2 * l].T + p[3 + 2 * l])
        return z @ p[-2].T + p[-1]

    def loss_fn(p, x, y):
        d = forward(p, x) - y
        return mx.mean(d * d)

    tr_init = float(loss_fn(params, X_tr, Y_tr).item())
    va_init = float(loss_fn(params, X_va, Y_va).item())
    val_and_grad = mx.value_and_grad(loss_fn)

    @mx.compile
    def adam_step(p, m, v, xb, yb, lr_t, b1c, b2c):
        _, g = val_and_grad(p, xb, yb)
        nm = [0.9 * mi + 0.1 * gi for mi, gi in zip(m, g)]
        nv = [0.999 * vi + 0.001 * (gi * gi) for vi, gi in zip(v, g)]
        np_ = [pi - lr_t * (mi / b1c) / (mx.sqrt(vi / b2c) + 1e-8) for pi, mi, vi in zip(p, nm, nv)]
        return np_, nm, nv

    m_acc = [mx.zeros_like(p) for p in params]
    v_acc = [mx.zeros_like(p) for p in params]
    n_tr, step_t = len(X_tr_np), 0
    bs = max(1, min(batch_size, n_tr))
    for ep in range(epochs):
        cur_lr = mx.array(lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))), dtype=mx.float32)
        perm = rng.permutation(n_tr)
        for s0 in range(0, n_tr, bs):
            step_t += 1
            idx = mx.array(perm[s0 : s0 + bs])
            b1c = mx.array(1.0 - 0.9 ** step_t, dtype=mx.float32)
            b2c = mx.array(1.0 - 0.999 ** step_t, dtype=mx.float32)
            params, m_acc, v_acc = adam_step(params, m_acc, v_acc, X_tr[idx], Y_tr[idx], cur_lr, b1c, b2c)
        mx.eval(params, m_acc, v_acc)

    preds_tr, preds_va = forward(params, X_tr), forward(params, X_va)
    mx.eval(preds_tr, preds_va)
    flat = np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in params]).tolist()
    return flat, tr_init, va_init, preds_tr.tolist(), preds_va.tolist(), str(mx.default_device())


def train_torch(ds, h: int, layers: int, epochs: int, lr: float, seed: int, batch_size: int):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed + 1337)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X_tr = torch.tensor(ds["x_train"], dtype=torch.float32, device=dev)
    Y_tr = torch.tensor(ds["y_train"], dtype=torch.float32, device=dev)
    X_va = torch.tensor(ds["x_val"], dtype=torch.float32, device=dev)
    Y_va = torch.tensor(ds["y_val"], dtype=torch.float32, device=dev)

    class NeDO(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(IN_DIM, h)
            self.blocks = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])
            self.out = nn.Linear(h, OUT_DIM)
            nn.init.normal_(self.inp.weight, 0.0, 1.0 / math.sqrt(IN_DIM))
            nn.init.zeros_(self.inp.bias)
            for b in self.blocks:
                nn.init.normal_(b.weight, 0.0, 0.08 / math.sqrt(h))
                nn.init.zeros_(b.bias)
            nn.init.normal_(self.out.weight, 0.0, 0.05 / math.sqrt(h))
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            z = torch.nn.functional.silu(self.inp(x))
            for b in self.blocks:
                z = z + torch.nn.functional.silu(b(z))
            return self.out(z)

    net = NeDO().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.03)
    with torch.no_grad():
        tr_init = float(torch.mean((net(X_tr) - Y_tr) ** 2).item())
        va_init = float(torch.mean((net(X_va) - Y_va) ** 2).item())
    n_tr = X_tr.shape[0]
    bs = max(1, min(batch_size, n_tr))
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=dev)
        for s0 in range(0, n_tr, bs):
            idx = perm[s0 : s0 + bs]
            opt.zero_grad()
            loss = torch.mean((net(X_tr[idx]) - Y_tr[idx]) ** 2)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        preds_tr = net(X_tr).cpu().tolist()
        preds_va = net(X_va).cpu().tolist()
    flat = []
    for p in net.parameters():
        flat.extend(p.detach().cpu().contiguous().view(-1).tolist())
    return flat, tr_init, va_init, preds_tr, preds_va, str(dev)


def export_nedo(path: Path, flat: list, h: int, layers: int, dtype: str, flags: int = 0) -> dict:
    expected = param_count(h, layers)
    assert len(flat) == expected, f"param mismatch {len(flat)} != {expected}"
    assert 1 <= h <= MAX_H and 0 <= layers <= MAX_L
    if dtype == "f32":
        dtype_id = 0
        payload = struct.pack(f"<{expected}f", *(max(-1e30, min(1e30, float(v))) for v in flat))
    elif dtype == "f16":
        dtype_id = 1
        payload = struct.pack(f"<{expected}e", *(max(-65504.0, min(65504.0, float(v))) for v in flat))
    else:
        raise ValueError(f"unsupported dtype: {dtype}")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack("<4sHHHHHHIIII", MAGIC, VERSION, dtype_id, IN_DIM, h, layers, OUT_DIM, expected, flags, crc, 0)
    assert len(header) == 32
    blob = header + payload
    assert len(blob) <= MAX_BYTES, f"exceeds 2 MB: {len(blob)}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return {"bytes": len(blob), "crc32": crc, "params": expected, "dtype": dtype}


def resolve_hparams(args, backend: str):
    if args.fast:
        samples = args.samples if args.samples is not None else (16 if backend == "python" else 120)
        epochs = args.epochs if args.epochs is not None else (3 if backend == "python" else 16)
    else:
        defaults = {"mlx": (6000, 160), "torch": (6000, 160), "numpy": (2000, 48), "python": (48, 8)}
        d_s, d_e = defaults[backend]
        samples = args.samples if args.samples is not None else d_s
        epochs = args.epochs if args.epochs is not None else d_e
    lr = args.lr if args.lr is not None else (0.05 if backend == "python" else 0.002)
    bs = args.batch_size if args.batch_size is not None else (128 if backend in ("mlx", "torch") else 64)
    return samples, epochs, lr, bs


def train_one(family: str, out_path: Path, report_path, args, backend: str) -> dict:
    samples, epochs, lr, bs = resolve_hparams(args, backend)
    t0 = time.perf_counter()
    ds = generate_dataset(family, samples, args.seed)
    trainer = {"torch": train_torch, "mlx": train_mlx, "numpy": train_numpy, "python": train_python}[backend]
    flat, tr_init, va_init, preds_tr, preds_va, device = trainer(ds, args.hidden, args.layers, epochs, lr, args.seed, bs)
    info = export_nedo(out_path, flat, args.hidden, args.layers, args.dtype, flags=FAMILY_FLAGS[family])
    tr_eval = evaluate_predictions(preds_tr, ds["y_train"], ds["meta_train"])
    va_eval = evaluate_predictions(preds_va, ds["y_val"], ds["meta_val"])
    report = {
        "license": "CC0-1.0", "family": family, "backend": backend, "device": device, "out": str(out_path),
        "hidden": args.hidden, "layers": args.layers, "params": info["params"], "dtype": info["dtype"],
        "bytes": info["bytes"], "crc32": f"0x{info['crc32']:08x}",
        "samples": samples, "train_samples": len(ds["x_train"]), "val_samples": len(ds["x_val"]), "epochs": epochs,
        "loss_init": round(tr_init, 8), "loss_final": round(tr_eval["mse"], 8),
        "train_mse_init": round(tr_init, 8), "train_mse_final": round(tr_eval["mse"], 8),
        "val_mse_init": round(va_init, 8), "val_mse_final": round(va_eval["mse"], 8),
        "raw_penetration_rate": va_eval["raw_penetration_rate"], "penetration_rate": va_eval["penetration_rate"],
        "raw_min_signed_dist": va_eval["raw_min_signed_dist"], "min_signed_dist": va_eval["min_signed_dist"],
        "zero_clipping_rate": va_eval["zero_clipping_rate"], "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None, help="Output .nedo file path (single-family mode)")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    ap.add_argument("--all-dir", type=Path, default=None, help="Train cloth, softbody, and unified into directory")
    ap.add_argument("--family", choices=("cloth", "softbody", "unified"), default="unified")
    ap.add_argument("--hidden", type=int, default=188, help="Hidden width H (default 188)")
    ap.add_argument("--layers", type=int, default=3, help="Residual blocks L (default 3)")
    ap.add_argument("--dtype", choices=("f16", "f32"), default="f16", help="Weight dtype")
    ap.add_argument("--epochs", type=int, default=None, help="Training epochs")
    ap.add_argument("--samples", type=int, default=None, help="Synthetic CC0 sample count")
    ap.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    ap.add_argument("--lr", type=float, default=None, help="Learning rate")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    ap.add_argument("--backend", choices=("auto", "torch", "mlx", "numpy", "python"), default="auto")
    ap.add_argument("--fast", action="store_true", help="Fast CI mode (quick convergence, full H=188 L=3)")
    args = ap.parse_args()
    if args.out is None and args.all_dir is None:
        ap.error("either --out or --all-dir is required")

    backend = detect_backend(args.backend)
    if args.all_dir is not None:
        out_dir = args.all_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        reports = {}
        t_all = time.perf_counter()
        for fam in ("cloth", "softbody", "unified"):
            stem = f"nedo_{fam}_cc0"
            reports[fam] = train_one(fam, out_dir / f"{stem}.nedo", out_dir / f"{stem}.json", args, backend)
        summary = {"license": "CC0-1.0", "backend": backend, "total_elapsed_s": round(time.perf_counter() - t_all, 3), "models": reports}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary))
        return

    rep = train_one(args.family, args.out, args.report, args, backend)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
