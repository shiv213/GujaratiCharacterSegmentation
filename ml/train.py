"""Train the Gujarati handwritten character recognizer.

Examples:
    python ml/train.py --tier 2 --steps 40000 --name t2_heldout          # held-out fonts for eval
    python ml/train.py --tier 2 --steps 40000 --holdout none --name t2_all  # all fonts (final)

Batches mix on-the-fly synthetic samples (fonts -> strokes -> augmentation ->
contract rasterizer) with real offline samples (data/raw/*, writer-disjoint val
where possible) augmented on the GPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gujhw.datasets import list_datasets, real_arrays  # noqa: E402
from gujhw.model import build_model, count_params  # noqa: E402
from gujhw.synth import (HELDOUT_FAMILIES, ArrayDataset, SynthDataset, SynthIndex,  # noqa: E402
                         build_fixed_set, load_cache, load_charset)

HERE = os.path.dirname(os.path.abspath(__file__))
DIGIT_SETS = {"gujarat_hwd", "jaymistry_digits"}


def gpu_affine(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Random affine (rotation, shear, anisotropic scale, shift) on a batch [B,1,64,64]."""
    B = x.shape[0]
    dev = x.device
    th = torch.randn(B, device=dev) * math.radians(7) * strength
    sh = torch.randn(B, device=dev) * 0.15 * strength
    sx = torch.exp(torch.randn(B, device=dev) * 0.08 * strength)
    sy = torch.exp(torch.randn(B, device=dev) * 0.08 * strength)
    tx = torch.randn(B, device=dev) * 0.04 * strength
    ty = torch.randn(B, device=dev) * 0.04 * strength
    c, s = torch.cos(th), torch.sin(th)
    A = torch.zeros(B, 2, 3, device=dev)
    A[:, 0, 0] = c * sx
    A[:, 0, 1] = (-s + sh) * sy
    A[:, 1, 0] = s * sx
    A[:, 1, 1] = c * sy
    A[:, 0, 2] = tx
    A[:, 1, 2] = ty
    grid = F.affine_grid(A, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def evaluate(model, X: np.ndarray, y: np.ndarray, device, bs: int = 1024, return_preds=False):
    model.eval()
    top1 = top5 = 0
    preds = []
    for i in range(0, len(y), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device).float().div_(255).unsqueeze(1)
        yb = torch.from_numpy(y[i:i + bs]).to(device)
        lo = model(xb)
        t5 = lo.topk(5, 1).indices
        top1 += (t5[:, 0] == yb).sum().item()
        top5 += (t5 == yb[:, None]).any(1).sum().item()
        if return_preds:
            preds.append(t5[:, 0].cpu().numpy())
    n = max(len(y), 1)
    res = {"n": int(len(y)), "top1": top1 / n, "top5": top5 / n}
    if return_preds:
        return res, (np.concatenate(preds) if preds else np.zeros(0, int))
    return res


def confusion_report(y, pred, labels, k=20):
    pairs = {}
    for a, b in zip(y, pred):
        if a != b:
            key = (labels[a], labels[b])
            pairs[key] = pairs.get(key, 0) + 1
    counts = np.bincount(y, minlength=len(labels))
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:k]
    out = [{"true": t, "pred": p, "count": c, "rate": c / max(counts[labels.index(t)], 1)} for (t, p), c in top]
    watch = [("ર", "૨"), ("૨", "ર"), ("પ", "૫"), ("૫", "પ"), ("કિ", "કી"), ("કી", "કિ")]
    w = []
    for t, p in watch:
        if t in labels and p in labels:
            ti = labels.index(t)
            w.append({"true": t, "pred": p, "count": pairs.get((t, p), 0), "n_true": int(counts[ti])})
    # per-group matra confusions: same base, different sign
    return {"top_pairs": out, "watchlist": w}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, default=2)
    ap.add_argument("--arch", default="base")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--holdout", default=",".join(HELDOUT_FAMILIES),
                    help="comma list of font families held out of training ('none' = train on all)")
    ap.add_argument("--real", default="auto", help="comma list of data/raw datasets, 'auto' = all, 'none'")
    ap.add_argument("--real-frac", type=float, default=0.2, help="fraction of each batch from real data")
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    labels = load_charset(args.tier)
    N = len(labels)
    name = args.name or f"tier{args.tier}_{time.strftime('%m%d_%H%M')}"
    out = os.path.join(HERE, "runs", name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    P("args", vars(args))
    cache = load_cache()
    holdout = [] if args.holdout in ("", "none") else args.holdout.split(",")
    eval_fams = holdout or HELDOUT_FAMILIES
    train_idx = SynthIndex(cache, labels, families_exclude=set(holdout))
    val_idx = SynthIndex(cache, labels, families_include=set(eval_fams))
    P(f"classes={N} train fonts={len(train_idx.fonts)} ({len(train_idx.families)} families) "
      f"val fonts={len(val_idx.fonts)} {val_idx.families} (contaminated={not holdout})")
    missing = [labels[i] for i, l in enumerate(train_idx.per_class) if not l]
    if missing:
        P("WARNING classes without synthetic training data:", missing)

    # fixed synthetic eval sets (held-out fonts)
    vpath = os.path.join(HERE, "runs", f"synthval_t{args.tier}_{'-'.join(sorted(eval_fams))}.npz")
    if os.path.exists(vpath):
        z = np.load(vpath)
        Xv_aug, yv_aug, Xv_clean, yv_clean = z["Xa"], z["ya"], z["Xc"], z["yc"]
    else:
        Xv_aug, yv_aug = build_fixed_set(val_idx, reps=2, strength=1.0, seed=123)
        Xv_clean, yv_clean = build_fixed_set(val_idx, reps=1, strength=0.0, seed=7)
        np.savez_compressed(vpath, Xa=Xv_aug, ya=yv_aug, Xc=Xv_clean, yc=yv_clean)
    P(f"synth val: aug={len(yv_aug)} clean={len(yv_clean)}")

    # real data
    real_names = [] if args.real == "none" else (list_datasets() if args.real == "auto" else args.real.split(","))
    real_names = [r for r in real_names if r in list_datasets()]
    real_train = {}
    real_val = {}
    for r in real_names:
        Xt, yt = real_arrays([r], labels, "train")
        Xv, yv = real_arrays([r], labels, "val")
        if len(yt):
            real_train[r] = (torch.from_numpy(Xt).to(device), torch.from_numpy(yt).to(device))
        if len(yv):
            real_val[r] = (Xv, yv)
        P(f"real {r}: train={len(yt)} val={len(yv)}")
    # sampling weights between real datasets: char datasets dominate, digit sets share 30%
    rw = {}
    char_sets = [r for r in real_train if r not in DIGIT_SETS]
    dig_sets = [r for r in real_train if r in DIGIT_SETS]
    for r in char_sets:
        rw[r] = (0.7 if dig_sets else 1.0) / len(char_sets)
    for r in dig_sets:
        rw[r] = (0.3 if char_sets else 1.0) / len(dig_sets)
    n_real = int(round(args.batch * args.real_frac)) if real_train else 0
    n_syn = args.batch - n_real

    ds = SynthDataset(train_idx, epoch_size=n_syn * args.steps + n_syn * 10, strength=1.0, seed=args.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=n_syn, num_workers=args.workers, persistent_workers=True,
                                     prefetch_factor=6, drop_last=True)

    model = build_model(N, args.arch).to(device)
    P(f"model {args.arch}: {count_params(model)} params")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.06,
                                                div_factor=20, final_div_factor=200)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def eval_all(m, final=False):
        res = {"synth_heldout_aug": evaluate(m, Xv_aug, yv_aug, device),
               "synth_heldout_clean": evaluate(m, Xv_clean, yv_clean, device)}
        for r, (Xv, yv) in real_val.items():
            res[f"real_{r}"] = evaluate(m, Xv, yv, device)
        return res

    step = 0
    t0 = time.time()
    hist = []
    it = iter(dl)
    model.train()
    run_loss = 0.0
    t_last = time.time()
    t_wait = 0.0
    while step < args.steps:
        tw = time.time()
        xs, ys = next(it)
        t_wait += time.time() - tw
        xs = xs.to(device, non_blocking=True)
        ys = ys.to(device, non_blocking=True)
        if n_real:
            names = list(rw)
            cnt = np.random.multinomial(n_real, [rw[r] for r in names])
            xr, yr = [], []
            for r, c in zip(names, cnt):
                if c == 0:
                    continue
                Xt, yt = real_train[r]
                idx = torch.randint(0, len(yt), (int(c),), generator=gen).to(device)
                xr.append(Xt[idx].float().div_(255).unsqueeze(1))
                yr.append(yt[idx])
            xr = gpu_affine(torch.cat(xr), 1.0)
            xs = torch.cat([xs, xr])
            ys = torch.cat([ys, torch.cat(yr)])
        model.train()
        logits = model(xs)
        loss = crit(logits, ys)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        step += 1
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        run_loss += loss.item() if step % 50 == 0 else 0.0
        if step % 500 == 0:
            el = time.time() - t0
            P(f"step {step}/{args.steps} loss~{run_loss / 10:.3f} lr {sched.get_last_lr()[0]:.2e} "
              f"{500 * args.batch / (time.time() - t_last):.0f} samp/s data-wait {t_wait / (time.time() - t_last):.0%} "
              f"elapsed {el / 60:.1f}m")
            run_loss = 0.0
            t_wait = 0.0
            t_last = time.time()
        if step % args.eval_every == 0 or step == args.steps:
            res = eval_all(ema)
            hist.append({"step": step, **res})
            P(f"EVAL step {step} " + " ".join(f"{k}: top1={v['top1']:.4f} top5={v['top5']:.4f}" for k, v in res.items()))
            torch.save({"model": ema.state_dict(), "labels": labels, "arch": args.arch, "args": vars(args),
                        "step": step, "metrics": res}, os.path.join(out, "last.pt"))

    # final report
    final = {"step": step, "minutes": (time.time() - t0) / 60, "params": count_params(model),
             "contaminated_synth_val": not holdout, "heldout_families": eval_fams,
             "train_families": train_idx.families, "real_datasets": real_names}
    res = eval_all(ema)
    final["metrics"] = res
    conf = {}
    sets = {"synth_heldout_aug": (Xv_aug, yv_aug), **{f"real_{r}": v for r, v in real_val.items()}}
    for k, (Xv, yv) in sets.items():
        _, pred = evaluate(ema, Xv, yv, device, return_preds=True)
        conf[k] = confusion_report(yv, pred, labels)
    json.dump(conf, open(os.path.join(out, "confusions.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(out, "confusions.md"), "w") as fh:
        for k, c in conf.items():
            fh.write(f"## {k}: top-20 confused pairs (true -> pred)\n\n| true | pred | count | rate |\n|---|---|---|---|\n")
            for r in c["top_pairs"]:
                fh.write(f"| {r['true']} | {r['pred']} | {r['count']} | {r['rate']:.3f} |\n")
            fh.write("\nWatchlist: " + ", ".join(f"{w['true']}→{w['pred']}: {w['count']}/{w['n_true']}" for w in c["watchlist"]) + "\n\n")
    json.dump({"final": final, "history": hist}, open(os.path.join(out, "metrics.json"), "w"), ensure_ascii=False, indent=1)
    torch.save({"model": ema.state_dict(), "labels": labels, "arch": args.arch, "args": vars(args),
                "step": step, "metrics": res, "final": final}, os.path.join(out, "last.pt"))
    P("FINAL", json.dumps(final, ensure_ascii=False))


if __name__ == "__main__":
    main()
