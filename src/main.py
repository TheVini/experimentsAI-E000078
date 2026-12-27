"""E000078 training entry point: ensembles of ternary CNNs against one dense and one wide ternary CNN at equal total bits, CIFAR-10.

python -m src.main --stage smoke              # 2 epochs per arm (all members), one untuned configuration
python -m src.main --stage tune  [--arm A]    # random search per arm (member network), own draws, mean validation accuracy over the tuning seeds
python -m src.main --stage final [--arm A]    # 8 seeds per arm; an ensemble seed trains its members with seeds 100 * seed + j; ensemble = mean of the member softmax outputs
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, runlog
from .model import ARMS, Net, total_bits

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"


def sample_trials(arm):
    """INDEPENDENT draws: every arm has its own random stream."""
    rng = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(arm.encode())])
    keys = list(SPACE["space"])
    u = rng.uniform(size=(SPACE["n_trials"], len(keys)))
    out = []
    for i in range(SPACE["n_trials"]):
        cfg = {}
        for j, k in enumerate(keys):
            lo, hi = SPACE["space"][k]
            cfg[k] = float(math.exp(math.log(lo) + u[i, j] * (math.log(hi) - math.log(lo))))
        out.append(cfg)
    return out


@torch.no_grad()
def logits_of(model, x):
    model.eval()
    outs = []
    for k in range(0, len(x), 1000):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs.append(model(x[k:k + 1000]).float())
    return torch.cat(outs)


def acc_of(lg, y):
    return 100.0 * (lg.argmax(1) == y).float().mean().item()


def train_member(arm, cfg, seed, epochs, d, eval_on):
    """Train ONE member network. eval_on: 'val' (45k/5k split, accuracy on the 5k) or 'test' (50k train; returns the test logits)."""
    wm, tern, _ = ARMS[arm]
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    xtr, ytr = d["train"]
    if eval_on == "val":
        perm = torch.randperm(50000, generator=torch.Generator().manual_seed(12345)).to(DEV)
        xev, yev = xtr[perm[45000:]], ytr[perm[45000:]]
        xtr, ytr = xtr[perm[:45000]], ytr[perm[:45000]]
    else:
        xev, yev = d["test"]
    model = Net(wm, tern, cfg["head_init_mult"]).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs = SPACE["batch_size"]
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    t0 = time.monotonic()
    diverged = False
    for ep in range(epochs):
        model.train()
        perm_e = torch.randperm(len(xtr), device=DEV, generator=gen)
        for k in range(len(xtr) // bs):
            idx = perm_e[k * bs:(k + 1) * bs]
            xb = data.augment(xtr[idx], gen, "std").contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
        if not math.isfinite(loss.item()):
            diverged = True
            break
    torch.cuda.synchronize()
    train_s = time.monotonic() - t0
    if diverged:
        return {"acc": 10.0, "logits": torch.zeros(len(yev), 10, device=DEV), "train_seconds": train_s, "diverged": True}, yev
    lg = logits_of(model, xev)
    return {"acc": acc_of(lg, yev), "logits": lg, "train_seconds": train_s, "diverged": False}, yev


def tune_trial(arm, cfg, d):
    rs = [train_member(arm, cfg, sd, SPACE["epochs_tune"], d, "val")[0] for sd in SPACE["tune_seeds"]]
    return {"acc": float(np.mean([r["acc"] for r in rs])), "acc_by_seed": [r["acc"] for r in rs], "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "diverged": any(r["diverged"] for r in rs)}


def final_run(arm, cfg, seed, epochs, d):
    k = ARMS[arm][2]
    ms, y = [], None
    for j in range(k):
        r, y = train_member(arm, cfg, 100 * seed + j, epochs, d, "test")
        ms.append(r)
    probs = torch.stack([r["logits"].softmax(1) for r in ms]).mean(0)       # a diverged member contributes a uniform distribution (log-loss is read from the ensemble)
    cb, ob = total_bits(arm)
    return {"acc": acc_of(probs, y), "nll": float(-probs.gather(1, y[:, None]).clamp_min(1e-12).log().mean().item()),
            "member_acc_mean": float(np.mean([r["acc"] for r in ms])), "member_accs": [r["acc"] for r in ms],
            "train_seconds": float(sum(r["train_seconds"] for r in ms)), "diverged": any(r["diverged"] for r in ms), "n_diverged": sum(r["diverged"] for r in ms),
            "members": k, "counted_bits": cb, "other_bits": ob}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("acc", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--arm", choices=SPACE["arms"])
    a = ap.parse_args()
    arms = [a.arm] if a.arm else SPACE["arms"]
    (RES / "tune").mkdir(parents=True, exist_ok=True); (RES / "final").mkdir(parents=True, exist_ok=True)
    d = data.load(DEV)
    for arm in arms:
        if a.stage == "smoke":
            cfg = {"lr": 3e-3, "weight_decay": 1e-3, "head_init_mult": 1.0}
            r = run_logged(f"smoke-{arm}", lambda: final_run(arm, cfg, 0, 2, d))
            print(arm, {k: v for k, v in r.items()}, flush=True)
        elif a.stage == "tune":
            for i, cfg in enumerate(sample_trials(arm)):
                out = RES / "tune" / f"{arm}_trial{i:02d}.json"
                if out.exists():
                    continue
                r = run_logged(f"tune-{arm}-t{i}", lambda: tune_trial(arm, cfg, d))
                out.write_text(json.dumps({"arm": arm, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
            print("tuned", arm, flush=True)
        else:
            ts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{arm}_trial*.json"))]
            best = max(ts, key=lambda t: t["acc"])
            cfg = best["cfg"]
            (ROOT / "configs" / f"best_{arm}.yaml").write_text(yaml.safe_dump({"arm": arm, "val_acc": best["acc"],
                "median_val_acc": float(np.median([t["acc"] for t in ts])), **cfg}), encoding="utf-8")
            for seed in SPACE["final_seeds"]:
                out = RES / "final" / f"{arm}_seed{seed}.json"
                if out.exists():
                    continue
                r = run_logged(f"final-{arm}-s{seed}", lambda: final_run(arm, cfg, seed, SPACE["epochs_final"], d))
                out.write_text(json.dumps({"arm": arm, "seed": seed, "cfg": cfg, **r}, indent=1), encoding="utf-8")
            print("final", arm, flush=True)


if __name__ == "__main__":
    main()
