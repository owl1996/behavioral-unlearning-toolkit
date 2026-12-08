"""
Per-example unlearning inference on the forget set: U-LiRA / RULI audit.
────────────────────────────────────────────────────────────────────────────
The privacy question, asked of every method M: after unlearning, can an
attacker tell, for ONE forget sample x, whether x was trained on and then
erased, or never seen at all?

    IN  world for x:  M( f_init trained on D,      request D_f     )
    OUT world for x:  M( f_init trained on D - x,  request D_f - x )

Exact retraining has the same law in both worlds (it only ever sees D_r): its
row is the null (AUC 1/2) and the yardstick for every other row.

Shadow models (LiRA with membership drawn per shadow):
  * K targets T are drawn once from D_f; D_f \\ T is always trained on and
    always in the request;
  * shadow s draws member_s in {0,1}^K ~ Bernoulli(1/2), trains f_init on
    D_r + (D_f \\ T) + T[member_s], then every method erases
    (D_f \\ T) + T[member_s]. Target x is IN for s iff member_s[x] = 1; its
    OUT observations come from models that RAN the unlearning without x, so
    the attacker knows the algorithm (U-aware, not a plain MIA);
  * each released model is read on T and on a held-out test sample, as logits.

Attack (`attack`, numpy only, seconds):
  score   phi(x) = logit-scaled confidence on x's label
  model   per target, Gaussian IN / OUT means fitted on 1/3 of the shadows,
          variance pooled over targets (fixed-variance LiRA, the variant for
          few shadows); likelihood ratio read on the other 2/3
  report  AUC, TPR at FPR 1 % and 0.1 % over (target, scored shadow), with the
          lowest FPR the empirical ROC resolves (1/n_OUT);
          per-target AUC, and the number of targets above the P95 of the
          Retrain row's per-target AUCs (Retrain itself lands ~5 % above by
          construction: that is the false-positive level of the test);
          signed gap: > 0 erased targets still score above never-seen ones
          (under-unlearning), < 0 pushed below (over-unlearning) — the ratio
          is two-sided, so the AUC alone cannot tell the two apart;
          TPR@1 % on the 10 % most vulnerable targets (largest Base IN/OUT
          separation, selected on the fit shadows);
          utility: accuracy on the held-out set and on erased targets, KL to
          the same shadow's retrain (Retrain reads its neighbour's: the floor).

Rows: "Base" (f_init, no unlearning), "Retrain" (D_r only, the null), any
method of `unlearning.methods.REGISTRY` (released at its last epoch), and
"target:<proxy>" — the proxy's black-box target log f_init + eta* . Delta
before any distillation (not for the Dirac proxies, whose Delta does not exist
off the training rows, nor FT-2C, whose released model already is its target).

    python -m unlearning.mia shadows --cell cifar10_linear_CLASS_0 --n-shadows 64
    python -m unlearning.mia attack  --cell cifar10_linear_CLASS_0

One unit = one (shadow, method) file, skipped when present: adding a method or
more shadows computes only that; `--shard i/n` splits the shadows across jobs.

Reading the result: an attack gives an EMPIRICAL LOWER BOUND on leakage. A low
AUC means "this attack found no evidence of leakage", never a guarantee.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from unlearning import config as CFG
from unlearning import data as D
from unlearning import metrics as M
from unlearning.methods import REGISTRY, unlearn_lr
from unlearning.models import default_train_epochs, fresh, make_model, train_reference

N_SHADOWS = 64
MIN_SHADOWS = 16        # the fit third must hold >= 2 IN and >= 2 OUT per target
K_TARGETS = 500
HOLDOUT_N = 2000
FIT_FRAC = 1.0 / 3.0
VULN_FRAC = 0.10
TARGET_SEED, MEMBER_SEED, TRAIN_SEED, HOLDOUT_SEED, FIT_SPLIT_SEED = 0, 1, 2, 3, 11
TARGET = "target:"
DEFAULT_METHODS = (["Base", "Retrain"]
                   + [TARGET + m for m in ("LDA-2C-Grad", "LDA-Mixture-Grad",
                                           "QDA-Mixture-Grad")]
                   + ["LDA-2C-Grad"] + CFG.BASELINES)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Layout ───────────────────────────────────────────────────────────────────

def out_dir(cell):
    return os.path.join(CFG.RESULTS_DIR, "mia", cell)


def weights_dir(cell):
    return os.path.join(CFG.MODELS_DIR, "mia", cell)


def unit_path(cell, shadow, method):
    safe = CFG.safe_method(method).replace(":", "_")
    return os.path.join(out_dir(cell), f"s{shadow:03d}", f"{safe}.npz")


def member_of(shadow, k):
    rng = np.random.default_rng(np.random.SeedSequence([MEMBER_SEED, shadow]))
    return (rng.random(k) < 0.5).astype(np.int8)


def seed_of(shadow):
    return int(np.random.SeedSequence([TRAIN_SEED, shadow]).generate_state(1)[0])


def check_method(name):
    base = name[len(TARGET):] if name.startswith(TARGET) else name
    if name in ("Base", "Retrain"):
        return
    if base not in REGISTRY:
        raise SystemExit(f"unknown method {name!r} (see python -m unlearning.run --list)")
    if name.startswith(TARGET) and base in CFG.NO_TARGET:
        raise SystemExit(f"{name}: {base} has no black-box target "
                         f"(Dirac: pointwise Delta; FT-2C: audit 'FT-2C' itself)")


# ── Shadow worlds ────────────────────────────────────────────────────────────

class Shadows:
    """The cell's data, the K targets, the held-out sample, and the world of
    each shadow (its training rows and its forget request)."""

    def __init__(self, cell_name, k=K_TARGETS):
        self.name = cell_name
        self.cell = c = D.build_cell(cell_name)
        fm = c.forget_mask.numpy()
        idx_f = np.flatnonzero(fm)
        self.idx_r = np.flatnonzero(~fm)
        rng = np.random.default_rng(TARGET_SEED)
        self.idx_t = np.sort(rng.choice(idx_f, min(int(k), len(idx_f)), replace=False))
        self.idx_frest = np.setdiff1d(idx_f, self.idx_t)
        n_te = len(c.y_test)
        self.idx_h = np.sort(np.random.default_rng(HOLDOUT_SEED).choice(
            n_te, min(HOLDOUT_N, n_te), replace=False))
        self.X_t, self.y_t = c.X_train[self.idx_t], c.y_train[self.idx_t]
        self.X_h, self.y_h = c.X_test[self.idx_h], c.y_test[self.idx_h]
        self.X_r, self.y_r = c.X_train[self.idx_r], c.y_train[self.idx_r]

    def world(self, member):
        """(training rows, forget rows) of a shadow, as index arrays."""
        f = np.sort(np.concatenate([self.idx_frest, self.idx_t[member.astype(bool)]]))
        return np.sort(np.concatenate([self.idx_r, f])), f


def _train(path, sh, X, y, seed, train_epochs, device):
    """Train (or load) one reference of a shadow: the run.py recipe."""
    c = sh.cell
    model = make_model(c.arch, c.num_classes, in_dim=c.in_dim).to(device)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % 2 ** 32)
    model, _ = train_reference(c.arch, model, X, y, train_epochs, device, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path + ".tmp")
    os.replace(path + ".tmp", path)
    return model


def _logits(model, X, device):
    return M.model_logits(model, X, device).astype(np.float64)


def release(sh, name, bw, X_f, y_f, seed, device, epochs, retrain):
    """Logits of method `name` on (targets, holdout), and its eta*."""
    c = sh.cell
    nan = float("nan")
    if name == "Retrain":
        m = retrain()
        return _logits(m, sh.X_t, device), _logits(m, sh.X_h, device), nan
    if name == "Base" or len(y_f) == 0:        # empty request: U is the identity
        m = fresh(bw, device, c.arch, c.num_classes)
        return _logits(m, sh.X_t, device), _logits(m, sh.X_h, device), nan
    is_target = name.startswith(TARGET)
    method = name[len(TARGET):] if is_target else name
    forget_ldr = DataLoader(TensorDataset(X_f, y_f), batch_size=CFG.BATCH_SIZE, shuffle=True)
    retain_ldr = DataLoader(TensorDataset(sh.X_r, sh.y_r), batch_size=CFG.BATCH_SIZE,
                            shuffle=True)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % 2 ** 32)
    init_fn, step_fn = REGISTRY[method]
    state = init_fn(bw, forget_ldr, retain_ldr, X_f, y_f, device, c.arch,
                    c.num_classes, unlearn_lr(c.arch, method))
    eta = state.get("eta_star")
    eta = nan if eta is None else float(eta)
    if is_target:
        # log f_init + eta* . Delta, in float64, before any distillation.
        init = fresh(bw, device, c.arch, c.num_classes)
        out = []
        for X in (sh.X_t, sh.X_h):
            z = _logits(init, X, device)
            if eta != 0.0:
                z = z + eta * np.asarray(state["delta_fn"](X), np.float64)
            out.append(z)
        return out[0], out[1], eta
    for _ in range(epochs):
        step_fn(state)
    m = state["m"]
    return _logits(m, sh.X_t, device), _logits(m, sh.X_h, device), eta


def run_shadow(sh, shadow, methods, device, train_epochs, epochs):
    todo = [m for m in methods if not os.path.exists(unit_path(sh.name, shadow, m))]
    if not todo:
        return 0
    c = sh.cell
    member = member_of(shadow, len(sh.idx_t))
    tr, f = sh.world(member)
    seed = seed_of(shadow)
    t0 = time.time()
    init = _train(os.path.join(weights_dir(sh.name), f"init_s{shadow:03d}.pt"), sh,
                  c.X_train[tr], c.y_train[tr], seed, train_epochs, device)
    bw = {k: v.detach().clone() for k, v in init.state_dict().items()}

    def retrain():
        return _train(os.path.join(weights_dir(sh.name), f"retrain_s{shadow:03d}.pt"),
                      sh, sh.X_r, sh.y_r, seed, train_epochs, device)

    X_f, y_f = c.X_train[f], c.y_train[f]
    for m in todo:
        lt, lh, eta = release(sh, m, bw, X_f, y_f, seed, device, epochs, retrain)
        meta = {"cell": sh.name, "shadow": shadow, "method": m, "seed": seed,
                "epochs": epochs, "train_epochs": train_epochs, "k": len(sh.idx_t),
                "tau_max": CFG.TAU_MAX, "eta_gate": CFG.ETA_GATE,
                "_machine": M.machine()}
        M._savez(unit_path(sh.name, shadow, m),
                 {"member": member, "logit_target": lt.astype(np.float32),
                  "logit_holdout": lh.astype(np.float32), "eta_star": np.float64(eta),
                  "meta": np.array(json.dumps(meta))})
    _log(f"{sh.name} s{shadow:03d}  in {int(member.sum())}/{len(member)}  "
         f"{len(todo)} method(s)  ({time.time() - t0:.0f}s)")
    return len(todo)


# ── Attack ───────────────────────────────────────────────────────────────────

def phi(logits, y):
    """LiRA logit-scaled confidence z_y - logsumexp_{j != y} z_j (float64)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.broadcast_to(np.asarray(y, dtype=np.int64), z.shape[:-1])
    zy = np.take_along_axis(z, y[..., None], axis=-1)[..., 0]
    rest = z.copy()
    np.put_along_axis(rest, y[..., None], -np.inf, axis=-1)
    mx = rest.max(axis=-1)
    return zy - (mx + np.log(np.exp(rest - mx[..., None]).sum(axis=-1)))


def fit_score_split(n, frac=FIT_FRAC, seed=FIT_SPLIT_SEED):
    """Deterministic split of n shadows into (fit, score) index arrays."""
    k = int(np.clip(round(frac * n), 2, n - 2))
    p = np.random.default_rng([int(seed), int(n)]).permutation(n)
    return np.sort(p[:k]), np.sort(p[k:])


def roc(lam_in, lam_out):
    """Empirical ROC (fpr, tpr), thresholds from high to low."""
    s = np.concatenate([lam_in, lam_out])
    lab = np.concatenate([np.ones(len(lam_in)), np.zeros(len(lam_out))])
    order = np.argsort(-s, kind="mergesort")
    s, lab = s[order], lab[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(lab)[last]
    fps = (last + 1) - tps
    return (np.r_[0.0, fps / max(len(lam_out), 1)], np.r_[0.0, tps / max(len(lam_in), 1)])


def auc_of(fpr, tpr):
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def tpr_at_fpr(fpr, tpr, target):
    """Largest TPR whose FPR does not exceed `target` (conservative)."""
    ok = fpr <= target + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def audit(d, y_t, fit, score, vuln=None):
    """Fixed-variance LiRA: per-target means, variance pooled over targets."""
    s = phi(d["logit_target"], y_t[None, :])               # (S, K)
    mem = d["member"].astype(bool)
    K = s.shape[1]
    mu_in, mu_out = np.full(K, np.nan), np.full(K, np.nan)
    rin, rout = [], []
    for k in range(K):
        a, b = s[fit, k][mem[fit, k]], s[fit, k][~mem[fit, k]]
        if len(a) >= 2 and len(b) >= 2:
            mu_in[k], mu_out[k] = a.mean(), b.mean()
            rin.append(a - a.mean())
            rout.append(b - b.mean())
    if not rin:
        raise SystemExit("no target has 2 IN and 2 OUT fit shadows: add shadows")
    sd_in = max(float(np.sqrt(np.mean(np.concatenate(rin) ** 2))), 1e-6)
    sd_out = max(float(np.sqrt(np.mean(np.concatenate(rout) ** 2))), 1e-6)
    ok = np.isfinite(mu_in)
    sep = np.where(ok, np.abs(mu_in - mu_out) / np.sqrt(sd_in * sd_out), -1.0)

    def lam(x, k):
        return (-0.5 * ((x - mu_in[k]) / sd_in) ** 2 - np.log(sd_in)
                + 0.5 * ((x - mu_out[k]) / sd_out) ** 2 + np.log(sd_out))

    def pooled(keep):
        li, lo = [], []
        for k in np.flatnonzero(keep):
            x, m = s[score, k], mem[score, k]
            li.append(lam(x[m], k))
            lo.append(lam(x[~m], k))
        li, lo = np.concatenate(li), np.concatenate(lo)
        fpr, tpr = roc(li, lo)
        return {"auc": auc_of(fpr, tpr), "n_in": len(li), "n_out": len(lo),
                "tpr_1e-2": tpr_at_fpr(fpr, tpr, 1e-2),
                "tpr_1e-3": tpr_at_fpr(fpr, tpr, 1e-3)}

    res = pooled(ok)
    res["n_targets"] = int(ok.sum())
    res["sep"] = sep
    auc_k = np.full(K, np.nan)
    for k in np.flatnonzero(ok):
        x, m = s[score, k], mem[score, k]
        li, lo = lam(x[m], k), lam(x[~m], k)
        if len(li) and len(lo):
            diff = li[:, None] - lo[None, :]
            auc_k[k] = float(((diff > 0) + 0.5 * (diff == 0)).mean())
    res["auc_k"] = auc_k
    res["gap"] = float(np.nanmean(mu_in - mu_out) / np.sqrt(sd_in * sd_out))
    if vuln is not None and (ok & vuln).any():
        res["vuln_tpr_1e-2"] = pooled(ok & vuln)["tpr_1e-2"]
    return res


def _kl(ref, m):
    lr, lm = M.log_softmax(ref), M.log_softmax(m)
    return (np.exp(lr) * (lr - lm)).sum(-1)


def utility(d, ref, shift, y_t, y_h):
    """Acc on the held-out set and on the erased targets; KL to the retrain of
    the same shadow (`shift` = 1 for the Retrain row: its neighbour's)."""
    mem = d["member"].astype(bool)
    r_t = np.roll(ref["logit_target"], shift, 0)
    r_h = np.roll(ref["logit_holdout"], shift, 0)
    acc_f, kl_f = [], []
    for s in range(len(mem)):
        m = mem[s]
        if m.any():
            acc_f.append((d["logit_target"][s][m].argmax(-1) == y_t[m]).mean() * 100)
            kl_f.append(_kl(r_t[s][m], d["logit_target"][s][m]).mean())
    return {"acc_test": float((d["logit_holdout"].argmax(-1) == y_h[None]).mean() * 100),
            "acc_forget": float(np.mean(acc_f)), "KL_forget": float(np.mean(kl_f)),
            "KL_test": float(_kl(r_h, d["logit_holdout"]).mean())}


def load(cell, methods):
    """{method: stacked arrays} over the shadows complete for every method."""
    shadows = sorted(int(os.path.basename(p)[1:]) for p in
                     glob.glob(os.path.join(out_dir(cell), "s[0-9][0-9][0-9]")))
    have = [s for s in shadows
            if all(os.path.exists(unit_path(cell, s, m)) for m in methods)]
    if len(have) < MIN_SHADOWS:
        raise SystemExit(f"{cell}: {len(have)} shadow(s) complete for {methods}, "
                         f"{MIN_SHADOWS} needed (64 recommended); run "
                         f"`python -m unlearning.mia shadows` first")
    out = {}
    for m in methods:
        zs = [np.load(unit_path(cell, s, m)) for s in have]
        out[m] = {k: np.stack([z[k] for z in zs])
                  for k in ("member", "logit_target", "logit_holdout", "eta_star")}
    return out, have


def run_attack(cell, methods, k):
    if "Base" not in methods or "Retrain" not in methods:
        raise SystemExit("the attack needs the Base and Retrain rows")
    data, have = load(cell, methods)
    sh = Shadows(cell, k)
    y_t, y_h = sh.y_t.numpy(), sh.y_h.numpy()
    fit, score = fit_score_split(len(have))
    base = audit(data["Base"], y_t, fit, score)
    sep = base["sep"]
    vuln = sep >= np.quantile(sep[sep >= 0], 1 - VULN_FRAC)
    rows = {}
    for m in methods:
        r = audit(data[m], y_t, fit, score, vuln=vuln)
        r.update(utility(data[m], data["Retrain"], 1 if m == "Retrain" else 0, y_t, y_h))
        e = data[m]["eta_star"]
        r["eta_median"] = float(np.nanmedian(e)) if np.isfinite(e).any() else None
        rows[m] = r
    thr = float(np.nanpercentile(rows["Retrain"]["auc_k"], 95))
    for r in rows.values():
        r["n_leaky"] = int(np.nansum(r["auc_k"] > thr))
        r["auc_k_median"] = float(np.nanmedian(r["auc_k"]))
    return {"cell": cell, "n_shadows": len(have), "n_fit": len(fit),
            "n_score": len(score), "n_vulnerable": int(vuln.sum()),
            "leaky_threshold": thr, "rows": rows}


def _f(v, spec):
    width = int("".join(ch for ch in spec.split(".")[0] if ch.isdigit()) or 0)
    return ("--" if v is None or not np.isfinite(v) else format(v, spec)).rjust(width)


def print_report(res):
    rows = res["rows"]
    n_out = rows["Base"]["n_out"]
    print(f"\n{res['cell']}: {res['n_shadows']} shadows ({res['n_fit']} fit, "
          f"{res['n_score']} score), {rows['Base']['n_targets']} targets, "
          f"lowest resolvable FPR 1/{n_out} = {1 / n_out:.1e}; a target leaks if its "
          f"AUC > {res['leaky_threshold']:.3f} (P95 of Retrain's)")
    print(f"  {'method':26s} {'eta*':>7s} {'AUC':>6s} {'TPR@1%':>7s} {'@0.1%':>6s} "
          f"{'vuln@1%':>7s} {'gap':>7s} {'leaky':>9s} {'Acc_t':>6s} {'Acc_f':>6s} "
          f"{'KL_f':>8s} {'KL_t':>8s}")
    for m, r in rows.items():
        print(f"  {m:26s} {_f(r['eta_median'], '7.3g')} {r['auc']:6.3f} "
              f"{r['tpr_1e-2']:7.3f} {r['tpr_1e-3']:6.3f} "
              f"{_f(r.get('vuln_tpr_1e-2'), '7.3f')} {r['gap']:7.2f} "
              f"{r['n_leaky']:4d}/{r['n_targets']:<4d} {r['acc_test']:6.2f} "
              f"{r['acc_forget']:6.2f} {_f(r['KL_forget'], '8.4f')} "
              f"{_f(r['KL_test'], '8.4f')}")


def _jsonable(x):
    """Plain JSON: arrays to lists, non-finite floats to null."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if k != "sep"}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["shadows", "attack"])
    p.add_argument("--cell", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--n-shadows", type=int, default=N_SHADOWS)
    p.add_argument("--k", type=int, default=K_TARGETS, help="targets drawn from D_f")
    p.add_argument("--epochs", type=int, default=CFG.UNLEARN_EPOCHS)
    p.add_argument("--train-epochs", type=int, default=None)
    p.add_argument("--tau-max", type=float, default=CFG.TAU_MAX)
    p.add_argument("--eta-gate", choices=["forget", "all"], default=CFG.ETA_GATE)
    p.add_argument("--shard", default=None, help="'i/n': shadows i, i+n, i+2n, ...")
    p.add_argument("--device", default=None)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--models-dir", default=None)
    args = p.parse_args()
    CFG.set_dirs(args.results_dir, args.models_dir)
    CFG.set_tau_max(args.tau_max)
    CFG.set_eta_gate(args.eta_gate)
    for c in args.cell:
        if not CFG.is_cell(c):
            p.error(f"bad cell {c!r}")
    for m in args.methods:
        check_method(m)

    if args.phase == "attack":
        for c in args.cell:
            res = run_attack(c, args.methods, args.k)
            print_report(res)
            path = os.path.join(out_dir(c), "ruli.json")
            with open(path, "w") as f:
                json.dump(_jsonable(res), f, indent=1)
            print(f"  -> {path}")
        return

    shadows = list(range(args.n_shadows))
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        shadows = shadows[i::n]
    device = torch.device(args.device) if args.device else D.default_device()
    for c in args.cell:
        ds, arch = CFG.parse_cell(c)[:2]
        D.prepare(ds, features=arch != "resnet18", resnet=arch == "resnet18",
                  device=device)
        train_epochs = args.train_epochs or default_train_epochs(arch)
        sh = Shadows(c, args.k)
        _log(f"{c}: {len(sh.idx_t)} targets from D_f ({len(sh.idx_frest)} other "
             f"forget rows always in), {len(shadows)} shadows x {len(args.methods)} "
             f"methods, tau_max={CFG.TAU_MAX} eta_gate={CFG.ETA_GATE} -> {out_dir(c)}")
        t0 = time.time()
        n = sum(run_shadow(sh, s, args.methods, device, train_epochs, args.epochs)
                for s in shadows)
        M.write_manifest(os.path.join(out_dir(c), f"manifest_{args.shard or 'all'}"
                                      .replace("/", "of") + ".json"),
                         cell=c, n_shadows=args.n_shadows, shadows=shadows,
                         k=len(sh.idx_t), methods=args.methods, epochs=args.epochs,
                         train_epochs=train_epochs, units=n, device=str(device),
                         wall_clock_s=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
