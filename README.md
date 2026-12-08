# Behavioral unlearning from proxies

A benchmark and a small library for **machine unlearning of classifiers**:

* **unlearning methods**: proxy-based methods (LDA / QDA fits, the 2C lift,
  Dirac proxies, FT-2C) and six baselines (SCRUB, SalUn, RL+FT, GA+FT, FT, GA);
* **behavioral evaluation** against exact retraining, after **every**
  unlearning epoch (no model selection): accuracies, KL to the retrained model,
  a per-sample forget audit, runtimes;
* **a per-example membership / unlearning inference attack** (U-LiRA / RULI
  with shadow models) to audit any method at the level of single samples;
* **datasets**: CIFAR-10 / CIFAR-100 out of the box (frozen DINOv2 features or
  an end-to-end ResNet-18), a synthetic `toy` dataset for quick checks, and any
  other dataset through one registry entry (images or precomputed embeddings
  of any modality).

Everything is plain PyTorch + NumPy, runs on CUDA, Apple MPS or CPU, and
writes raw numbers only (no figures).

Working on this code with a coding agent? Read [AGENTS.md](AGENTS.md) first:
contracts, invariants and pitfalls.

---

## 1. Install

Python ≥ 3.9.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Quickstart

```bash
# Under a minute, no download: the synthetic dataset, every method, 2 seeds.
python -m unlearning.run --cell toy_mlp1_CLASS_0 --seeds 0 1

# One CIFAR-10 cell, a few methods, two seeds (downloads CIFAR-10 and
# DINOv2-small, extracts features once, trains the references, unlearns,
# aggregates):
python -m unlearning.run --cell cifar10_mlp1_CLASS_0 --methods LDA-2C-Grad SCRUB --seeds 42 0

# The same cell with every method and the 5 default seeds:
python -m unlearning.run --cell cifar10_mlp1_CLASS_0

# The full grid of the paper (112 cells, 5 seeds, all methods):
python -m unlearning.run --grid all            # or --grid head / --grid resnet

# What exists (datasets, methods, cells):
python -m unlearning.run --list
```

Each run ends with a summary per cell (last unlearning epoch, mean over seeds):

```
cifar10_mlp1_CLASS_0  (CLASS 0 (airplane), 5000 samples)  seeds 42 0  signal set .../5000
  method                   Acc_test Acc_forget  KL_test      delta pass_both
  Retrain                     ...        0.00   ...          ...     1.000
  Base                        ...       ...     ...          ...     0.000
  LDA-2C-Grad                 ...
```

The `toy` numbers are a plumbing check, not a result.

## 3. What can be chosen

**Cell** = `{dataset}_{arch}_{scenario}_{k}`:

| part | values |
|---|---|
| dataset | `cifar10`, `cifar100`, `toy`, or any dataset you register (section 7) |
| arch | `linear`, `mlp1`, `mlp2` (heads on cached features), `resnet18` (ImageNet ResNet-18 fine-tuned end to end; datasets with images only) |
| scenario, k | `CLASS_k`: forget every training sample of class k · `SUBCLASS_k`: train on superclasses, forget fine class k (needs a superclass map) · `RANDOM_k`: forget k random training samples |

The paper's grid: CLASS and SUBCLASS with k ∈ {0,2,4,6,8} (CIFAR-10) or
{0,20,40,60,80} (CIFAR-100), RANDOM with k ∈ {1,10,100,1000}; 4 archs; 2
datasets → 112 cells. `--grid head --datasets toy` runs the same grid shape on
another dataset (its `class_keys`).

**Methods** (`--methods`, default: all that apply to the cell). `-Grad` = the
proxy target is distilled into the network by KL gradient descent.

| method | family | description |
|---|---|---|
| `LDA-2C-Grad` | 2C proxy | one LDA on the lifted labels (y, s ∈ {retain, forget}) |
| `Dirac-Dirac-2C-Grad` | 2C proxy | closed-form Dirac 2C target (η* = 1) |
| `FT-2C` | 2C proxy | 2C posterior fitted discriminatively (fine-tuned duplicated head); the released model is the target itself, no distillation |
| `LDA-Mixture-Grad`, `QDA-Mixture-Grad` | mixture proxy | separate fits on D_r and D_f, Bayes mixture |
| `Dirac-Dirac-Grad` | mixture proxy | Dirac mixture target (η* = 1) |
| `LDA-Naive-Grad`, `QDA-Naive-Grad` | naive proxy | independent fits on D_r and D |
| `SCRUB` | baseline | Kurmanji et al. (2023), official loop: max-step on D_f during the first 2 epochs, min-step over all of D_r every epoch; T = 4 (KL × T²), α = 0.001, γ = 0.99 |
| `SalUn` | baseline | Fan et al. (2024), Alg. 1: global top-50 % saliency mask of the forget gradient, then CE on D_f (wrong labels) ∪ D_r with the masked gradient |
| `RL+FT`, `GA+FT`, `FT`, `GA` | baselines | random wrong labels + fine-tuning, one ascent epoch + fine-tuning, fine-tuning, gradient ascent |
| `LDA-2C-l{3,4,34}d{512,256,128}-Grad` | ResNet only | LDA-2C fitted on layer3 / layer4 / both, JL-projected to 512/256/128 dims (`l3d256` = `LDA-2C-Grad`) |
| `LDA-2C-l{1,2,23}d{512,256,128}-Grad` | ResNet only | same on shallower layers, **target only** (no distillation, no epoch axis) |
| `Dirac-Dirac-FO-Grad`, `Dirac-Dirac-2C-FO-Grad` | forget-only | the Dirac proxies distilled on D_f only |

**How a proxy unlearns.** Two closed-form models are fitted on the training
data: p_ideal (meant to mimic a model trained on D_r) and p_init (on D). Their
log-ratio Δ(x) = log p_ideal(·|x) − log p_init(·|x) is the unlearning
direction; the target is log_softmax(log f_init(·|x) + η*·Δ(x)), where η* is
the largest step for which the guarantee holds (the zero of
Z(η) = E_x logsumexp(log f_init + ηΔ), searched on (0, τ_max]); η* = 0 means
the proxy is not admissible and f_init is returned untouched. The network is
then distilled toward the target (`-Grad`), or the target itself is released
(FT-2C, and the black-box `target_*` readings below).

**Other options**: `--seeds` (default `42 0 1 2 3`), `--epochs` (unlearning
epochs, default 20), `--train-epochs` (reference training: epochs for heads,
default 100; epoch cap for ResNet, default 60), `--tau-max` (upper end of the
η* search, default 100, i.e. effectively uncapped), `--eta-gate` (`forget`, the
default: Z is averaged over D_f; `all`: over the whole of D), `--device`,
`--results-dir`, `--models-dir`, `--datasets` (with `--grid`).

Aggregation reads **every seed on disk** for a cell, not only the ones of the
last command; `python -m unlearning.aggregate --seeds 42 0 1 2 3` restricts it.

## 4. Protocol (fixed; all values in `unlearning/config.py`)

For a cell and a seed s:

1. **References.** `init_s` trained on D and `retrain_s` trained on D_r, both
   from `torch.manual_seed(s)`. Heads: Adam (lr 1e-3, wd 1e-4), cosine, batch
   512, 100 epochs. ResNet-18: ImageNet weights, inputs upsampled to 64×64, Adam
   (lr 1e-3, wd 1e-4), cosine, batch 128, until 99 % training accuracy (cap 60
   epochs).
2. **Split.** CLASS/SUBCLASS: the forget set is defined by the labels (the
   seeds share it). RANDOM: drawn with `np.random.default_rng(s)`, so each seed
   is its own problem; each RANDOM seed also trains one control pair (weight
   seed 1000 + s, same split) so that the control rows have two references.
3. **Unlearning.** Every method starts from `init_s` (seeded with s) and runs
   20 epochs; the released model is the **last** epoch (no model selection).
   Heads: lr 1e-3; ResNet: lr 1e-4. Baselines follow the algorithms of their
   papers' official code; optimiser (Adam), learning rate, batch size and the
   20 epochs are the bench's, identical for every method. Learning rates are
   not searched: the official recipes search them against the retrained
   model, which this protocol forbids (the retrained model is only ever read
   by the metrics).
4. **Evaluation after every epoch**, against the same seed's references:
   test set (2000-row fixed subsample), full forget set, retain set (2000 rows
   of a fixed 10 000-row subsample of D_r). Runtime excludes these evaluations.

## 5. Outputs

```
results/
├── epochs_grid.csv                 pooled rows of every aggregated cell
├── mia/<cell>/                     the membership audit (section 6)
└── <cell>/
    ├── epochs.json, epochs.csv     every metric × method × seed × epoch (+ pooled, controls, targets)
    ├── audit.json                  per-sample forget audit of the released models
    ├── audit_forget_split<g>.npz   per-sample KR / KI database behind audit.json
    ├── floor_pairs.json            every retrain-to-retrain / retrain-to-init KL pair
    ├── eval_meta_split<g>.npz      evaluation-row indices, fine labels, split sizes
    ├── manifest_seed<s>.json       settings, versions, hardware, wall-clock of a run
    └── logits/split<g>/            RAW DATA written by the runner
        ├── init_<s>.npz, retrain_<s>.npz   reference logits on test / forget / retain
        ├── trace_<method>_<s>.npz          one row per unlearning epoch
        └── target_<method>_<s>.npz         the proxy's black-box target (before distillation)
```

`<g>` is the split group: `42` for CLASS/SUBCLASS, the seed for RANDOM.
Initial-model checkpoints go to `models/` (needed to add methods later).

**`trace_<method>_<s>.npz`** (E = epochs, N_f = forget-set size):

| key | shape | content |
|---|---|---|
| `epoch`, `n_steps`, `elapsed_s` | [E] | epoch index, cumulative optimiser steps, cumulative runtime (s) |
| `metric_KL`, `metric_KL_forget`, `metric_KL_retain` | [E] | E_x KL(p_retrain ‖ p_model), nats, on test / forget / retain |
| `metric_acc_{test,forget,retain}` | [E] | top-1 accuracy (%) |
| `metric_sacc_{test,forget}` | [E] | sampled accuracy E_x p_model(y\|x) (%) |
| `scalar_eta_star`, `scalar_A` | [E] | η* and the admissibility quantity A (proxies) |
| `scalar_{init,fit,eta_s_cum,eta_s_mean,distil,RTE_once}_s`, `scalar_eta_calls` | [E] | runtime split: proxy fit, η* search, epoch loop |
| `KR`, `KI` | [E, N_f] | per forget sample: KL(p_retrain ‖ p_model), KL(p_init ‖ p_model) |
| `y_forget`, `idx_forget`, `meta` | | labels, row indices, JSON metadata |

**`epochs.json`**: `rows[method].per_seed["split<g>/seed<s>"][epoch]` holds, per
epoch, the trace metrics above plus the audit readings (`KR_mean`, `KI_mean`,
`delta_mean`, `delta_median`, `delta_of_means`, `pass_frac`, `pass_both_frac`,
`frac_resolved`, and the same restricted to the signal set with suffix
`_signal`) and costs relative to the same seed's retraining time
(`*_frac_retrain`); `rows[method].pooled[epoch]` has `<metric>_mean`, `_std`
and `_wmean` over seeds. `targets[method]` = the black-box targets, `controls`
= the `Retrain` and `Base` rows, `signal` = signal-set sizes, `rte` =
reference training times and hardware stamps.

**Audit definitions.** Per forget sample i and released model M:
KR_i = KL(p_retrain ‖ p_M)(x_i), KI_i = KL(p_init ‖ p_M)(x_i), δ_i = KR_i − KI_i.
`pass` ⇔ δ_i < 0; `pass_both` ⇔ δ_i < 0 and KR_i < KL(p_retrain ‖ p_init)(x_i).
Control rows use only references, off-diagonal (a model is never its own
reference): `Retrain` (released = another seed's retrained model) and `Base`
(released = the initial model). The **signal set** keeps the forget samples
where `Retrain` passes both conditions and `Base` fails, on every pairing; on it
`Retrain` scores 1 and `Base` 0 by construction. Read `pass_frac` together with
`pass_both_frac` and against the `Retrain` row: a model far from both
references can pass the ratio test alone.

## 6. Membership audit (U-LiRA / RULI)

Can an attacker tell, for one forget sample, whether it was trained on and
erased, or never seen? `unlearning/mia.py` trains shadow models in which each
of K targets drawn from D_f is a member with probability 1/2, runs every
audited method in every shadow (so the attacker knows the unlearning
algorithm), and fits a per-target likelihood-ratio attack (LiRA, fixed
variance, 1/3 of the shadows to fit, 2/3 to score).

```bash
python -m unlearning.mia shadows --cell cifar10_linear_CLASS_0 --n-shadows 64
python -m unlearning.mia attack  --cell cifar10_linear_CLASS_0
# quick check on the synthetic data (about a minute):
python -m unlearning.mia shadows --cell toy_linear_CLASS_0 --n-shadows 24 --k 100
python -m unlearning.mia attack  --cell toy_linear_CLASS_0 --k 100
```

Rows: `Base` (no unlearning), `Retrain` (the null: same law in both worlds,
AUC ≈ 0.5), any method name, and `target:<proxy>` (the proxy's black-box
target before distillation). Reported: AUC, TPR at FPR 1 % / 0.1 % (with the
lowest FPR the empirical ROC can resolve, 1/n_OUT), TPR on the most vulnerable
targets, the signed IN−OUT gap (over- vs under-unlearning), per-target AUC
and the number of targets whose AUC exceeds the 95th percentile of
`Retrain`'s, plus utility and KL to the same shadow's retrain. Output:
`results/mia/<cell>/s<shadow>/<method>.npz` (logits) and `ruli.json`.

Cost: one reference pair and one run of every method per shadow (64 shadows
recommended, at least 16; `--shard i/n` splits them across jobs). The two
reference weights of every shadow are cached under `models/mia/<cell>/`. An attack gives an
empirical lower bound on leakage: a low score means *this attack found no
evidence of leakage*, not a guarantee. Behavioral closeness to the retrained
model (section 5) and per-example indistinguishability are different
properties; measure both.

## 7. Add a dataset

Every dataset is one `DatasetSpec` in [`unlearning/datasets.py`](unlearning/datasets.py).

**Embeddings you computed yourself** (text, tabular, audio, medical images
through a domain encoder...) — heads only:

```python
# unlearning/datasets.py
register(DatasetSpec(name="mydata", num_classes=5, features="external",
                     class_keys=(0, 1),                     # CLASS_k cells of --grid
                     superclass_map={0: 0, 1: 0, 2: 1, 3: 1, 4: 1}))   # optional, for SUBCLASS
```

```python
# once, anywhere: float features (N, d), integer labels in [0, num_classes)
from unlearning.data import save_features
save_features("mydata", X_train, y_train, X_test, y_test)
```

```bash
python -m unlearning.data --check mydata            # shapes, labels, NaNs, class counts
python -m unlearning.run --cell mydata_mlp1_CLASS_0 --seeds 0 1
```

**An image dataset from torchvision** (DINOv2 features extracted
automatically, ResNet-18 available): give `images`, `raw_marker` and `norm`
as for CIFAR in `datasets.py`. Images must be 3-channel; the ResNet path
upsamples to 64×64.

Names are lowercase letters and digits only (cells are split on `_`). See
AGENTS.md, "Data-specific issues", before trusting numbers on a new dataset.

## 8. Add a method

A method is a pair `(init_fn, step_fn)` registered in
[`unlearning/methods/__init__.py`](unlearning/methods/__init__.py) and named in
`config.METHODS`:

```python
state = init_fn(base_weights, forget_loader, retain_loader, X_forget, y_forget,
                device, arch, num_classes, lr)
for _ in range(epochs):
    step_fn(state)            # state["m"] is the current model, read after each epoch
```

A proxy only needs a fit `(X_r, y_r, X_f, y_f, X_all, y_all, C, d) ->
compute_log_post(X) -> (log p_ideal, log p_init)` (see
[`methods/fits.py`](unlearning/methods/fits.py)) wrapped with
`proxy_method("fit", (fit_numpy, fit_torch))`. Details in AGENTS.md.

## 9. Compute, parallelism, resuming

Measured for the paper's grid on V100/A100-class GPUs: ≈ 7.5 GPU-hours for
the 84 head cells, ≈ 51 GPU-hours for the 28 ResNet cells; ≈ 8 GB of results.

Every (cell, seed) is independent. For a job array, print one command per
unit, run them anywhere, then aggregate:

```bash
python -m unlearning.data --dataset cifar10 cifar100      # once, before the array
python -m unlearning.run --grid all --tasks > tasks.txt   # 560 independent commands + 1 aggregate
```

Every output is written atomically and skipped when present: re-running a
command resumes a killed run, and adding a method or a seed computes only
that. A results folder never mixes settings: the runner refuses to resume from
files produced with another `--train-epochs`, `--tau-max` or `--eta-gate`.

## 10. Reproducibility

* Every source of randomness is seeded: weights and batch order (`s`), RANDOM
  splits (`s`), evaluation subsamples (seed 0), ResNet JL projections (seed 0).
  Each (cell, seed, method) run is independent of what else runs in the process.
* Same hardware and software → bit-identical results. Across hardware, float
  rounding (cuDNN / BLAS) differs, so numbers agree statistically, not bitwise.
* The proxy fits run in torch on CUDA and in numpy on CPU/MPS: same math,
  different rounding.
* Linear heads reach the same model across hardware (logits within ~1e-3);
  MLP heads and ResNets need not. The **signal set** is defined by the
  reference models, so on a different machine it can change by a few percent
  of the forget set, which shifts every `*_signal` column of a cell together.
* Runtimes are wall-clock; compare them only between files with the same
  `_machine` stamp (`epochs.json → rte.cross_node` lists mismatches).
* The paper's tables were produced with `--tau-max 100 --eta-gate all`; the
  default gate here is `forget`. Use a separate `--results-dir` per setting.

## 11. Code map

```
unlearning/
├── datasets.py        dataset registry (add datasets here)
├── config.py          every hyper-parameter, the grid, the method roster, paths
├── data.py            download, feature extraction, save_features, cells and splits
├── models.py          linear / mlp1 / mlp2 heads, ResNet-18, reference training
├── run.py             runner: references -> methods (traced per epoch) -> aggregate
├── metrics.py         per-epoch reduction, KL convention, file formats, manifests
├── aggregate.py       controls, signal set, per-sample audit, epochs.json
├── mia.py             shadow models + per-example LiRA attack
└── methods/
    ├── __init__.py    method registry (name -> init_fn, step_fn)
    ├── proxy.py       proxy pipeline: fit -> Delta -> eta* -> distillation
    ├── fits.py        closed-form LDA / QDA fits (naive, mixture, 2C), Dirac targets
    ├── ft2c.py        FT-2C
    └── baselines.py   SCRUB, SalUn, RL+FT, GA+FT, FT, GA
```

## License

MIT, see [LICENSE](LICENSE).
