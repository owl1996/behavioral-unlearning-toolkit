# AGENTS.md — notes for coding agents (and humans) changing this code

Read [README.md](README.md) first: what the code does and how to run it. This
file is what you need to change it without silently breaking it.

## 1. Mental model

* A **cell** is `{dataset}_{arch}_{scenario}_{k}` (e.g. `cifar10_mlp1_CLASS_0`).
  A **seed** `s` is one pair of reference models — `f_init` trained on D and
  `f_retrain` trained on D_r — plus every method unlearned from that `f_init`.
* One **unit of work** is a (cell, seed). `run.run_unit` trains the references
  that are missing, runs the methods that are missing, and writes one file per
  (method, seed). `aggregate.py` then reads the files of a cell and writes
  `epochs.json` / `audit.json`. No other state exists: delete a file and it is
  recomputed, keep it and it is reused.
* The retrained model is the **reference, never an input**. A method receives
  the weights of `f_init`, D_f and D_r, nothing else. `f_retrain` is read only
  by the metrics.
* Every unlearned model is **reduced on the fly** after every epoch (KL to the
  references, accuracies, per-sample KR / KI); models are not saved, only the
  numbers. The released model is the **last** epoch.

## 2. Commands

```bash
python -m unlearning.run --list                                  # datasets, methods, paper grid
python -m unlearning.run --cell toy_mlp1_CLASS_0 --seeds 0 1 --epochs 5 \
    --results-dir results_smoke --models-dir models_smoke         # smoke test, ~10 s, no download
python -m unlearning.data --check <dataset>                       # validate a dataset's files
python -m unlearning.aggregate --cell <cell>                      # re-aggregate (seconds, no GPU)
python -m unlearning.mia shadows|attack --cell <cell>             # per-example membership audit
```

There is no unit-test suite; the checks are:

1. **Smoke test** above: it must finish, and the printed table must show
   `Retrain pass_both = 1.000`, `Base pass_both = 0.000` on a CLASS cell.
2. **Bit-identity** for any change that should not move numbers (refactors,
   new options with unchanged defaults): run the same small command with the
   old and the new code into two `--results-dir`, then compare every `.npz`
   key by key, ignoring wall-clock fields (`elapsed_s`, `scalar_*_s`, and in
   `meta`: `RTE_s`, `init_s`, `fit_s`, `eta_s_*`, `distil_s`, `RTE_once_s`,
   `trace_eval_s`, `train_time_s`, `_machine`). On the same machine they must
   be equal to the bit. Do it on at least one CLASS, one SUBCLASS and one
   RANDOM cell, with proxies and baselines.
3. Long runs: launch with `python -u` and judge progress from the files
   written under `results/` (one per unit), not from the log.

## 3. Code contracts

**Method API** (`unlearning/methods/__init__.py`):

```python
init_fn, step_fn = REGISTRY[name]
state = init_fn(base_weights, forget_loader, retain_loader, X_forget, y_forget,
                device, arch, num_classes, lr)
for _ in range(epochs):
    step_fn(state)
model = state["m"]                       # read after every epoch by the trace
```

`state` keys the runner reads: `m` (required, an `nn.Module` returning logits
or unnormalised log-probabilities); `eta_star`, `A`, `h_eta_star` (logged when
present); `delta_fn` (enables the black-box target reading); any
`torch.optim.Optimizer` value (its steps are counted into `n_steps`).

**Proxy pipeline** (`methods/proxy.py`). A fit (`methods/fits.py`) has the
signature `fit(X_r, y_r, X_f, y_f, X_all, y_all, C, d[, device])` and returns
`compute_log_post(X) -> (log p_ideal(.|x), log p_init(.|x))`, two (n, C)
arrays. Rows of `X_all` are `[D_f ; D_r]` (forget block first — `gate_h`
relies on it). Then Δ = log p_ideal − log p_init, η* = `find_eta` on
Z(η) = mean_x logsumexp(log f_init + ηΔ) over the rows `ETA_GATE` names, target
= log_softmax(log f_init + η*Δ), distillation by KL on D_f and D_r weighted
|D_f|/|D| and |D_r|/|D|. Each fit has a numpy twin (`*_np`, used on CPU/MPS)
and a torch twin (`*_t`, used on CUDA): same math, keep them in step.

**KL convention**: `KL(p_ref ‖ p_model)`, reference first, in nats, averaged
over x (`metrics.kl_rows(p_ref, lp_ref, lp_model)`). Swapping the arguments
silently changes the metric.

**Cell** (`data.build_cell`): `X_train`, `y_train` (COARSE labels under
SUBCLASS), `y_train_fine`, `forget_mask`, `X_test`, `y_test` (coarse under
SUBCLASS), `num_classes` (the coarse count under SUBCLASS), `in_dim`,
`eval_sets()` (test whole, forget whole, a fixed 10 000-row retain subsample),
`loaders()` (batch `BATCH_SIZE`, shuffled).

**Files** (`config.py` names every path): references `init_<s>.npz` /
`retrain_<s>.npz` (logits on the evaluation sets), `trace_<method>_<s>.npz`
(one row per epoch), `target_<method>_<s>.npz` (black-box target), all with a
JSON `meta`. Formats are documented in README section 5 and `metrics.py`.

## 4. Invariants — do not break

1. **No oracle peeking.** Nothing a method does may read `f_retrain`, D's
   test split, or a metric. Hyper-parameters are fixed, never tuned against
   the retrained model.
2. **No model selection.** The released model is the last epoch. Report every
   epoch or a rule stated in advance (last epoch, a fixed compute budget);
   never pick the epoch closest to the retrained model.
3. **The trace does not perturb the run.** Capture in eval mode under
   `no_grad` (no RNG draw), restore the training mode (BatchNorm!), exclude the
   capture time from the runtime (`TraceWriter`).
4. **η* = 0 returns `f_init` exactly** (`grad_init` sets `no_op`): Adam would
   move the weights even on a zero signal.
5. **Every setting that changes a number** lives in `config.py` and in
   `snapshot()` (written to every manifest). A setting that changes a method's
   output is stamped in the trace `meta` and checked before reuse
   (`run.method_done`: `tau_max`, `eta_gate`, `recipe`; `aggregate.stale_recipe`).
   Add a new one the same way, or old files will be silently reused.
6. **One file per unit, atomic** (`tmp` + `os.replace`), skipped when present.
   Adding a method or a seed must never recompute the others.
7. **Seeds**: weights and batch order from `s`; RANDOM splits from `s`;
   evaluation subsamples from fixed seeds. `run_method` reseeds before every
   method, so a (cell, seed, method) result does not depend on what ran before
   it in the process. Keep it that way.
8. **MPS** lacks `linalg.solve` / `slogdet`: proxy fits run in numpy on CPU
   there (`proxy.compute_device`). Not a bug to fix.
9. **Dependencies**: torch, torchvision, numpy, scipy (+ transformers and
   pillow for DINOv2 extraction). Nothing in `unlearning/` imports from outside
   the package.

## 5. Extending

**A dataset** — one `register(DatasetSpec(...))` in `unlearning/datasets.py`
(README section 7). External embeddings: `features="external"`, then
`data.save_features(name, X_train, y_train, X_test, y_test)` once, then
`python -m unlearning.data --check name`. Nothing else in the code needs to
change: the head input dimension follows the data (`Cell.in_dim`,
`models.head_in_dim`). `toy` is the minimal complete example.

**A method**:
1. write `init_fn` / `step_fn` (a baseline in `methods/baselines.py`, a proxy
   fit in `methods/fits.py` wrapped with `proxy.proxy_method`);
2. register it in `methods/__init__.py:REGISTRY`;
3. add its name to `config.BASELINES` (no η search) or `config.PROXIES`
   (`REGISTRY` and `METHODS` must hold the same names: an assert checks it).
   A method outside `BASELINES` and `DIRAC` is treated as η-searched
   (`ETA_SEARCH`): its files are stamped and checked for `tau_max` / `eta_gate`;
4. if it distils a target add it to `DISTILLING`; if it has no `delta_fn`
   add it to `NO_TARGET`; if its algorithm may change, give it a `RECIPES`
   entry so old traces are re-run;
5. its learning rate comes from `methods.unlearn_lr` (one value per arch);
6. run the smoke test with `--methods <new>` plus one proxy and one baseline.

**A scenario** (e.g. forgetting every sample of one user / patient / site):
add a branch to `data.build_cell` that builds `forget_mask`, add the name to
`config.SCENARIOS` (cell names are parsed from it), and decide in `config.split_groups`
whether the split depends on the seed (like RANDOM: each seed its own group,
plus a control replica) or not (like CLASS: one shared split).

**A metric**: per-epoch metrics are computed in `metrics.reducer` /
`paper_metrics` and stored as `metric_<name>` in the trace; add the key to
`aggregate.PAPER_KEYS` to have it pooled. Per-sample quantities follow the
KR / KI pattern (one float per forget sample per epoch).

**One-off studies** that are not library code: put them in a separate
top-level folder (e.g. `studies/<name>/`) that imports `unlearning`, writes to
its own `results/<name>/`, and never edits `unlearning/` defaults.

## 6. Data-specific issues — read before trusting numbers on a new dataset

* **Steps, not epochs.** The proxy distillation, GA and RL+FT iterate the
  FORGET loader as their outer loop (one retain batch per forget batch for the
  first two). With |D_f| ≤ `BATCH_SIZE` (512) an "epoch" is then ONE optimiser
  step, so a small request (RANDOM_k, one user) barely moves those models in
  20 epochs, while SCRUB, SalUn, FT and GA+FT sweep all of D_r every epoch. Every trace stores
  `n_steps`: read it before comparing methods "at equal epochs".
* **Class imbalance.** CLASS_k forgets the whole class: a rare class means a
  tiny D_f (see above). RANDOM requests follow the class frequencies.
* **Empty or tiny classes.** LDA / QDA fall back to a prior floor for a class
  with no sample; `--check` prints the class counts.
* **Dimension.** LDA builds a d×d pooled covariance (ridge 1e-2 × mean
  diagonal), cost O(N d² + d³); for d in the thousands project first (PCA or a
  JL projection, as the ResNet path does with k = 256). QDA is diagonal.
* **Scaling.** Standardise external features with statistics of the training
  split only; the heads are trained with fixed learning rates and are not
  scale-invariant.
* **Duplicates.** If a forgotten sample has a (near-)duplicate in D_r, exact
  retraining does not forget it either. The KL-to-retrain metrics handle this
  correctly; a per-sample membership attack will flag it. Deduplicate across
  D_f / D_r, or report it.
* **Encoder.** DINOv2 features are generic; for medical, satellite or other
  domain images a domain encoder saved as `external` features may be needed.
  The encoder is frozen and assumed NOT trained on D (otherwise the frozen
  features themselves leak D_f, and no head-level unlearning removes that).
* **ResNet path** is CIFAR-shaped: 3-channel images upsampled to 64×64,
  ImageNet weights. Grayscale images must be converted to 3 channels.
* **SUBCLASS semantics.** The forgotten fine class keeps its coarse label: the
  target behaviour is "as if those inputs were never seen", not "misclassify
  them". Accuracy on D_f is not a forgetting score there; KL to the retrained
  model is.

## 7. Reading results — claims discipline

* KL to one retrained model has seed noise. Compare a method with the
  `Retrain` control row (the retrain-to-retrain floor), never with zero.
* `pass_frac` (δ < 0) is a relative test that a model far from both
  references also passes. Read it with `pass_both_frac`, and against the
  `Retrain` row, which does not score 1 outside the signal set either.
* Behavioral closeness is not per-example privacy. A model can match the
  retrained model on average and still let single samples be detected, e.g.
  when a proxy's forget component is fitted on the request itself so that Δ
  depends on membership. Run `unlearning.mia` before any privacy statement.
* An attack gives a lower bound on leakage: "the attack found no evidence of
  leakage beyond X", never "the method is private" or "ε-unlearning".
* An empirical ROC does not resolve FPR below 1/n_OUT: no TPR@0.1 % from a
  handful of shadows.
* Report at the finest stratum (dataset, request size, class): pooled numbers
  hide opposite effects.
* Every number in a paper or report must come from a file written by this
  code; the manifests record the command, settings, versions and hardware.
* η* depends on two settings stamped in every file: `--tau-max` (default 100,
  effectively uncapped) and `--eta-gate` (`forget` by default, `all` as in the
  paper's tables). Keep one `--results-dir` per setting.

## 8. Style

English; a module docstring with a `─` rule stating what the module does;
short comment blocks over code; no dead code or commented-out experiments.
Keep functions small and the data flow explicit (no global state other than
the `config` setters called once by the CLIs).
