"""
Data: download, feature extraction, loading, forget/retain splits.
────────────────────────────────────────────────────────────────────────────
Heads (linear / mlp1 / mlp2) read cached features: DINOv2-small CLS tokens
of the images, or embeddings saved with `save_features` (any modality);
ResNet-18 reads normalised raw images. What a dataset provides is declared in
unlearning/datasets.py. A *cell* is one `{dataset}_{arch}_{scenario}_{k}`
configuration:

    CLASS     forget every training sample of class k
    SUBCLASS  train on superclasses, forget fine class k
    RANDOM    forget k training samples drawn with np.random.default_rng(split)

    python -m unlearning.data --dataset cifar10 cifar100 [--no-features]
    python -m unlearning.data --check mydata      # validate a dataset's files
"""
import argparse
import json
import os
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from unlearning import config as CFG
from unlearning import datasets as _DS


# ── Download / extraction ────────────────────────────────────────────────────

def _tv_dataset(dataset, train, transform=None, download=False):
    spec = CFG.dataset(dataset)
    if not spec.has_images:
        raise ValueError(f"dataset {dataset!r} declares no images")
    return spec.images(CFG.RAW_DIR, train=train, transform=transform, download=download)


def raw_ready(dataset):
    spec = CFG.dataset(dataset)
    if not spec.has_images:
        return False
    if not spec.raw_marker:
        return os.path.isdir(CFG.RAW_DIR)
    return os.path.exists(os.path.join(CFG.RAW_DIR, spec.raw_marker))


FEATURE_FILES = [f"{s}_{k}.pt" for s in ("train", "test") for k in ("features", "labels")]


def features_ready(dataset):
    d = CFG.feature_dir(dataset)
    return all(os.path.exists(os.path.join(d, f)) for f in FEATURE_FILES)


def download_raw(dataset):
    os.makedirs(CFG.RAW_DIR, exist_ok=True)
    for train in (True, False):
        _tv_dataset(dataset, train, download=True)


def fetch_resnet_weights():
    """Cache the ImageNet ResNet-18 weights (torchvision hub cache)."""
    from torchvision.models import ResNet18_Weights, resnet18
    resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)


class _Collate:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        imgs, labels = zip(*batch)
        px = self.processor(images=list(imgs), return_tensors="pt")["pixel_values"]
        return px, torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def _encode(model, processor, ds, device, batch_size, num_workers):
    ldr = DataLoader(ds, batch_size=batch_size, shuffle=False,
                     num_workers=num_workers, collate_fn=_Collate(processor),
                     pin_memory=(device.type == "cuda"))
    feats, labels = [], []
    for px, y in ldr:
        out = model(pixel_values=px.to(device, non_blocking=True))
        cls = getattr(out, "pooler_output", None)
        if cls is None:
            cls = out.last_hidden_state[:, 0, :]
        feats.append(cls.detach().cpu())
        labels.append(y)
    return torch.cat(feats, 0).float(), torch.cat(labels, 0).long()


def extract_features(dataset, device=None, batch_size=64, num_workers=2):
    """DINOv2-small CLS token of every image (HF processor: resize 256,
    centre crop 224, ImageNet normalisation) -> FEATURE_DIR/<dataset>/*.pt."""
    from transformers import AutoImageProcessor, AutoModel
    device = torch.device(device) if device else default_device()
    processor = AutoImageProcessor.from_pretrained(CFG.DINOV2_MODEL)
    model = AutoModel.from_pretrained(CFG.DINOV2_MODEL).to(device).eval()
    out = CFG.feature_dir(dataset)
    os.makedirs(out, exist_ok=True)
    for split, train in (("train", True), ("test", False)):
        ds = _tv_dataset(dataset, train)
        try:
            X, y = _encode(model, processor, ds, device, batch_size, num_workers)
        except NotImplementedError:          # MPS without the CPU fallback enabled
            print("[data] a DINOv2 kernel is missing on MPS; extracting on CPU")
            device = torch.device("cpu")
            model = model.to(device)
            X, y = _encode(model, processor, ds, device, batch_size, num_workers)
        torch.save(X, os.path.join(out, f"{split}_features.pt"))
        torch.save(y, os.path.join(out, f"{split}_labels.pt"))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"dataset": dataset, "model": CFG.DINOV2_MODEL,
                   "device": str(device)}, f, indent=1)


def _as_tensors(X_train, y_train, X_test, y_test):
    out = []
    for i, a in enumerate((X_train, y_train, X_test, y_test)):
        t = a.detach().cpu() if torch.is_tensor(a) else torch.as_tensor(np.asarray(a))
        out.append((t.float() if i % 2 == 0 else t.long()).contiguous())
    return out


def validate(dataset, X_tr, y_tr, X_te, y_te):
    """Raise ValueError unless the four tensors fit `dataset`'s spec; print a
    one-line summary (shapes, class counts) otherwise."""
    C = CFG.num_classes(dataset)
    errs = []
    for split, X, y in (("train", X_tr, y_tr), ("test", X_te, y_te)):
        if X.ndim != 2:
            errs.append(f"{split}_features must be (N, d), got {tuple(X.shape)}")
        if y.ndim != 1 or X.shape[0] != y.shape[0]:
            errs.append(f"{split}: {X.shape[0]} feature rows for labels {tuple(y.shape)}")
        if y.numel() and (int(y.min()) < 0 or int(y.max()) >= C):
            errs.append(f"{split}_labels outside [0, {C})")
        if not torch.isfinite(X).all():
            errs.append(f"{split}_features has NaN or inf")
    if X_tr.ndim == 2 and X_te.ndim == 2 and X_tr.shape[1] != X_te.shape[1]:
        errs.append(f"train dim {X_tr.shape[1]} != test dim {X_te.shape[1]}")
    if errs:
        raise ValueError(f"{dataset}: " + "; ".join(errs))
    counts = torch.bincount(y_tr, minlength=C)
    empty = [int(c) for c in torch.nonzero(counts == 0).flatten()]
    print(f"[data] {dataset}: train {tuple(X_tr.shape)}, test {tuple(X_te.shape)}, "
          f"{C} classes, train counts min {int(counts.min())} / max {int(counts.max())}"
          + (f", EMPTY classes {empty}" if empty else ""))


def save_features(dataset, X_train, y_train, X_test, y_test, **meta):
    """Write a dataset's features where the heads read them: four tensors
    (float32 features (N, d), int64 labels in [0, num_classes)) and a
    meta.json (`meta` adds free-form fields, e.g. the encoder used). Validated
    BEFORE anything is written. Use it for "external" datasets: embed your
    data however you like, call this once, then run
    `<dataset>_{linear,mlp1,mlp2}_...` cells."""
    spec = CFG.dataset(dataset)
    tensors = _as_tensors(X_train, y_train, X_test, y_test)
    validate(dataset, *tensors)
    d = CFG.feature_dir(dataset)
    os.makedirs(d, exist_ok=True)
    names = ("train_features", "train_labels", "test_features", "test_labels")
    for name, t in zip(names, tensors):
        torch.save(t, os.path.join(d, f"{name}.pt.tmp"))
        os.replace(os.path.join(d, f"{name}.pt.tmp"), os.path.join(d, f"{name}.pt"))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"dataset": dataset, "source": spec.features,
                   "dim": int(tensors[0].shape[1]), **meta}, f, indent=1)
    return d


def check(dataset):
    """Validate a dataset's feature files on disk against its spec."""
    validate(dataset, *load_features(dataset))


def make_toy():
    """The synthetic `toy` dataset (see datasets.py): deterministic."""
    spec = CFG.dataset("toy")
    rng = np.random.default_rng(0)
    C, d, n_tr, n_te = spec.num_classes, 16, 500, 250
    means = rng.normal(0.0, 1.0, (C, d)) * 0.5     # overlapping classes
    for c in range(C):                  # the two superclasses apart on axis 0
        means[c] += 3.0 * (spec.superclass_map[c] - 0.5) * np.eye(d)[0]

    def draw(n):
        y = np.repeat(np.arange(C), n)
        X = means[y] + rng.normal(0.0, 1.0, (len(y), d))
        return X.astype(np.float32), y.astype(np.int64)

    X_tr, y_tr = draw(n_tr)
    X_te, y_te = draw(n_te)
    save_features("toy", X_tr, y_tr, X_te, y_te, generator="unlearning.data.make_toy")


def prepare(dataset, features=True, resnet=True, device=None):
    """Everything a cell of `dataset` needs, downloaded once."""
    spec = CFG.dataset(dataset)
    if features and not features_ready(dataset):
        if spec.features == "synthetic":
            make_toy()
        elif spec.features == "external":
            raise FileNotFoundError(
                f"no features for {dataset!r} in {CFG.feature_dir(dataset)}: "
                f"write them once with unlearning.data.save_features(...)")
    if resnet and not spec.has_images:
        raise ValueError(f"{dataset!r} has no images: resnet18 cells cannot run")
    need_raw = resnet or (features and not features_ready(dataset))
    if need_raw and not raw_ready(dataset):
        print(f"[data] downloading {dataset} -> {CFG.RAW_DIR}")
        download_raw(dataset)
    if features and not features_ready(dataset):
        print(f"[data] extracting {CFG.DINOV2_MODEL} features for {dataset} "
              f"(one-off; minutes on a GPU, longer on CPU)")
        extract_features(dataset, device=device)
    if resnet:
        fetch_resnet_weights()


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Loading ──────────────────────────────────────────────────────────────────

def load_features(dataset):
    d = CFG.feature_dir(dataset)
    if not features_ready(dataset):
        raise FileNotFoundError(f"no features in {d}: run "
                                f"`python -m unlearning.data --dataset {dataset}`")
    ld = lambda n: torch.load(os.path.join(d, n), weights_only=False)
    return (ld("train_features.pt").float(), ld("train_labels.pt").long(),
            ld("test_features.pt").float(), ld("test_labels.pt").long())


def _to_tensors(ds):
    Xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=CFG.BATCH_SIZE, shuffle=False):
        Xs.append(x)
        ys.append(y)
    return torch.cat(Xs).float(), torch.cat(ys).long()


def load_raw(dataset):
    """Normalised 3x32x32 float tensors (no augmentation)."""
    import torchvision.transforms as T
    if not raw_ready(dataset):
        raise FileNotFoundError(f"no raw {dataset} in {CFG.RAW_DIR}: run "
                                f"`python -m unlearning.data --dataset {dataset}`")
    tf = T.Compose([T.ToTensor(), T.Normalize(*CFG.dataset(dataset).norm)])
    X_tr, y_tr = _to_tensors(_tv_dataset(dataset, True, tf))
    X_te, y_te = _to_tensors(_tv_dataset(dataset, False, tf))
    return X_tr, y_tr, X_te, y_te


_CACHE = {}


def load(dataset, arch):
    """(X_train, y_train, X_test, y_test), memoised (read-only, shared)."""
    key = (dataset, "resnet18" if arch == "resnet18" else "head")
    if key not in _CACHE:
        if len(_CACHE) >= 2:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = load_raw(dataset) if arch == "resnet18" else load_features(dataset)
    return _CACHE[key]


# ── Cells ────────────────────────────────────────────────────────────────────

@dataclass
class Cell:
    name: str
    dataset: str
    arch: str
    scenario: str
    to_forget: int
    split_seed: int
    X_train: torch.Tensor = field(repr=False)
    y_train: torch.Tensor = field(repr=False)     # training labels (superclass under SUBCLASS)
    X_test: torch.Tensor = field(repr=False)
    y_test: torch.Tensor = field(repr=False)
    forget_mask: torch.Tensor = field(repr=False)
    num_classes: int = 0
    label: str = ""
    y_train_fine: torch.Tensor = field(default=None, repr=False)
    y_test_fine: torch.Tensor = field(default=None, repr=False)

    @property
    def in_dim(self):
        """Feature dimension of a head (None for image inputs)."""
        return int(self.X_train.shape[1]) if self.X_train.ndim == 2 else None

    @property
    def retain_mask(self):
        return ~self.forget_mask

    @property
    def X_forget(self):
        return self.X_train[self.forget_mask]

    @property
    def y_forget(self):
        return self.y_train[self.forget_mask]

    @property
    def X_retain(self):
        return self.X_train[self.retain_mask]

    @property
    def y_retain(self):
        return self.y_train[self.retain_mask]

    def loaders(self):
        """(forget_loader, retain_loader) handed to the unlearning methods."""
        f = DataLoader(TensorDataset(self.X_forget, self.y_forget),
                       batch_size=CFG.BATCH_SIZE, shuffle=True)
        r = DataLoader(TensorDataset(self.X_retain, self.y_retain),
                       batch_size=CFG.BATCH_SIZE, shuffle=True)
        return f, r

    def retain_eval_idx(self):
        rng = np.random.default_rng(CFG.RETAIN_EVAL_SEED)
        n_r = int(self.retain_mask.sum())
        return np.sort(rng.choice(n_r, min(CFG.RETAIN_EVAL_N, n_r), replace=False))

    def eval_sets(self):
        """{name: (X, y)}: full test set, full forget set, retain subsample."""
        idx = torch.from_numpy(self.retain_eval_idx())
        return {"test": (self.X_test, self.y_test),
                "forget": (self.X_forget, self.y_forget),
                "retain": (self.X_retain[idx], self.y_retain[idx])}


def build_cell(cell, split_seed=CFG.SPLIT_SEED):
    dataset, arch, scenario, k = CFG.parse_cell(cell)
    X_tr, y_tr, X_te, y_te = load(dataset, arch)
    n_fine = CFG.num_classes(dataset)
    y_train, y_test, num_classes = y_tr, y_te, n_fine
    if scenario == "CLASS":
        forget = (y_tr == k)
        label = (f"CLASS {k} ({CFG.class_name(dataset, k)}), "
                 f"{int(forget.sum())} samples")
    elif scenario == "SUBCLASS":
        smap = CFG.superclass_map(dataset)
        mapping = torch.zeros(len(smap), dtype=torch.long)
        for fine, coarse in smap.items():
            mapping[fine] = coarse
        y_train, y_test = mapping[y_tr], mapping[y_te]
        forget = (y_tr == k)
        num_classes = len(set(smap.values()))
        sup = int(smap[k])
        label = (f"SUBCLASS {CFG.class_name(dataset, k)} (fine {k}) "
                 f"→ superclass {CFG.superclass_names(dataset)[sup]} ({sup}), "
                 f"{int(forget.sum())} samples")
    else:
        rng = np.random.default_rng(split_seed)
        nf = max(1, int(k))
        chosen = rng.choice(len(y_tr), nf, replace=False)
        forget = torch.zeros(len(y_tr), dtype=torch.bool)
        forget[chosen] = True
        label = f"RANDOM {nf} samples (split_seed={split_seed})"
    return Cell(name=cell, dataset=dataset, arch=arch, scenario=scenario,
                to_forget=k, split_seed=split_seed, X_train=X_tr,
                y_train=y_train, X_test=X_te, y_test=y_test,
                forget_mask=forget, num_classes=num_classes, label=label,
                y_train_fine=y_tr, y_test_fine=y_te)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", nargs="+", default=CFG.DATASETS,
                   choices=sorted(_DS.REGISTRY))
    p.add_argument("--no-features", action="store_true",
                   help="skip DINOv2 extraction (ResNet cells only need raw images)")
    p.add_argument("--check", nargs="+", default=None, metavar="DATASET",
                   help="only validate the feature files of these datasets")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.check:
        for ds in args.check:
            check(ds)
        return
    for ds in args.dataset:
        spec = CFG.dataset(ds)
        prepare(ds, features=not args.no_features, resnet=spec.has_images,
                device=args.device)
    print("[data] ready")


if __name__ == "__main__":
    main()
