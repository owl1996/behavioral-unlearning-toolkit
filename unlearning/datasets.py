"""
Dataset registry: everything the rest of the code knows about a dataset.
────────────────────────────────────────────────────────────────────────────
A dataset is one `DatasetSpec`. Its inputs come in one or two forms:

  features  an (N, d) float matrix per split, read by the heads (linear,
            mlp1, mlp2). Three sources:
              "dinov2"     extracted from the images with DINOv2-small (needs
                           `images`), cached under data/dinov2-small/<name>/
              "external"   embeddings you computed yourself (text, tabular,
                           audio, another image encoder...), saved under
                           data/features/<name>/ with `data.save_features`
              "synthetic"  generated on the fly (the `toy` dataset below)
  images    normalised 3xHxW tensors, read by resnet18 (needs `images`).

Adding a dataset = one `register(DatasetSpec(...))` call at the bottom of
this file (see `toy` for the smallest complete example and the README,
section "Add a dataset"). Rules, checked at registration:
  * the name is lowercase letters and digits only: cell names are split on "_";
  * labels are integers in [0, num_classes);
  * SUBCLASS cells need `superclass_map` (fine label -> coarse label).

This module imports nothing from the package, so config.py can import it.
"""
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

NAME_RE = re.compile(r"^[a-z0-9]+$")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_classes: int
    features: str = "dinov2"                  # "dinov2" | "external" | "synthetic"
    class_names: Tuple[str, ...] = ()         # optional, for logs only
    # SUBCLASS scenario (optional): train on coarse labels, forget one fine label.
    superclass_map: Optional[Dict[int, int]] = None
    superclass_names: Optional[Dict[int, str]] = None
    # Keys k of the CLASS_k / SUBCLASS_k cells that `--grid` runs for it.
    class_keys: Tuple[int, ...] = ()
    # Images (optional): `images(root, train, transform, download)` returns a
    # torch Dataset of (PIL image, int label); `raw_marker` is a path under
    # data/raw/ whose existence means the download is complete; `norm` is the
    # per-channel (mean, std) used for resnet18.
    images: Optional[Callable] = field(default=None, compare=False)
    raw_marker: Optional[str] = None
    norm: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]] = None

    @property
    def has_images(self):
        return self.images is not None

    @property
    def has_superclasses(self):
        return self.superclass_map is not None


REGISTRY: Dict[str, DatasetSpec] = {}


def register(spec):
    if not NAME_RE.match(spec.name):
        raise ValueError(f"dataset name {spec.name!r}: lowercase letters and "
                         f"digits only (cell names are split on '_')")
    if spec.features not in ("dinov2", "external", "synthetic"):
        raise ValueError(f"{spec.name}: features must be dinov2, external or synthetic")
    if spec.features == "dinov2" and not spec.has_images:
        raise ValueError(f"{spec.name}: DINOv2 features are extracted from images")
    if spec.class_names and len(spec.class_names) != spec.num_classes:
        raise ValueError(f"{spec.name}: {len(spec.class_names)} class names "
                         f"for {spec.num_classes} classes")
    if spec.has_superclasses:
        if sorted(spec.superclass_map) != list(range(spec.num_classes)):
            raise ValueError(f"{spec.name}: superclass_map must map every "
                             f"fine label 0..{spec.num_classes - 1}")
        coarse = sorted(set(spec.superclass_map.values()))
        if coarse != list(range(len(coarse))):
            raise ValueError(f"{spec.name}: coarse labels must be 0..K-1")
        if spec.superclass_names is not None and sorted(spec.superclass_names) != coarse:
            raise ValueError(f"{spec.name}: superclass_names must name every coarse label")
    REGISTRY[spec.name] = spec
    return spec


def get(name):
    if name not in REGISTRY:
        raise ValueError(f"unknown dataset {name!r}; registered: {sorted(REGISTRY)} "
                         f"(add one in unlearning/datasets.py)")
    return REGISTRY[name]


def _torchvision(cls_name):
    """images(root, train, transform, download) for a torchvision dataset
    whose constructor takes `train=` (CIFAR10/100, MNIST, FashionMNIST...)."""
    def images(root, train, transform=None, download=False):
        import torchvision
        cls = getattr(torchvision.datasets, cls_name)
        return cls(root, train=train, transform=transform, download=download)
    return images


# ── CIFAR-10 / CIFAR-100 (the paper's datasets) ──────────────────────────────

CIFAR10_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog",
                   "frog", "horse", "ship", "truck")
CIFAR100_CLASSES = (
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree",
    "pear", "pickup_truck", "pine_tree", "plain", "plate", "poppy",
    "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail",
    "snake", "spider", "squirrel", "streetcar", "sunflower", "sweet_pepper",
    "table", "tank", "telephone", "television", "tiger", "tractor", "train",
    "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf",
    "woman", "worm",
)
# CIFAR-10 SUBCLASS: vehicle (0) / animal (1).
CIFAR10_SUPERCLASS_MAP = {**{c: 0 for c in (0, 1, 8, 9)},
                          **{c: 1 for c in (2, 3, 4, 5, 6, 7)}}
CIFAR10_SUPERCLASS_NAMES = {0: "vehicle", 1: "animal"}
# CIFAR-100 SUBCLASS: the 20 canonical superclasses.
CIFAR100_SUPERCLASS_NAMES = {
    0: "aquatic_mammals", 1: "fish", 2: "flowers", 3: "food_containers",
    4: "fruit_and_vegetables", 5: "household_electrical_devices",
    6: "household_furniture", 7: "insects", 8: "large_carnivores",
    9: "large_man-made_outdoor_things", 10: "large_natural_outdoor_scenes",
    11: "large_omnivores_and_herbivores", 12: "medium_mammals",
    13: "non-insect_invertebrates", 14: "people", 15: "reptiles",
    16: "small_mammals", 17: "trees", 18: "vehicles_1", 19: "vehicles_2",
}
_CIFAR100_FINE_TO_COARSE = (
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
)

register(DatasetSpec(
    name="cifar10", num_classes=10, class_names=CIFAR10_CLASSES,
    superclass_map=CIFAR10_SUPERCLASS_MAP,
    superclass_names=CIFAR10_SUPERCLASS_NAMES, class_keys=(0, 2, 4, 6, 8),
    images=_torchvision("CIFAR10"), raw_marker="cifar-10-batches-py",
    norm=((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))))

register(DatasetSpec(
    name="cifar100", num_classes=100, class_names=CIFAR100_CLASSES,
    superclass_map=dict(enumerate(_CIFAR100_FINE_TO_COARSE)),
    superclass_names=CIFAR100_SUPERCLASS_NAMES, class_keys=(0, 20, 40, 60, 80),
    images=_torchvision("CIFAR100"), raw_marker="cifar-100-python",
    norm=((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))))

# ── toy: synthetic Gaussian classes, no download (pipeline checks, examples) ─
# 4 classes in 16 dimensions, 500 training and 250 test points per class;
# superclasses {0, 1} -> 0 and {2, 3} -> 1, so every scenario runs on it.
# Generated by `data.prepare` (data.TOY) into data/features/toy/.

register(DatasetSpec(
    name="toy", num_classes=4, features="synthetic",
    class_names=("a0", "a1", "b0", "b1"),
    superclass_map={0: 0, 1: 0, 2: 1, 3: 1}, superclass_names={0: "a", 1: "b"},
    class_keys=(0, 2)))

# ── Your datasets ────────────────────────────────────────────────────────────
# Example for embeddings you computed yourself (any modality):
#
#   register(DatasetSpec(name="mydata", num_classes=5, features="external",
#                        class_keys=(0, 1)))
#
# then write the four tensors once with
#   from unlearning.data import save_features
#   save_features("mydata", X_train, y_train, X_test, y_test)
# and run `python -m unlearning.run --cell mydata_mlp1_CLASS_0`.
