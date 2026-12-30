from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset, TensorDataset
from torchvision import datasets, transforms as T

from .splits import (_CIFAR10_FINE_TO_COARSE, _CIFAR100_FINE_TO_COARSE,
                     legacy_manifest, validate_manifest)


META = Path(__file__).resolve().parents[1] / "metadata"
LISTS = {
    "imagenet-lt": ("ImageNet_LT", "test", "imagenet_lt_hierarchy_curated_v2"),
    "places-lt": ("Places_LT", "test", "places_lt_hierarchy_scene16"),
    "inat18": ("iNaturalist18", "val", "inaturalist18_hierarchy_family"),
}
NAMES = ("cifar100-lt", "cifar10-lt", "cifar100", "imagenet", *LISTS, "aircraft", "cub", "demo")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reindex(names):
    ids = {}
    return [ids.setdefault(name, len(ids)) for name in names]


def fields(file):
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield line.strip().split(maxsplit=1)


class Pictures(Dataset):
    def __init__(self, root, pairs, transform):
        self.root = root
        self.samples = list(pairs)
        self.targets = [y for _, y in self.samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        with Image.open(self.root / path) as image:
            return self.transform(image.convert("RGB")), y


def cifar_rows(targets, k, ir, manifest=None, counts=None):
    labels = np.asarray(targets)
    if manifest:
        if manifest["protocol"] == "legacy-randomstate-classwise-sampling-fixed-terminal":
            if legacy_manifest(labels, manifest["sampling_seed"]) != manifest:
                raise ValueError("The Stage 1 training split does not match this dataset")
        else:
            validate_manifest(manifest, labels)
        if manifest["ir"] != ir or manifest["dataset"] != f"cifar{k}":
            raise ValueError("Dataset or IR does not match the Stage 1 manifest")
        return manifest["train"]
    rng = np.random.RandomState(0)
    rows = []
    for c in range(k):
        ids = np.flatnonzero(labels == c)
        rng.shuffle(ids)
        n = int(len(ids) * (1. / ir) ** (c / (k - 1)))
        if counts is not None and counts[c] != n:
            raise ValueError("Checkpoint class counts differ; check --dataset and --ir")
        rows.extend(ids[:n].tolist())
    return rows


def transforms(small, augment):
    if small:
        ops = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.TrivialAugmentWide()] if augment else []
        norm = T.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010))
    else:
        ops = ([T.RandomResizedCrop(224), T.RandomHorizontalFlip()] if augment
               else [T.Resize(256), T.CenterCrop(224)])
        norm = T.Normalize((.485, .456, .406), (.229, .224, .225))
    return T.Compose([*ops, T.ToTensor(), norm])


def aircraft_data(root):
    for folder in (root, root / "data", root / "fgvc-aircraft-2013b" / "data"):
        if (folder / "variants.txt").is_file():
            root = folder
            break
    names = (root / "variants.txt").read_text(encoding="utf-8").splitlines()
    ids = {name.strip(): i for i, name in enumerate(names)}
    families = dict(fields(root / "images_family_trainval.txt"))
    labels = {}
    for image_id, variant in fields(root / "images_variant_trainval.txt"):
        if labels.setdefault(variant, families[image_id]) != families[image_id]:
            raise ValueError(f"Inconsistent Aircraft family for {variant}")
    return root, ids, reindex([labels[v] for v in ids])


def read_list(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                image, y = line.strip().rsplit(maxsplit=1)
                yield image, int(y)


class Benchmark:
    def __init__(self, name, root, ir=100, taxonomy=None, train_list=None, eval_list=None):
        self.name, self.root = name, Path(root)
        self.ir = ir if name in ("cifar100-lt", "cifar10-lt") else 1
        self.small = name.startswith("cifar") or name == "demo"
        self.lists = {True: train_list, False: eval_list}
        if name == "demo":
            mapping = [0, 0, 1, 1, 2, 2]
        elif self.small:
            mapping = _CIFAR10_FINE_TO_COARSE if name == "cifar10-lt" else _CIFAR100_FINE_TO_COARSE
        elif name in LISTS or name == "imagenet":
            prefix, test, tag = LISTS["imagenet-lt" if name == "imagenet" else name]
            meta = read_json(META / (tag + ".json"))
            mapping = meta["fine_to_coarse"]
            if name == "imagenet":
                self.wnids = meta["label_to_synset"]
            else:
                self.lists = {True: train_list or META / (prefix + "_train.txt.gz"),
                              False: eval_list or META / (prefix + "_" + test + ".txt.gz")}
        elif name == "aircraft":
            self.root, self.variants, mapping = aircraft_data(self.root)
        elif name == "cub":
            if (self.root / "CUB_200_2011").is_dir():
                self.root = self.root / "CUB_200_2011"
            classes = {int(k): v for k, v in fields(self.root / "classes.txt")}
            mapping = reindex([classes[i].split(".")[-1].split("_")[-1].lower()
                               for i in range(1, len(classes) + 1)])
        else:
            raise ValueError(f"Unsupported dataset {name}")
        self.mapping = list(read_json(taxonomy)["fine_to_coarse"] if taxonomy else mapping)
        if (len(self.mapping) != len(mapping) or not self.mapping
                or any(type(f) is not int for f in self.mapping)
                or set(self.mapping) != set(range(len(set(self.mapping))))):
            raise ValueError("Expected one contiguous zero-based family index per fine class")
        self.k = len(self.mapping)
        self.confidence = .70 if name == "cifar10-lt" else .60

    def dataset(self, train, augment=False, manifest=None, counts=None):
        if self.name == "demo":
            generator = torch.Generator().manual_seed(35 if train else 36)
            labels = torch.arange(self.k).repeat_interleave(18 if train else 2)
            images = torch.randn(len(labels), 3, 32, 32, generator=generator)
            source = TensorDataset(images, labels)
            source.targets = labels.tolist()
            return source
        transform = transforms(self.small, augment)
        if self.small:
            kind = datasets.CIFAR10 if self.k == 10 else datasets.CIFAR100
            root = self.root.parent if self.root.name == kind.base_folder else self.root
            source = kind(str(root), train=train, transform=transform, download=False)
            if not train:
                return source
            rows = cifar_rows(source.targets, self.k, self.ir, manifest, counts)
            subset = Subset(source, rows)
            subset.targets = [source.targets[i] for i in rows]
            return subset
        if self.lists[train]:
            return Pictures(self.root, read_list(Path(self.lists[train])), transform)
        if self.name == "imagenet":
            folder = self.root / ("train" if train else "val")
            source = datasets.ImageFolder(folder, transform)
            if set(source.classes) != set(self.wnids):
                raise ValueError("Expected all 1,000 ImageNet synset subdirectories under train/ and val/")
            ids = {key: i for i, key in enumerate(self.wnids)}
            order = [ids[name] for name in source.classes]
            source.samples = [(path, order[c]) for path, c in source.samples]
            source.imgs = source.samples
            source.targets = [c for _, c in source.samples]
            source.classes = self.wnids
            source.class_to_idx = ids
            return source
        if self.name == "cub":
            splits = dict(fields(self.root / "train_test_split.txt"))
            labels = dict(fields(self.root / "image_class_labels.txt"))
            pairs = ((path, int(labels[idx]) - 1) for idx, path in fields(self.root / "images.txt")
                     if int(splits[idx]) == int(train))
        else:
            split = "trainval" if train else "test"
            pairs = ((idx + ".jpg", self.variants[variant])
                     for idx, variant in fields(self.root / f"images_variant_{split}.txt"))
        return Pictures(self.root / "images", pairs, transform)


def smoke_rows(targets, mapping, small):
    by_class = defaultdict(list)
    families = defaultdict(list)
    for i, y in enumerate(targets):
        if len(by_class[y]) < 24:
            by_class[y].append(i)
    for c, f in enumerate(mapping):
        families[f].append(c)
    if small:
        return [i for c in range(len(mapping)) for i in by_class[c]]
    choices = sorted((cs for cs in families.values() if sum(len(by_class[c]) >= 2 for c in cs) >= 2),
                     key=lambda cs: (sum(len(by_class[c]) >= 16 for c in cs) < 2, len(cs)))
    rows = []
    for classes in choices[:3]:
        rich = [c for c in classes if len(by_class[c]) >= 16][:2]
        for c in classes:
            rows.extend(by_class[c][:(16 if c in rich else 2)])
    if not rows:
        raise ValueError("No complete family with at least two eligible classes")
    return rows
