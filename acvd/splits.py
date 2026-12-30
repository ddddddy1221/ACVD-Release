import hashlib
import json

import numpy as np


_CIFAR100_FINE_TO_COARSE = [
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
    3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
    0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
    16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
    2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
    18, 1, 2, 15, 6, 0, 17, 8, 14, 13
]
_CIFAR10_FINE_TO_COARSE = [
    0, 0, 1, 1, 1, 1, 1, 1, 0, 0
]


def make_manifest(targets, dataset, ir=100, seed=1, tune_per_class=50, cal_per_class=50):
    targets = np.asarray(targets)
    k = 100 if dataset == "cifar100" else 10
    if dataset not in ("cifar100", "cifar10") or ir < 1:
        raise ValueError("Unsupported dataset or imbalance ratio.")
    if min(tune_per_class, cal_per_class) < 1:
        raise ValueError("Both holdout partitions must be nonempty.")
    rng = np.random.default_rng(seed)
    out = {"dataset": dataset, "ir": ir, "seed": seed, "train": [], "tune": [], "cal": [],
           "train_counts": [], "tune_per_class": tune_per_class, "cal_per_class": cal_per_class,
           "protocol": "train-derived-balanced-holdouts-v1"}
    source_counts = np.bincount(targets, minlength=k)
    if len(source_counts) != k or len(set(source_counts)) != 1:
        raise ValueError("Expected the original balanced CIFAR training split.")
    maximum = int(source_counts.min()) - tune_per_class - cal_per_class
    if maximum / ir < 1:
        raise ValueError("Holdouts/IR would leave an empty fine class.")
    for y in range(k):
        indices = rng.permutation(np.flatnonzero(targets == y))
        a, b = tune_per_class, tune_per_class + cal_per_class
        count = max(1, int(maximum * (1 / ir) ** (y / (k - 1))))
        out["tune"].extend(indices[:a].tolist())
        out["cal"].extend(indices[a:b].tolist())
        out["train"].extend(indices[b:b + count].tolist())
        out["train_counts"].append(count)
    out["labels_sha256"] = hashlib.sha256(targets.astype("<i8").tobytes()).hexdigest()
    out["sha256"] = manifest_hash(out)
    return out


def manifest_hash(manifest):
    payload = {k: v for k, v in manifest.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def validate_manifest(manifest, targets):
    if manifest["sha256"] != manifest_hash(manifest):
        raise ValueError("Split manifest checksum mismatch.")
    expected = make_manifest(targets, manifest["dataset"], manifest["ir"], manifest["seed"],
                             manifest["tune_per_class"], manifest["cal_per_class"])
    if expected != manifest:
        raise ValueError("Manifest does not match this CIFAR training dataset/protocol.")


def legacy_manifest(targets, sampling_seed=0, ir=100):
    targets = np.asarray(targets, dtype=np.int64)
    counts = np.bincount(targets, minlength=100)
    if counts.shape != (100,) or not np.all(counts == 500) or ir != 100:
        raise ValueError('This reconstruction requires the original balanced CIFAR100 pool and IR100.')
    rng = np.random.RandomState(sampling_seed)
    result = {'dataset': 'cifar100', 'ir': ir, 'sampling_seed': sampling_seed,
              'protocol': 'legacy-randomstate-classwise-sampling-fixed-terminal',
              'train': [], 'train_counts': [], 'calibration_eligible': False,
              'labels_sha256': hashlib.sha256(targets.astype('<i8').tobytes()).hexdigest()}
    for label in range(100):
        indices = np.flatnonzero(targets == label)
        rng.shuffle(indices)
        count = int(500 * (1 / ir) ** (label / 99.0))
        result['train'].extend(indices[:count].tolist())
        result['train_counts'].append(count)
    result['sha256'] = manifest_hash(result)
    return result
