import math
import shutil

import torch
from torch.utils.data import DataLoader, Subset

from .datasets import smoke_rows
from .episodes import Bank


def storage(output, rows, batch, on_disk):
    shapes = [(rows, *x.shape[1:]) for x in batch]
    sizes = [math.prod(shape) for shape in shapes]
    if not on_disk:
        return [torch.empty(shape) for shape in shapes]
    required = sum(sizes) * 4
    if shutil.disk_usage(output).free < required + 2**30:
        raise OSError(f"Feature bank requires {required/2**30:.1f} GiB on {output}")
    path = output / "train_features.bin"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    print(f"Disk-backed training features: {required/2**30:.2f} GiB", flush=True)
    flat = torch.from_file(str(path), shared=True, size=sum(sizes), dtype=torch.float32)
    return [x.view(shape) for x, shape in zip(flat.split(sizes), shapes)]


@torch.no_grad()
def training_bank(base, args, smoke):
    bench = base.bench
    data = bench.dataset(True, manifest=base.manifest, counts=base.counts)
    counts = torch.bincount(torch.tensor(data.targets), minlength=bench.k).tolist()
    if counts != base.counts:
        raise ValueError("Training split differs from Stage 1 class counts")
    if smoke:
        data = Subset(data, smoke_rows(data.targets, bench.mapping, bench.small))
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers)
    labels = torch.empty(len(data), dtype=torch.long)
    start = 0
    for images, targets in loader:
        batch = base(images)
        if not all(torch.isfinite(x).all() for x in batch):
            raise FloatingPointError("Nonfinite frozen features or logits")
        if start == 0:
            parts = storage(args.output, len(data), batch, not smoke and not bench.small)
        end = start + len(images)
        for part, x in zip(parts, batch):
            part[start:end].copy_(x)
        labels[start:end] = targets
        start = end
    return Bank(*parts, labels, partial=smoke and not bench.small)


def evaluation_loader(base, batch_size, smoke, workers):
    source = base.bench.dataset(False)
    if smoke:
        size = 128 if base.bench.small else 16
        source = Subset(source, range(min(size, len(source))))
    return DataLoader(source, batch_size=batch_size, num_workers=workers)
