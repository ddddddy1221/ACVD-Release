import argparse
import json
from pathlib import Path
import time

import torch

from acvd.episodes import Episodes
from acvd.datasets import Benchmark, NAMES
from acvd.features import training_bank, evaluation_loader
from acvd.inference import predict
from acvd.model import ACVD
from acvd.recognizer import Frozen, file_digest, fit_stage1
from acvd.training import fit_cache, update


def train(args, base, digest):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    smoke = args.mode == "smoke"
    steps = args.updates if args.updates is not None else (2 if smoke else 20000)
    print("Extracting frozen training features...", flush=True)
    bank = training_bank(base, args, smoke)
    episodes = Episodes(bank, base.mapping, args.seed)
    config = dict(channels=bank.grids.size(-1), experts=bank.grids.size(1))
    model = ACVD(**config).to(base.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    meta = dict(stage1_sha256=digest, dataset=base.name, ir=base.bench.ir, stage1_epoch=base.epoch,
                fusion=base.fuse, batch_size=args.batch_size, config=config, seed=args.seed,
                smoke=smoke, training_images=len(bank.labels), lr=args.lr, updates=steps)
    print(json.dumps(meta), flush=True)
    with (output / "updates.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            start = time.monotonic()
            metrics = update(model, optimizer, episodes, base.confidence)
            line = json.dumps(dict(step=step, seconds=time.monotonic() - start, **metrics),
                              allow_nan=False)
            print(line, file=log, flush=True)
            if step <= 5 or step % 100 == 0 or step == steps:
                print(line, flush=True)
    if not args.ephemeral:
        torch.save(dict(meta=meta, state=model.state_dict()), output / "refiner.pt")
    print("Refitting deployment cache from training images...", flush=True)
    cache = fit_cache(model, episodes, base.confidence)
    bundle = dict(meta=meta, state=model.state_dict(), cache=cache)
    if not args.ephemeral:
        torch.save(bundle, output / "acvd.pt")
    print(json.dumps(dict(cached_pairs=len(cache["fits"]),
                          borrowed_fraction=cache["borrowed_fraction"])), flush=True)
    return bundle if args.ephemeral else None


@torch.no_grad()
def evaluate(args, base, digest, bundle):
    meta, cache = bundle["meta"], bundle["cache"]
    if (digest != meta["stage1_sha256"] or base.mapping != cache["mapping"]
            or base.bench.ir != meta["ir"]):
        raise ValueError("Stage 1 or taxonomy mismatch: refit the cache")
    model = ACVD(**meta["config"]).to(base.device)
    model.load_state_dict(bundle["state"], strict=True)
    model.eval()
    opened = adjusted = 0
    max_change = 0.
    predictions, truth = [], []
    loader = evaluation_loader(base, meta["batch_size"], meta["smoke"], args.workers)
    for images, labels in loader:
        grids, logits, basic = base(images)
        probabilities, choices = predict(model, cache, grids, logits, basic)
        torch.testing.assert_close(probabilities.sum(-1), torch.ones_like(probabilities[:, 0]),
                                   atol=1e-10, rtol=0.)
        opened += sum(map(bool, choices))
        original = logits.double().log_softmax(-1).exp()
        change = (probabilities - original).abs()
        adjusted += int((change.amax(1) > 1e-12).sum())
        max_change = max(max_change, change.max().item())
        if meta["smoke"]:
            inside = torch.zeros_like(original, dtype=torch.bool)
            for i, ids in enumerate(choices):
                if ids:
                    inside[i, list(ids)] = True
            torch.testing.assert_close(change[~inside], torch.zeros_like(change[~inside]),
                                       atol=0., rtol=0.)
            torch.testing.assert_close((original * inside).sum(1), (probabilities * inside).sum(1),
                                       atol=1e-10, rtol=0.)
        predictions.append(torch.stack((logits.argmax(1), probabilities.argmax(1))).cpu())
        truth.append(labels)
    target = torch.cat(truth)
    pred = torch.cat(predictions, 1)
    freq = torch.tensor(base.counts)[target]
    masks = {"overall": freq > 0, "many": freq > 100, "medium": (freq >= 20) & (freq <= 100),
             "few": freq < 20}
    report = dict(dataset=base.name, smoke=meta["smoke"], n=len(target), open=opened, adjusted=adjusted,
                  max_probability_change=max_change,
                  changed=int((pred[0] != pred[1]).sum()), cached_pairs=len(cache["fits"]))
    for name, y in zip(("stage1", "acvd"), pred):
        report[name] = {k: float((y[v] == target[v]).double().mean()) if v.any() else None
                        for k, v in masks.items()}
        if base.name == "aircraft":
            report[name]["image_accuracy"] = report[name]["overall"]
            report[name]["overall"] = mean_class_accuracy(y, target, base.bench.k, meta["smoke"])
    if meta["smoke"]:
        print("Smoke subset only; not a benchmark result.")
    print(json.dumps(report, allow_nan=False))
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def mean_class_accuracy(pred, target, classes, smoke=False):
    n = torch.bincount(target, minlength=classes)
    correct = torch.bincount(target[target == pred], minlength=classes)
    if not smoke and (n == 0).any():
        raise ValueError("Aircraft evaluation requires all variants")
    return float((correct[n > 0].double() / n[n > 0]).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "stage1", "train", "eval"))
    parser.add_argument("--dataset", choices=NAMES)
    parser.add_argument("--ir", type=int, choices=(10, 50, 100))
    parser.add_argument("--stage1", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/run"))
    parser.add_argument("--taxonomy", type=Path)
    parser.add_argument("--train-list", type=Path)
    parser.add_argument("--eval-list", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--ephemeral", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if args.ephemeral and args.mode != "smoke":
        parser.error("--ephemeral is only available for smoke")
    bundle = None
    if args.mode == "eval":
        bundle = torch.load(args.output / "acvd.pt", map_location=args.device, weights_only=True)
        meta = bundle["meta"]
        if args.dataset and args.dataset != meta["dataset"]:
            parser.error("Choose the same dataset as the saved ACVD run")
        args.dataset = meta["dataset"]
        args.ir = args.ir or meta["ir"]
    if not args.dataset and args.mode == "smoke":
        args.dataset = "demo"
    if not args.dataset or (args.dataset == "demo" and args.mode not in ("smoke", "eval")):
        parser.error("Use --dataset to select a real benchmark")
    if args.ir not in (None, 1) and args.dataset not in ("cifar100-lt", "cifar10-lt"):
        parser.error("--ir is for long-tailed CIFAR only")
    if (args.train_list or args.eval_list) and (args.dataset.startswith("cifar") or args.dataset == "demo"):
        parser.error("Custom image lists require an image-folder benchmark")
    if args.mode != "eval" and any((args.output / name).exists()
                                   for name in ("acvd.pt", "updates.jsonl", "train_features.bin")):
        parser.error("Run directory already has results. Choose another --output.")
    args.output.mkdir(parents=True, exist_ok=True)
    bench = Benchmark(args.dataset, args.data, args.ir or 100, args.taxonomy,
                      args.train_list, args.eval_list)
    args.batch_size = args.batch_size if args.batch_size is not None else (128 if bench.small else 4)
    args.epochs = args.epochs if args.epochs is not None else (200 if bench.small else 100)
    if min(args.threads, args.batch_size, args.epochs, args.lr) <= 0 or args.workers < 0:
        parser.error("Check threads, batch size, epochs, learning rate and workers")
    if args.updates is not None and (args.updates < 1 or (args.mode == "smoke" and args.updates > 10)):
        parser.error("Use train for more than 10 updates; updates must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    stage1 = args.stage1 or args.output / "stage1.pt"
    if args.mode == "stage1" and (stage1.exists() or args.stage1):
        parser.error("Choose a fresh output directory for Stage 1")
    if args.ephemeral and args.stage1 is None and not stage1.exists():
        stage1 = fit_stage1(bench, args, None, smoke=True)
    elif args.mode == "stage1" or (not args.stage1 and not stage1.exists() and args.mode != "eval"):
        fit_stage1(bench, args, stage1, smoke=args.mode == "smoke")
        if args.mode == "stage1":
            return
    digest = None if isinstance(stage1, dict) else file_digest(stage1)
    smoke = args.mode == "smoke" or (bundle is not None and bundle["meta"]["smoke"])
    base = Frozen(bench, stage1, args.device, smoke)
    del stage1
    if args.mode != "eval":
        bundle = train(args, base, digest)
    if args.mode != "train":
        if bundle is None:
            bundle = torch.load(args.output / "acvd.pt", map_location=args.device, weights_only=True)
        evaluate(args, base, digest, bundle)


if __name__ == "__main__":
    main()
