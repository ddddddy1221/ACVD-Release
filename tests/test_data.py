import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
import torch

from acvd.datasets import Benchmark, cifar_rows, smoke_rows
from acvd.features import storage
from acvd.recognizer import stage1_loss
from run_acvd import mean_class_accuracy


def aircraft_fixture(root):
    folder = root / "fgvc-aircraft-2013b" / "data"
    images = folder / "images"
    images.mkdir(parents=True)
    names = ["Jet A", "Jet B", "Prop A", "Prop B"]
    (folder / "variants.txt").write_text("\n".join(names), encoding="utf-8")
    for split, count in [("trainval", 3), ("test", 1)]:
        variants, families = [], []
        for y, name in enumerate(names):
            for j in range(count):
                image_id = f"{split}{y}{j}"
                Image.new("RGB", (64, 64), (y * 56, j * 23, 129)).save(images / (image_id + ".jpg"))
                variants.append(f"{image_id} {name}")
                families.append(f"{image_id} Family {y // 2}")
        (folder / f"images_variant_{split}.txt").write_text("\n".join(variants), encoding="utf-8")
        if split == "trainval":
            (folder / "images_family_trainval.txt").write_text("\n".join(families), encoding="utf-8")


class DatasetTest(unittest.TestCase):
    def test_cifar_counts(self):
        labels = [c for c in range(100) for _ in range(500)]
        for ir in (1, 10, 50, 100):
            rows = cifar_rows(labels, 100, ir)
            self.assertEqual(len(set(rows)), len(rows))
            self.assertEqual(sum(labels[i] == 99 for i in rows), 500 // ir)

    def test_real_metadata(self):
        for name, k, m, n in [("imagenet-lt", 1000, 107, 115846), ("places-lt", 365, 16, 62500),
                              ("inat18", 8142, 1120, 437513)]:
            b = Benchmark(name, ".")
            self.assertEqual((b.k, len(set(b.mapping))), (k, m))
            train = b.dataset(True)
            self.assertEqual(len(train), n)
            self.assertEqual(set(train.targets), set(range(k)))
            self.assertEqual(set(b.dataset(False).targets), set(range(k)))
            selected = {train.targets[i] for i in smoke_rows(train.targets, b.mapping, False)}
            active = {b.mapping[c] for c in selected}
            self.assertEqual(selected, {c for c, f in enumerate(b.mapping) if f in active})
        self.assertEqual(len(set(Benchmark("imagenet", ".").wnids)), 1000)

    def test_cub_split_and_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, value in {"classes.txt": "1 001.Red_Gull\n2 002.Blue_Gull",
                                "images.txt": "1 a.jpg\n2 b.jpg",
                                "image_class_labels.txt": "1 2\n2 1",
                                "train_test_split.txt": "1 1\n2 0"}.items():
                (root / path).write_text(value, encoding="utf-8")
            b = Benchmark("cub", root)
            self.assertEqual(b.mapping, [0, 0])
            self.assertEqual(b.dataset(True).targets, [1])
            self.assertEqual(b.dataset(False).targets, [0])
            taxonomy = root / "groups.json"
            taxonomy.write_text('{"fine_to_coarse": [0, 1]}', encoding="utf-8")
            self.assertEqual(Benchmark("cub", root, taxonomy=taxonomy).mapping, [0, 1])

    def test_aircraft(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aircraft_fixture(root)
            b = Benchmark("aircraft", root)
            self.assertEqual(b.mapping, [0, 0, 1, 1])
            self.assertEqual(len(b.dataset(True)), 12)
            self.assertEqual(b.dataset(False)[0][0].shape, (3, 224, 224))
            self.assertEqual(mean_class_accuracy(torch.zeros(3, dtype=torch.long),
                                                 torch.tensor([0, 0, 1]), 2), .5)

    def test_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = (torch.randn(2, 3, 16, 64), torch.randn(2, 10), torch.randn(2, 2))
            mapped = storage(Path(tmp), 4, batch, True)
            for target, source in zip(mapped, batch):
                target[:2].copy_(source)
                torch.testing.assert_close(target[:2], source)
            del target, mapped

    def test_stage1_grad(self):
        logits = torch.randn(3, 3, 4, requires_grad=True)
        basic = torch.randn(3, 2, requires_grad=True)
        loss = stage1_loss(logits, basic, torch.tensor([0, 1, 2]),
                           torch.ones(4), torch.tensor([0, 1, 0, 1]), .9)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all() and torch.isfinite(basic.grad).all())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        aircraft_fixture(root)
        script = Path(__file__).resolve().parents[1] / "run_acvd.py"
        common = ["--data", tmp, "--output", str(root / "run")]
        subprocess.run([sys.executable, str(script), "train", "--dataset", "aircraft",
                        "--epochs", "1", "--updates", "1", *common], check=True, cwd=root)
        subprocess.run([sys.executable, str(script), "eval", *common], check=True, cwd=root)
        results = json.loads((root / "run" / "evaluation.json").read_text())
        assert results["n"] == 4 and results["cached_pairs"] == 2
