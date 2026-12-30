# ACVD

Python 3.9+. No other project is required.

```bash
pip install -r requirements.txt
python run_acvd.py smoke
python run_acvd.py train --dataset cifar100-lt --ir 100 --data ./data --output outputs/c100 --device cuda
python run_acvd.py eval --data ./data --output outputs/c100 --device cuda
```

`smoke` uses synthetic data unless you add `--dataset`, `--data` and a fresh `--output`.
`train` builds Stage 1 first. To reuse trusted weights, pass `--stage1 FILE` to both train and eval.

Datasets: `cifar100-lt` (IR 100/50/10), `cifar10-lt`, `cifar100`, `imagenet-lt`, `imagenet`, `places-lt`, `inat18`, `aircraft`, `cub`.
Use the extracted dataset root. See [data notes](metadata/README.txt) for layouts.

The CIFAR backbone adapts Yerlan Idelbayev's ResNet implementation via [LDAM-DRW](https://github.com/kaidic/LDAM-DRW/blob/master/models/resnet_cifar.py).
