import hashlib
import pickle
import shutil
from tempfile import NamedTemporaryFile
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
from torch import nn
from torch.nn import functional as F

from .backbones.cifar import AFS_ResNet_s, BasicBlock
from .backbones.large import LargeExperts
from .backbones.legacy import EPIHead, UtilityRouter, get_uncertainty_metrics


class SavedConfig:
    pass


class PortablePickle:
    load = staticmethod(pickle.load)

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            replacements = {("parse_config", "ConfigParser"): SavedConfig,
                            ("pathlib", "PosixPath"): PurePosixPath,
                            ("pathlib", "WindowsPath"): PureWindowsPath}
            if (module, name) in replacements:
                return replacements[module, name]
            return super().find_class(module, name)


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Controller(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.gating_logits = nn.Parameter(torch.zeros(n, 1), requires_grad=False)

    def forward(self):
        return .1 + .8 * self.gating_logits.sigmoid()


class Recognizer(nn.Module):
    def __init__(self, bench, counts, options=None):
        super().__init__()
        args = dict(options or {})
        if args.pop("num_classes", bench.k) != bench.k:
            raise ValueError("Fine head and dataset disagree")
        families = len(set(bench.mapping))
        if args.pop("basic_num_classes", families) not in (0, families):
            raise ValueError("Family head and taxonomy disagree")
        if args.pop("parent_residual_cfg", {}).get("enabled"):
            raise ValueError("Expected a Stage 1 checkpoint, not a Stage 2 residual model")
        self.mode = args.pop("routing_mode", None)
        self.pooling = args.pop("basic_feature_mode", "mean")
        utility = args.pop("utility_routing_cfg", None)
        for key in ("fine_to_coarse", "cls_num_list"):
            args.pop(key, None)
        args.setdefault("num_experts", 3)
        args.setdefault("use_norm", True)
        args["returns_feat"] = True
        experts = args["num_experts"]
        if bench.small:
            self.backbone = AFS_ResNet_s(BasicBlock, [5, 5, 5], num_classes=bench.k, **args)
            dim = args.get("layer3_output_dim") or (48 if args.get("reduce_dimension") else 64)
        else:
            self.backbone = LargeExperts(num_classes=bench.k, **args)
            dim = self.backbone.channels
        if self.mode not in ((None, "fixed", "predicted_soft", "utility") if bench.small
                             else (None, "fixed")) or self.pooling not in ("last", "mean"):
            raise ValueError("Unsupported Stage 1 routing or feature pooling")
        self.controllers = nn.ModuleList(Controller(bench.k) for _ in range(experts))
        self.basic_head = nn.Linear(dim, families)
        self.epi_head = EPIHead(bench.k, dim, cls_num_list=counts)
        self.utility_router = (UtilityRouter(dim, experts, bench.mapping, counts, **utility)
                               if utility is not None else None)
        if self.mode == "utility" and self.utility_router is None:
            raise ValueError("Missing image-only routing configuration")

    def forward(self, images):
        kwargs = {}
        if self.mode == "predicted_soft":
            kwargs["routing_tables"] = torch.stack([c() for c in self.controllers])
        elif self.mode == "utility":
            kwargs.update(utility_router=self.utility_router, use_utility_gate=True)
        output = self.backbone(images, **kwargs)
        features = output["feat"]
        pooled = features.mean(1) if self.pooling == "mean" else features[:, -1]
        return output, self.basic_head(pooled)


def stage1_loss(expert_logits, basic, target, counts, mapping, progress):
    prior = (counts / counts.sum() + 1e-9).log()
    fine = torch.stack([F.cross_entropy(logits + i * prior, target)
                        for i, logits in enumerate(expert_logits.unbind(1))]).mean()
    logits = expert_logits.mean(1)
    index = mapping.expand_as(logits)
    maximum = torch.full_like(basic, -torch.inf).scatter_reduce(
        1, index, logits.detach(), reduce="amax")
    mass = torch.zeros_like(basic).scatter_add(1, index, (logits - maximum.gather(1, index)).exp())
    agg = maximum + mass.log()
    consistency = F.kl_div((agg / 2).log_softmax(1), (basic.detach() / 2).softmax(1),
                           reduction="batchmean")
    a = min(1., max(0., (progress - .30) / .40))
    b = min(1., max(0., (progress - .70) / .30))
    return (fine + (.35 - .20 * a - .10 * b) * F.cross_entropy(basic, mapping[target])
            + (.02 * a + .03 * b) * consistency)


def fit_stage1(bench, args, checkpoint, smoke=False):
    from torch.utils.data import DataLoader

    data = bench.dataset(True, augment=True)
    counts = torch.bincount(torch.tensor(data.targets), minlength=bench.k)
    if len(counts) != bench.k or not counts.all():
        raise ValueError("Training split must cover every category")
    mapping = torch.tensor(bench.mapping, device=args.device)
    counts_list = counts.tolist()
    counts = counts.float().to(args.device)
    model = Recognizer(bench, counts_list).to(args.device).train()
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    epochs = 1 if smoke else args.epochs
    optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=5e-4,
                                nesterov=True)
    for epoch in range(epochs):
        progress = (epoch + 1) / epochs
        lr = .1 * min(1., (epoch + 1) / 5) * .1 ** (int(progress > .8) + int(progress > .9))
        for group in optimizer.param_groups:
            group["lr"] = lr
        for images, target in loader:
            optimizer.zero_grad(set_to_none=True)
            output, basic = model(images.to(args.device))
            loss = stage1_loss(output["logits"], basic, target.to(args.device), counts, mapping, progress)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Stage 1 loss")
            loss.backward()
            optimizer.step()
            if smoke:
                break
        print(f"Stage 1: epoch={epoch+1} last_batch_loss={loss.item():.5f}", flush=True)
    state = dict(format="acvd-1", dataset=bench.name, ir=bench.ir, mapping=bench.mapping,
                 epoch=epochs, smoke=smoke, state_dict=model.state_dict())
    if checkpoint is None:
        return state
    size = sum(v.numel() * v.element_size() for v in state["state_dict"].values())
    if shutil.disk_usage(checkpoint.parent).free < size + 64 * 2**20:
        raise OSError("Not enough storage for Stage 1. Use another --output or smoke --ephemeral.")
    with NamedTemporaryFile(dir=checkpoint.parent, suffix=".part", delete=False) as f:
        temporary = Path(f.name)
        try:
            torch.save(state, f)
        except BaseException:
            f.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(checkpoint)


class Frozen:
    def __init__(self, bench, checkpoint, device, smoke=False):
        data = (checkpoint if isinstance(checkpoint, dict) else
                torch.load(checkpoint, map_location="cpu", pickle_module=PortablePickle,
                           weights_only=False))
        self.bench = bench
        self.device = device
        self.epoch = data["epoch"]
        self.mapping = bench.mapping
        self.confidence = bench.confidence
        self.name = bench.name
        if data.get("format") == "acvd-1":
            if (bench.name, bench.ir) != (data["dataset"], data["ir"]):
                raise ValueError("Checkpoint dataset or imbalance ratio mismatch")
            if data["smoke"] and not smoke:
                raise ValueError("A smoke checkpoint is not a trained Stage 1 model")
            cfg = {"arch": {"args": {}}, "trainer": {"eval_disable_epi_fusion": True}}
        else:
            cfg = data["config"]
            if not isinstance(cfg, dict):
                cfg = cfg._config
            expected = "BCL_ResNet32Model" if bench.small else "BCL_ResNet50Model"
            if cfg["arch"]["type"] != expected:
                raise ValueError(f"This dataset expects {expected}")
        self.trainer = cfg["trainer"]
        if self.trainer.get("basic_lt_cfg", {}).get("prior_alpha", 0):
            raise ValueError("Expected a frozen model with no class-prior offset")
        self.bcl = self.trainer.get("bcl_cfg", {})
        extra = data.get("extra_state", {})
        self.manifest = extra.get("ijcv_split_manifest")
        state = {k.removeprefix("module."): v for k, v in data["state_dict"].items()}
        saved_mapping = data.get("mapping", state.get("utility_router.fine_to_coarse"))
        if saved_mapping is not None and list(saved_mapping) != self.mapping:
            raise ValueError("Checkpoint family assignments disagree with this taxonomy")
        self.counts = state["epi_head.cls_num_list"].long().tolist()
        if len(self.counts) != bench.k:
            raise ValueError("Unexpected class counts for this dataset")
        self.model = Recognizer(bench, self.counts, cfg["arch"]["args"])
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False).to(device)
        self.fuse = (not self.trainer.get("eval_disable_epi_fusion", False)
                     and self.epoch > self.bcl.get("epi_fusion_warmup", 15))
        if self.fuse:
            if extra.get("epi_memory_state") is None:
                raise ValueError("Missing EPI memory required by the frozen fusion rule")
            self.model.epi_head.load_memory_state(extra["epi_memory_state"])
            for k in ("w_feat", "w_ctx", "temp_mem"):
                if k in self.bcl:
                    setattr(self.model.epi_head, k, self.bcl[k])

    @torch.no_grad()
    def __call__(self, images):
        slow, basic = self.model(images.to(self.device))
        logits = slow["output"]
        if self.fuse:
            features = slow["feat"][:, -1]
            ctx = F.normalize(features, dim=1).mean(0)
            fast = self.model.epi_head.predict(features, ctx)
            fast = torch.where(fast <= -1e8, logits, fast)
            _, unc = get_uncertainty_metrics(slow["logits"].transpose(0, 1).softmax(-1))
            alpha = torch.sigmoid(self.bcl.get("fusion_alpha", 5.) *
                                  (unc - self.bcl.get("write_threshold", 0.3)))[:, None]
            alpha = (alpha * self.trainer.get("eval_epi_alpha_scale", 1.)).clamp(0, 1)
            logits = (1 - alpha) * logits + alpha * fast
        maps = self.model.backbone.feat_before_GAP
        pooled = F.adaptive_avg_pool2d(maps.flatten(0, 1), (4, 4))
        grids = pooled.flatten(2).transpose(1, 2).unflatten(0, maps.shape[:2])
        return grids, logits, basic
