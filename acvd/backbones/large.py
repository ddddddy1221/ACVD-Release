import torch
from torch import nn
from torchvision.models.resnet import Bottleneck

from .cifar import NormedLinear
from .parts import AttentionBlock, FDRM


def blocks(inputs, width, depth, stride):
    outputs = width * Bottleneck.expansion
    shortcut = nn.Sequential(nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                             nn.BatchNorm2d(outputs))
    return nn.Sequential(Bottleneck(inputs, width, stride, shortcut),
                         *(Bottleneck(outputs, width) for _ in range(depth - 1)))


class LargeExperts(nn.Module):
    def __init__(self, num_classes, num_experts, use_norm=True, share_layer3=True,
                 reduce_dimension=False, layer3_output_dim=None, layer4_output_dim=None,
                 s=30, reduce_first_kernel=False, returns_feat=True):
        super().__init__()
        w3 = layer3_output_dim or (192 if reduce_dimension else 256)
        w4 = layer4_output_dim or (384 if reduce_dimension else 512)
        self.channels = 4 * w4
        self.s = s if use_norm else 1.
        self.share_layer3 = share_layer3
        self.conv1 = (nn.Conv2d(3, 64, 3, 1, 1, bias=False) if reduce_first_kernel
                      else nn.Conv2d(3, 64, 7, 2, 3, bias=False))
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = blocks(64, 64, 3, 1)
        self.layer2 = blocks(256, 128, 4, 2)
        if share_layer3:
            self.layer3 = blocks(512, w3, 6, 2)
        else:
            self.layer3s = nn.ModuleList(blocks(512, w3, 6, 2) for _ in range(num_experts))
        self.shallow_path_layer4s = nn.ModuleList(
            blocks(4 * w3, w4, 3, 2) for _ in range(num_experts))
        self.deep_path_layer4s = nn.ModuleList(nn.ModuleDict({
            "base": blocks(4 * w3, w4, 3, 2),
            "se_head": AttentionBlock(self.channels),
            "fdrm_head": FDRM(self.channels),
        }) for _ in range(num_experts))
        self.confidence_thresholds = nn.ParameterList(
            nn.Parameter(torch.tensor(.7)) for _ in range(num_experts))
        head = NormedLinear if use_norm else nn.Linear
        self.linears = nn.ModuleList(head(self.channels, num_classes) for _ in range(num_experts))

    def forward(self, images):
        x = self.maxpool(self.bn1(self.conv1(images)).relu())
        x = self.layer2(self.layer1(x))
        if self.share_layer3:
            x = self.layer3(x)
        maps, logits = [], []
        for i, branch in enumerate(self.deep_path_layer4s):
            z = x if self.share_layer3 else self.layer3s[i](x)
            deep = branch["base"](z)
            attended = branch["se_head"](deep)
            with torch.no_grad():
                confidence = self.linears[i](attended.mean((2, 3))).softmax(-1).amax(1)
                use_detail = confidence < self.confidence_thresholds[i].sigmoid()
            if use_detail.any():
                attended = attended.clone()
                attended[use_detail] = branch["fdrm_head"](deep[use_detail])[0]
            grid = .5 * (self.shallow_path_layer4s[i](z) + attended)
            maps.append(grid)
            logits.append(self.s * self.linears[i](grid.mean((2, 3))))
        self.feat_before_GAP = torch.stack(maps, 1)
        logits = torch.stack(logits, 1)
        return {"output": logits.mean(1), "feat": self.feat_before_GAP.mean((3, 4)), "logits": logits}
