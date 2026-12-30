import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureDecomposer(nn.Module):
    def __init__(self, in_channels, num_primitives=8, reduction=4):
        super().__init__()
        self.num_primitives = num_primitives

        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels * num_primitives)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        b, c, _, _ = x.shape

        pooled_features = self.pool(x).view(b, c)

        primitive_scores = self.shared_mlp(pooled_features)

        primitive_weights = primitive_scores.view(b, self.num_primitives, c, 1, 1)
        primitive_weights = F.softmax(primitive_weights, dim=1)

        x_expanded = x.unsqueeze(1)
        decomposed_features = x_expanded * primitive_weights

        return decomposed_features


class DynamicRouter(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.router_conv = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, decomposed_features):
        recomposed_feature = decomposed_features.sum(dim=1)

        routing_mask = self.router_conv(recomposed_feature)
        routing_mask = torch.sigmoid(routing_mask)

        final_recomposed_feature = recomposed_feature * routing_mask

        scalar_gate = routing_mask.mean(dim=[1, 2, 3])

        return final_recomposed_feature, scalar_gate


class FDRM(nn.Module):

    def __init__(self, in_channels, num_primitives=8, reduction=4):
        super().__init__()
        self.decomposer = FeatureDecomposer(in_channels, num_primitives, reduction)
        self.router = DynamicRouter(in_channels)

    def forward(self, x):
        decomposed_features = self.decomposer(x)
        recomposed_feature, gate = self.router(decomposed_features)

        return recomposed_feature, gate


class AttentionBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
