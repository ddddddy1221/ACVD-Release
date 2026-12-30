import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.nn import Parameter

from .parts import AttentionBlock, FDRM

def _weights_init(m):
    classname = m.__class__.__name__
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)

class NormedLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super(NormedLinear, self).__init__()
        self.weight = Parameter(torch.Tensor(in_features, out_features))
        self.weight.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)

    def forward(self, x):
        out = F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))
        return out

class LambdaLayer(nn.Module):

    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == 'A':
                self.planes = planes
                self.in_planes = in_planes
                self.shortcut = LambdaLayer(lambda x:
                                            F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, (planes - in_planes) // 2, (planes - in_planes) // 2), "constant", 0))

            elif option == 'B':
                self.shortcut = nn.Sequential(
                     nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                     nn.BatchNorm2d(self.expansion * planes)
                )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet_s(nn.Module):

    def __init__(self, block, num_blocks, num_experts, num_classes=10, reduce_dimension=False, layer2_output_dim=None, layer3_output_dim=None, share_layer2=False, share_layer3=False, use_norm=False, returns_feat=True, use_experts=None, s=30, **kwargs):
        super(ResNet_s, self).__init__()

        self.in_planes = 16
        self.num_experts = num_experts
        self.share_layer2 = share_layer2
        self.share_layer3 = share_layer3
        assert (not share_layer3) or (share_layer2 and share_layer3), "if layer 3 is shared, layer 2 must be shared too."

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.in_planes = self.next_in_planes

        if layer2_output_dim is None:
            if reduce_dimension:
                layer2_output_dim = 24
            else:
                layer2_output_dim = 32

        if layer3_output_dim is None:
            if reduce_dimension:
                layer3_output_dim = 48
            else:
                layer3_output_dim = 64

        if share_layer2:
            self.layer2s = nn.ModuleList([self._make_layer(block, layer2_output_dim, num_blocks[1], stride=2)] * num_experts)
        else:
            self.layer2s = nn.ModuleList([self._make_layer(block, layer2_output_dim, num_blocks[1], stride=2) for _ in range(num_experts)])

        self.in_planes = self.next_in_planes

        if share_layer3:
            self.layer3s = nn.ModuleList([self._make_layer(block, layer3_output_dim, num_blocks[2], stride=2)] * num_experts)
        else:
            self.layer3s = nn.ModuleList([self._make_layer(block, layer3_output_dim, num_blocks[2], stride=2) for _ in range(num_experts)])

        self.in_planes = self.next_in_planes

        if use_norm:
            self.linears = nn.ModuleList([NormedLinear(layer3_output_dim, num_classes) for _ in range(num_experts)])
        else:
            self.linears = nn.ModuleList([nn.Linear(layer3_output_dim, num_classes) for _ in range(num_experts)])
            s = 1

        self.s = s
        self.returns_feat = returns_feat
        self.apply(_weights_init)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        self.next_in_planes = self.in_planes
        for stride in strides:
            layers.append(block(self.next_in_planes, planes, stride))
            self.next_in_planes = planes * block.expansion

        return nn.Sequential(*layers)


class AFS_ResNet_s(ResNet_s):
    def __init__(self, block, num_blocks, num_experts, **kwargs):
        super().__init__(block, num_blocks, num_experts, **kwargs)

        self.shallow_path_layer3s = self.layer3s

        layer2_output_dim = kwargs.get('layer2_output_dim', 32)
        if kwargs.get('reduce_dimension', False):
            layer2_output_dim = kwargs.get('layer2_output_dim', 24)

        in_planes_for_layer3 = layer2_output_dim * block.expansion

        layer3_output_dim = kwargs.get('layer3_output_dim', 64)
        if kwargs.get('reduce_dimension', False):
            layer3_output_dim = kwargs.get('layer3_output_dim', 48)

        deep_paths = []
        for _ in range(num_experts):
            self.in_planes = in_planes_for_layer3
            deeper_layer3_base = nn.Sequential(
                self._make_layer(block, layer3_output_dim, num_blocks[2], stride=2),
                block(self.next_in_planes, layer3_output_dim)
            )
            se_head = AttentionBlock(layer3_output_dim * block.expansion)
            fdrm_head = FDRM(layer3_output_dim * block.expansion, num_primitives=8)
            deep_paths.append(nn.ModuleDict({
                'base': deeper_layer3_base,
                'se_head': se_head,
                'fdrm_head': fdrm_head
            }))
        self.deep_path_layer3s = nn.ModuleList(deep_paths)


        self.confidence_thresholds = nn.ParameterList(
            [nn.Parameter(torch.tensor(0.7)) for _ in range(num_experts)]
        )

        self.in_planes = self.next_in_planes
        del self.layer3s

    def _separate_part(self, x, ind, gate_external, routing_table=None,
                       utility_router=None, use_utility_gate=False):
        out_layer2 = self.layer2s[ind](x)
        shallow_out = self.shallow_path_layer3s[ind](out_layer2)
        deep_base_out = self.deep_path_layer3s[ind]['base'](out_layer2)

        se_feature = self.deep_path_layer3s[ind]['se_head'](deep_base_out)


        with torch.no_grad():
            se_pooled = F.avg_pool2d(se_feature.detach(), se_feature.size()[3])
            se_flattened = se_pooled.view(se_pooled.size(0), -1)
            se_logits = self.linears[ind](se_flattened)

            confidence = se_logits.softmax(dim=1).max(dim=1)[0]

            threshold = torch.sigmoid(self.confidence_thresholds[ind])
            needs_fdrm_mask = (confidence < threshold)

        deep_out_final = se_feature

        if needs_fdrm_mask.any():
            fdrm_input = deep_base_out[needs_fdrm_mask]
            recomposed_feature, _ = self.deep_path_layer3s[ind]['fdrm_head'](fdrm_input)

            deep_out_final = deep_out_final.clone()
            deep_out_final[needs_fdrm_mask] = recomposed_feature


        if routing_table is not None:
            with torch.no_grad():
                probe = (shallow_out.detach() + deep_out_final.detach()) * 0.5
                probe = F.adaptive_avg_pool2d(probe, 1).flatten(1)
                posterior = (self.linears[ind](probe) * self.s).softmax(dim=1)
            gate_external = posterior @ routing_table
        if utility_router is not None:
            utility_gate, predictions, candidate_logits = utility_router.observe(
                ind, shallow_out, deep_out_final, self.linears[ind], self.s)
            self.utility_predictions.append(predictions)
            self.utility_action_logits.append(candidate_logits)
            if use_utility_gate:
                gate_external = utility_gate
        self.routing_gates.append(gate_external.detach())
        final_gate = gate_external.view(-1, 1, 1, 1)
        final_out_feat = (1 - final_gate) * shallow_out + final_gate * deep_out_final

        self.feat_before_GAP.append(final_out_feat)
        out_pooled = F.avg_pool2d(final_out_feat, final_out_feat.size()[3])
        out_flattened = out_pooled.view(out_pooled.size(0), -1)
        self.feat.append(out_flattened)
        out_logits = self.linears[ind](out_flattened) * self.s

        return out_logits


    def forward(self, x, gates_per_expert=None, feats=None, routing_tables=None,
                utility_router=None, use_utility_gate=False):
        if routing_tables is not None and gates_per_expert is not None:
            raise ValueError('Predicted routing cannot be combined with external per-sample gates.')
        if feats is not None:
            outs = []
            for ind in range(self.num_experts):
                logits = self.linears[ind](feats) * self.s
                outs.append(logits)
            final_out = torch.stack(outs, dim=1).mean(dim=1)
            return {'output': final_out, 'logits': torch.stack(outs, dim=1)}

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)

        outs = []
        self.feat = []
        self.logits = outs
        self.feat_before_GAP = []
        self.routing_gates = []
        self.utility_predictions = []
        self.utility_action_logits = []

        for ind in range(self.num_experts):
            batch_gates = gates_per_expert[ind] if gates_per_expert is not None else torch.full((x.size(0), 1), 0.5,
                                                                                                device=x.device)
            table = None if routing_tables is None else routing_tables[ind]
            outs.append(self._separate_part(out, ind, batch_gates, table,
                                            utility_router, use_utility_gate))

        self.feat = torch.stack(self.feat, dim=1)
        self.feat_before_GAP = torch.stack(self.feat_before_GAP, dim=1)
        final_out = torch.stack(outs, dim=1).mean(dim=1)

        if self.returns_feat:
            result = {"output": final_out, "feat": self.feat, "logits": torch.stack(outs, dim=1),
                      "routing_gates": torch.stack(self.routing_gates, dim=1)}
            if utility_router is not None:
                result['utility_predictions'] = torch.stack(self.utility_predictions, dim=1)
                result['utility_action_logits'] = torch.stack(self.utility_action_logits, dim=1)
            return result
        else:
            return final_out
