import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_UTILITY_CONFIG = dict(hidden_dim=64, temperature=0.5, family_penalty=1.0,
                              warmup_epochs=20, ramp_epochs=20, weight_power=0.5,
                              loss_weight=1.0)


class UtilityRouter(nn.Module):
    def __init__(self, feature_dim, num_experts, fine_to_coarse, class_counts, **config):
        super().__init__()
        unknown = set(config) - set(DEFAULT_UTILITY_CONFIG)
        if unknown:
            raise ValueError('Unknown utility options: ' + str(sorted(unknown)))
        self.config = {**DEFAULT_UTILITY_CONFIG, **config}
        mapping = torch.as_tensor(fine_to_coarse, dtype=torch.long)
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        if (mapping.ndim != 1 or mapping.numel() != counts.numel()
                or mapping.numel() == 0 or (counts <= 0).any() or (mapping < 0).any()):
            raise ValueError('Utility routing requires a valid taxonomy and positive training counts.')
        families = int(mapping.max()) + 1
        if not torch.equal(mapping.unique(), torch.arange(families)):
            raise ValueError('Family indices must be contiguous and nonempty.')
        if (self.config['temperature'] <= 0 or self.config['ramp_epochs'] <= 0
                or self.config['warmup_epochs'] < 0 or self.config['family_penalty'] < 0):
            raise ValueError('Invalid routing temperature, schedule or penalty.')
        self.register_buffer('fine_to_coarse', mapping)
        self.register_buffer('membership', F.one_hot(mapping, families).float())
        weights = counts.pow(-self.config['weight_power'])
        weights /= (weights * counts).sum() / counts.sum()
        self.register_buffer('class_weights', weights)
        self.register_buffer('actions', torch.tensor([0.1, 0.5, 0.9]))
        self.register_buffer('activation', torch.tensor(0.0))
        self.heads = nn.ModuleList()
        for _ in range(num_experts):
            head = nn.Sequential(nn.Linear(2 * feature_dim + 2 * families + 4,
                                           self.config['hidden_dim']),
                                 nn.SiLU(), nn.Linear(self.config['hidden_dim'], 4))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            self.heads.append(head)

    def set_epoch(self, epoch):
        value = (epoch - self.config['warmup_epochs']) / self.config['ramp_epochs']
        self.activation.fill_(min(1.0, max(0.0, value)))

    def policy(self, predictions):
        score = predictions.sum(-1) - self.config['family_penalty'] * F.relu(-predictions[..., 0])
        scores = torch.stack((score[..., 0], torch.zeros_like(score[..., 0]), score[..., 1]), -1)
        probabilities = (scores / self.config['temperature']).softmax(-1)
        gate = (probabilities * self.actions).sum(-1, keepdim=True)
        return 0.5 + self.activation * (gate - 0.5)

    def observe(self, expert, shallow, deep, classifier, scale):
        with torch.no_grad():
            shallow = F.adaptive_avg_pool2d(shallow.detach(), 1).flatten(1)
            deep = F.adaptive_avg_pool2d(deep.detach(), 1).flatten(1)
            candidates = ((1 - self.actions[None, :, None]) * shallow[:, None]
                          + self.actions[None, :, None] * deep[:, None])
            logits = classifier(candidates.flatten(0, 1)).reshape(len(shallow), 3, -1) * scale
            probabilities = logits[:, [0, 2]].softmax(-1)
            families = probabilities @ self.membership
            confidence = probabilities.amax(-1)
            entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)
            inputs = torch.cat((F.normalize(shallow, dim=1), F.normalize(deep, dim=1),
                                families.flatten(1), confidence, entropy), dim=1)
        predictions = self.heads[expert](inputs).reshape(-1, 2, 2)
        gate = self.policy(predictions.detach())
        return gate, predictions, logits


def entropy(p, eps=1e-8):
    p = p.clamp_min(eps)
    return -(p * p.log()).sum(dim=-1)


def get_uncertainty_metrics(probs_per_expert):
    aleatoric_uncertainty = entropy(probs_per_expert).mean(dim=0)


    p_bar = probs_per_expert.mean(dim=0)
    total_uncertainty = entropy(p_bar)

    epistemic_uncertainty = (total_uncertainty - aleatoric_uncertainty).clamp_min(0.0)

    return aleatoric_uncertainty, epistemic_uncertainty


class Proto:
    def __init__(self, feat, ctx, unc, step, label):
        self.feat = nn.Parameter(feat.clone(), requires_grad=False)
        self.ctx = nn.Parameter(ctx.clone(), requires_grad=False)
        self.strength = 1
        self.unc_ema = unc
        self.last_seen = step
        self.label = label


class EPIHead(nn.Module):
    def __init__(self, num_classes, feature_dim,
                 w_feat=0.7, w_ctx=0.3, temp_mem=2.0,
                 tentative_capacity=8, promotion_window=200, promotion_sim_thresh=0.85,
                 ema_alpha=0.2, max_prototypes_per_class=10,cls_num_list=None):
        super().__init__()
        if cls_num_list is not None:
            self.register_buffer('cls_num_list', torch.tensor(cls_num_list).float())
        self.num_classes = num_classes
        self.feature_dim = feature_dim

        self.w_feat = w_feat
        self.w_ctx = w_ctx
        self.temp_mem = temp_mem
        self.tentative_capacity = tentative_capacity
        self.promotion_window = promotion_window
        self.promotion_sim_thresh = promotion_sim_thresh
        self.ema_alpha = ema_alpha
        self.max_prototypes_per_class = max_prototypes_per_class

        self.prototypes = nn.ModuleList([nn.Module() for _ in range(num_classes)])
        for i in range(num_classes):
            self.prototypes[i].param_list = nn.ParameterList()

        self.tentative_buffer = [[] for _ in range(num_classes)]
        self.register_buffer('global_step', torch.tensor(0, dtype=torch.long))

    def _state_device(self):
        return self.global_step.device

    def predict(self, features, ctx):
        features_normalized = F.normalize(features, p=2, dim=1)
        ctx_normalized = F.normalize(ctx, p=2, dim=0)
        batch_size = features.size(0)
        all_logits = torch.full((batch_size, self.num_classes), -1e9, device=features.device)

        for label, class_module in enumerate(self.prototypes):
            class_prototypes = class_module.param_list
            if not class_prototypes:
                continue

            proto_feats = torch.stack([p.feat for p in class_prototypes])
            proto_ctxs = torch.stack([p.ctx for p in class_prototypes])

            sim_feat = features_normalized @ proto_feats.t()
            sim_ctx = torch.full_like(sim_feat, (ctx_normalized @ proto_ctxs.t()).mean())

            sims = self.w_feat * sim_feat + self.w_ctx * sim_ctx

            class_logits, _ = torch.max(sims, dim=1)
            all_logits[:, label] = class_logits

        return all_logits * self.temp_mem

    @torch.no_grad()
    def load_memory_state(self, memory_state):
        if memory_state is None:
            return

        self.reset_memory()
        device = self._state_device()

        for label, class_state in enumerate(memory_state.get('prototypes', [])):
            for proto_state in class_state:
                proto = Proto(
                    proto_state['feat'].to(device),
                    proto_state['ctx'].to(device),
                    float(proto_state.get('unc_ema', 0.0)),
                    int(proto_state.get('last_seen', 0)),
                    int(proto_state.get('label', label)),
                )
                proto.strength = int(proto_state.get('strength', 1))
                proto.last_seen = int(proto_state.get('last_seen', 0))
                proto.label = int(proto_state.get('label', label))
                self.prototypes[label].param_list.append(proto)

        for label, class_buffer in enumerate(memory_state.get('tentative_buffer', [])):
            restored_buffer = []
            for item in class_buffer:
                restored_buffer.append((
                    item['feat'].to(device),
                    item['ctx'].to(device),
                    float(item.get('unc', 0.0)),
                    int(item.get('step', 0)),
                ))
            self.tentative_buffer[label] = restored_buffer

        self.global_step.fill_(int(memory_state.get('global_step', 0)))

    @torch.no_grad()
    def reset_memory(self):
        self.prototypes = nn.ModuleList([nn.Module() for _ in range(self.num_classes)])
        for i in range(self.num_classes):
            self.prototypes[i].param_list = nn.ParameterList()
        self.tentative_buffer = [[] for _ in range(self.num_classes)]
        self.global_step.zero_()
