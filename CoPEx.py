"""CoPEx model implementations with personalized exploration and score fusion.

Backbones are supplied by RecBole. The shared layers, complementary gating,
loss functions, and inference computation are preserved from the full release.
Experiment runners and evaluation utilities are intentionally kept outside this
minimal publication. Personalized inference weighting defaults to enabled.
Use get_paper_config(dataset, backbone) before constructing the RecBole Config
to apply the experiment settings reported in Section 5.1 of the paper.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from recbole.model.sequential_recommender import BERT4Rec, SASRec


# Settings explicitly reported in Section 5.1. Other framework defaults below
# are implementation choices and are not claimed to be specified in the paper.
PAPER_COMMON_CONFIG = {
    "learner": "adam",
    "learning_rate": 1e-3,
    "train_batch_size": 256,
    "hidden_size": 64,
    "n_layers": 2,
    "n_heads": 2,
    "topk": [20],
    "valid_metric": "Recall@20",
    "valid_metric_bigger": True,
    "wt_mode": "entropy",
    "inference_use_wu": True,
}

_PAPER_PARAMETER_NAMES = (
    "lambda_acc_calibration",
    "entropy_center",
    "entropy_temperature",
    "target_uniform_mix",
    "training_final_div_weight",
    "inference_final_div_weight",
)

# Tuple order: calibration, h_0, T_h, rho, training lambda_f, inference lambda_f.
PAPER_MODEL_SETTINGS = {
    "movie_shared_811": {
        "SASRec": (2.0, 0.30, 0.15, 0.35, 0.25, 0.25),
        "BERT4Rec": (2.0, 0.55, 0.15, 0.35, 0.25, 0.25),
    },
    "anime_d3rec_811": {
        "SASRec": (1.5, 0.65, 0.15, 0.35, 0.25, 0.01),
        "BERT4Rec": (1.5, 0.45, 0.30, 0.25, 0.25, 0.05),
    },
    "game_d3rec_c20_811": {
        "SASRec": (4.0, 0.20, 0.20, 0.40, 0.40, 0.10),
        "BERT4Rec": (4.0, 0.40, 0.40, 0.25, 0.40, 0.10),
    },
}

_PAPER_DATASET_ALIASES = {
    "movie_shared_811": "movie_shared_811",
    "ml-1m": "movie_shared_811",
    "anime_d3rec_811": "anime_d3rec_811",
    "anime": "anime_d3rec_811",
    "game_d3rec_c20_811": "game_d3rec_c20_811",
    "steam game": "game_d3rec_c20_811",
    "steam": "game_d3rec_c20_811",
}


def get_paper_config(dataset, backbone):
    """Return an independent RecBole configuration for a reported experiment.

    ``final_div_weight`` starts at the training value, including checkpoint
    validation. The reported inference value is stored separately and must be
    applied explicitly after loading the selected checkpoint. This function
    supplies settings only; it does not train, select, or evaluate a model.
    """
    dataset_key = _PAPER_DATASET_ALIASES.get(str(dataset).strip().lower())
    backbone_key = {"sasrec": "SASRec", "bert4rec": "BERT4Rec"}.get(
        str(backbone).strip().lower()
    )
    if dataset_key is None:
        raise ValueError("Paper settings are available for ML-1M, Anime, and Steam Game only.")
    if backbone_key is None:
        raise ValueError("backbone must be SASRec or BERT4Rec.")
    config = copy.deepcopy(PAPER_COMMON_CONFIG)
    config.update(zip(_PAPER_PARAMETER_NAMES, PAPER_MODEL_SETTINGS[dataset_key][backbone_key]))
    config["dataset"] = dataset_key
    config["MAX_ITEM_LIST_LENGTH"] = 100 if dataset_key == "anime_d3rec_811" else 200
    config["final_div_weight"] = config["training_final_div_weight"]
    return config


def gather_indexes_manual(output, gather_index):
    """Manual gather to avoid shape issues."""
    if output.dim() == 2:
        return output
    gather_index = gather_index.to(output.device)
    gather_index = gather_index.view(-1, 1, 1).expand(-1, -1, output.shape[-1])
    return output.gather(dim=1, index=gather_index).squeeze(1)


class CoPExTransferMixin:
    def init_transfer_framework(self, config, dataset, representation_size):
        self.dataset = dataset
        self.framework_hidden_size = int(representation_size)
        # Fill omitted framework-specific settings for the published datasets.
        # Explicit caller settings remain valid for ablations. Backbone/trainer
        # settings must be supplied via get_paper_config before construction.
        dataset_name = config["dataset"] if "dataset" in config else getattr(dataset, "dataset_name", "")
        dataset_key = _PAPER_DATASET_ALIASES.get(str(dataset_name).strip().lower())
        backbone = "SASRec" if isinstance(self, SASRec) else "BERT4Rec"
        paper_defaults = get_paper_config(dataset_key, backbone) if dataset_key else {}
        self.tau_kl = float(config["tau_kl"] if "tau_kl" in config else 1.0)
        self.div_rank_tau = float(config["div_rank_tau"] if "div_rank_tau" in config else 1.0)
        self.dispersion_weight = float(
            config["dispersion_weight"] if "dispersion_weight" in config else 0.5
        )
        self.lambda_acc_calibration = float(
            config["lambda_acc_calibration"] if "lambda_acc_calibration" in config
            else paper_defaults.get("lambda_acc_calibration", 0.2)
        )
        self.lambda_diversity = float(
            config["lambda_diversity"] if "lambda_diversity" in config else 1.0
        )
        self.lambda_aux_cat = float(
            config["lambda_aux_cat"] if "lambda_aux_cat" in config else 0.5
        )
        self.lambda_ortho = float(config["lambda_ortho"] if "lambda_ortho" in config else 1.0)
        self.loss_log_interval = max(
            0, int(config["loss_log_interval"] if "loss_log_interval" in config else 20)
        )
        self._loss_log_count = 0
        self._loss_log_sums = {}
        self.div_topk = int(config["div_topk"] if "div_topk" in config else 10)
        self.div_window = int(config["div_window"] if "div_window" in config else 10)
        self.semantic_mask_enabled = bool(
            config["semantic_mask_enabled"] if "semantic_mask_enabled" in config else True
        )
        self.semantic_mask_mode = str(
            config["semantic_mask_mode"] if "semantic_mask_mode" in config else "soft"
        ).lower()
        self.intent_window = max(
            1, int(config["intent_window"] if "intent_window" in config else 5)
        )
        self.sim_threshold = float(
            config["sim_threshold"] if "sim_threshold" in config else 0.55
        )
        self.mask_temperature = float(
            config["mask_temperature"] if "mask_temperature" in config else 0.10
        )
        self.semantic_min_keep = max(
            0, int(config["semantic_min_keep"] if "semantic_min_keep" in config else 3)
        )
        self.div_mask_strength = float(
            config["div_mask_strength"] if "div_mask_strength" in config else 1.0
        )
        self.wt_mode = str(config["wt_mode"] if "wt_mode" in config else "entropy").lower()
        self.entropy_center = float(
            config["entropy_center"] if "entropy_center" in config
            else paper_defaults.get("entropy_center", 0.45)
        )
        self.entropy_temperature = float(
            config["entropy_temperature"] if "entropy_temperature" in config
            else paper_defaults.get("entropy_temperature", 0.15)
        )
        self.ablation_w_mode = str(
            config["ablation_w_mode"] if "ablation_w_mode" in config else "dynamic"
        ).lower()
        self.ablation_fixed_w = float(
            config["ablation_fixed_w"] if "ablation_fixed_w" in config else 0.5
        )
        if self.ablation_w_mode not in {"dynamic", "fixed", "zero"}:
            raise ValueError(
                "ablation_w_mode must be one of: dynamic, fixed, zero"
            )
        self.target_uniform_mix = float(
            config["target_uniform_mix"] if "target_uniform_mix" in config
            else paper_defaults.get("target_uniform_mix", 0.35)
        )
        self.final_div_weight = float(
            config["final_div_weight"] if "final_div_weight" in config
            else paper_defaults.get("final_div_weight", 0.25)
        )
        self.inference_use_wu = bool(
            config["inference_use_wu"] if "inference_use_wu" in config else True
        )
        self.candidate_union_topk = int(
            config["candidate_union_topk"] if "candidate_union_topk" in config else 20
        )

        self.cat_field = None
        for field in dataset.field2type:
            if "class" in field or "category" in field or "genre" in field:
                self.cat_field = field
                break
        self.num_categories = dataset.num(self.cat_field) if self.cat_field else 0

        self.framework_ce_loss = nn.CrossEntropyLoss()
        self.framework_ce_loss_none = nn.CrossEntropyLoss(reduction="none")

        self.accuracy_head = nn.Sequential(
            nn.Linear(self.framework_hidden_size, self.framework_hidden_size),
            nn.LayerNorm(self.framework_hidden_size),
            nn.GELU(),
            nn.Linear(self.framework_hidden_size, self.framework_hidden_size),
        )
        self.diversity_head = nn.Sequential(
            nn.Linear(self.framework_hidden_size, self.framework_hidden_size),
            nn.LayerNorm(self.framework_hidden_size),
            nn.GELU(),
            nn.Linear(self.framework_hidden_size, self.framework_hidden_size),
        )
        self._init_framework_module(self.accuracy_head)
        self._init_framework_module(self.diversity_head)

        self.category_predictor = None
        if self.cat_field and self.num_categories > 0:
            self.category_predictor = nn.Linear(self.framework_hidden_size, self.num_categories)
            self._init_framework_module(self.category_predictor)

            all_item_cats = dataset.get_item_feature()[self.cat_field].cpu()
            item2cat_matrix = torch.zeros(self.n_items, self.num_categories + 1)
            if all_item_cats.dim() == 2:
                for idx in range(min(self.n_items, len(all_item_cats))):
                    cats = all_item_cats[idx]
                    valid_cats = cats[cats != 0].long()
                    item2cat_matrix[idx, valid_cats] = 1.0
                    if len(valid_cats) > 0:
                        item2cat_matrix[idx, valid_cats] /= len(valid_cats)
            else:
                for idx in range(min(self.n_items, len(all_item_cats))):
                    cat_id = all_item_cats[idx].long()
                    if cat_id != 0:
                        item2cat_matrix[idx, cat_id] = 1.0
            self.register_buffer("i2c_map", item2cat_matrix)

    def _init_framework_module(self, module):
        for child in module.modules():
            if isinstance(child, (nn.Linear, nn.Embedding)):
                child.weight.data.normal_(mean=0.0, std=0.02)
                if isinstance(child, nn.Linear) and child.bias is not None:
                    child.bias.data.zero_()
            elif isinstance(child, nn.LayerNorm):
                child.bias.data.zero_()
                child.weight.data.fill_(1.0)

    def compute_recent_intent_embedding(self, item_seq, item_seq_len):
        seq_len = item_seq.size(1)
        device = item_seq.device
        safe_item_seq = item_seq.clamp(min=0, max=self.item_embedding.num_embeddings - 1)
        item_emb = self.item_embedding(safe_item_seq).detach()
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        valid_pos_mask = positions < item_seq_len.unsqueeze(1)
        valid_item_mask = valid_pos_mask & (item_seq > 0)
        if hasattr(self, "mask_token"):
            valid_item_mask = valid_item_mask & (item_seq != self.mask_token)

        recent_start = torch.clamp(item_seq_len - self.intent_window, min=0).unsqueeze(1)
        recent_mask = valid_item_mask & (positions >= recent_start)
        recent_weights = recent_mask.float()
        fallback_weights = valid_item_mask.float()
        has_recent = recent_weights.sum(dim=1, keepdim=True) > 0
        effective_weights = torch.where(has_recent, recent_weights, fallback_weights)
        denom = effective_weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        recent_emb = (item_emb * effective_weights.unsqueeze(-1)).sum(dim=1) / denom
        return item_emb, recent_emb, valid_item_mask

    def enforce_min_keep_weights(self, weights, ranking_scores, valid_pos_mask, prefer_high):
        if self.semantic_min_keep <= 0:
            return weights

        weights = weights.clone()
        batch_size = weights.size(0)
        for idx in range(batch_size):
            valid_count = int(valid_pos_mask[idx].sum().item())
            if valid_count <= 0:
                continue

            keep_count = min(self.semantic_min_keep, valid_count)
            scores = ranking_scores[idx].masked_fill(
                ~valid_pos_mask[idx],
                float("-inf") if prefer_high else float("inf"),
            )
            selected = torch.topk(scores, keep_count, largest=prefer_high).indices
            weights[idx, selected] = 1.0
        return weights

    def compute_semantic_branch_weights(self, item_seq, item_seq_len):
        if not self.semantic_mask_enabled:
            return None, None, None

        item_emb, recent_emb, valid_pos_mask = self.compute_recent_intent_embedding(item_seq, item_seq_len)
        item_emb = F.normalize(item_emb, dim=-1, eps=1e-8)
        recent_emb = F.normalize(recent_emb, dim=-1, eps=1e-8).unsqueeze(1)
        sim_scores = torch.sum(item_emb * recent_emb, dim=-1)
        sim_scores = sim_scores.masked_fill(~valid_pos_mask, 0.0)

        if self.semantic_mask_mode == "hard":
            acc_weights = (sim_scores >= self.sim_threshold).float()
            div_weights = (sim_scores < self.sim_threshold).float()
        else:
            temperature = max(self.mask_temperature, 1e-6)
            scaled_scores = (sim_scores - self.sim_threshold) / temperature
            acc_weights = torch.sigmoid(scaled_scores)
            div_weights = 1.0 - acc_weights

        acc_weights = acc_weights * valid_pos_mask.float()
        div_weights = div_weights * valid_pos_mask.float()
        acc_weights = self.enforce_min_keep_weights(acc_weights, sim_scores, valid_pos_mask, prefer_high=True)
        div_weights = self.enforce_min_keep_weights(div_weights, sim_scores, valid_pos_mask, prefer_high=False)
        return acc_weights, div_weights, sim_scores

    def apply_branch_scaling(self, item_seq, item_emb, position_weights, branch_strength):
        if position_weights is None:
            return item_emb

        branch_strength = float(max(0.0, min(1.0, branch_strength)))
        if branch_strength <= 0.0:
            return item_emb

        valid_pos_mask = item_seq > 0
        position_weights = torch.where(
            valid_pos_mask,
            position_weights,
            torch.ones_like(position_weights),
        )
        mixed_weights = (1.0 - branch_strength) + branch_strength * position_weights
        return item_emb * mixed_weights.unsqueeze(-1)

    def normalize_distribution(self, values, eps=1e-9):
        values = values + eps
        return values / values.sum(dim=1, keepdim=True).clamp_min(eps)

    def normalize_scores_for_blend(self, scores):
        finite_mask = torch.isfinite(scores)
        safe_scores = torch.where(finite_mask, scores, torch.zeros_like(scores))
        count = finite_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = safe_scores.sum(dim=1, keepdim=True) / count
        centered = torch.where(finite_mask, scores - mean, torch.zeros_like(scores))
        variance = (centered ** 2).sum(dim=1, keepdim=True) / count
        normalized = centered / torch.sqrt(variance.clamp_min(1e-6))
        return torch.where(finite_mask, normalized, scores)

    def blend_final_scores(self, scores_acc, scores_div, w_t):
        if scores_div is None or w_t is None or self.final_div_weight <= 0.0:
            return scores_acc

        scores_acc_norm = self.normalize_scores_for_blend(scores_acc)
        scores_div_norm = self.normalize_scores_for_blend(scores_div)
        if self.inference_use_wu:
            inference_w = w_t.clamp(0.0, 1.0).unsqueeze(1)
        else:
            inference_w = torch.ones_like(w_t).unsqueeze(1)
        div_weight = self.final_div_weight * inference_w
        return scores_acc_norm + div_weight * scores_div_norm

    def kl_divergence_per_sample(self, p, q, eps=1e-9):
        p = self.normalize_distribution(p.clamp_min(eps))
        q = self.normalize_distribution(q.clamp_min(eps))
        return torch.sum(p * (torch.log(p) - torch.log(q)), dim=1)

    def js_divergence_per_sample(self, p, q, eps=1e-9):
        p = self.normalize_distribution(p.clamp_min(eps))
        q = self.normalize_distribution(q.clamp_min(eps))
        midpoint = self.normalize_distribution(0.5 * (p + q))
        return 0.5 * self.kl_divergence_per_sample(p, midpoint, eps=eps) + 0.5 * self.kl_divergence_per_sample(q, midpoint, eps=eps)

    def scatter_category_distribution(self, cat_tensor, cat_mask):
        batch_size = cat_tensor.size(0)
        dist = torch.zeros(batch_size, self.num_categories + 1, device=cat_tensor.device)
        cat_ids = cat_tensor.long().reshape(batch_size, -1)
        cat_weights = cat_mask.float().reshape(batch_size, -1)
        dist.scatter_add_(1, cat_ids, cat_weights)
        return dist

    def compute_diversity_context(self, item_seq, item_seq_len):
        batch_size, seq_len = item_seq.size()
        device = item_seq.device

        if not self.cat_field or self.num_categories <= 0:
            w_t = torch.zeros(batch_size, device=device)
            return w_t, None, None

        safe_item_seq = item_seq.clone()
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        valid_pos_mask = positions < item_seq_len.unsqueeze(1)
        valid_item_mask = valid_pos_mask & (item_seq > 0)
        if hasattr(self, "mask_token"):
            mask_token_mask = item_seq == self.mask_token
            safe_item_seq = safe_item_seq.masked_fill(mask_token_mask, 0)
            valid_item_mask = valid_item_mask & ~mask_token_mask

        batch_cat_seq = self.dataset.item_feat[self.cat_field][safe_item_seq.cpu()].to(device)
        short_start = torch.clamp(item_seq_len - self.div_window, min=0).unsqueeze(1)
        short_pos_mask = valid_item_mask & (positions >= short_start)

        if batch_cat_seq.dim() == 3:
            valid_cat_mask = (batch_cat_seq != 0) & valid_item_mask.unsqueeze(-1)
            short_cat_mask = valid_cat_mask & short_pos_mask.unsqueeze(-1)
        else:
            valid_cat_mask = (batch_cat_seq != 0) & valid_item_mask
            short_cat_mask = valid_cat_mask & short_pos_mask

        long_dist = self.scatter_category_distribution(batch_cat_seq, valid_cat_mask)
        short_dist = self.scatter_category_distribution(batch_cat_seq, short_cat_mask)
        has_valid_categories = long_dist[:, 1:].sum(dim=1) > 0
        p_long_raw = self.normalize_distribution(long_dist[:, 1:])
        p_short_raw = self.normalize_distribution(short_dist[:, 1:])

        category_dim = p_long_raw.size(1)
        if category_dim > 1:
            entropy_raw = -torch.sum(p_long_raw * torch.log(p_long_raw.clamp_min(1e-9)), dim=1)
            entropy_denominator = torch.log(
                torch.tensor(float(category_dim), device=device)
            ).clamp_min(1e-9)
            entropy_norm = (entropy_raw / entropy_denominator).clamp(0.0, 1.0)
            entropy_temperature = max(self.entropy_temperature, 1e-6)
            w_entropy = torch.sigmoid((entropy_norm - self.entropy_center) / entropy_temperature)
        else:
            w_entropy = torch.zeros(batch_size, device=device, dtype=p_long_raw.dtype)

        kl_raw = (p_short_raw * (torch.log(p_short_raw) - torch.log(p_long_raw))).sum(dim=1)
        w_kl = 1.0 - torch.exp(-self.tau_kl * kl_raw)
        w_entropy = torch.where(has_valid_categories, w_entropy, torch.zeros_like(w_entropy))
        w_kl = torch.where(has_valid_categories, w_kl, torch.zeros_like(w_kl))
        if self.wt_mode == "kl":
            w_t = w_kl
        elif self.wt_mode == "hybrid":
            w_t = 0.5 * w_entropy + 0.5 * w_kl
        else:
            w_t = w_entropy
        w_t = w_t.clamp(0.0, 1.0)

        if self.ablation_w_mode == "fixed":
            fixed_w = max(0.0, min(1.0, self.ablation_fixed_w))
            w_t = torch.full_like(w_t, fixed_w)
        elif self.ablation_w_mode == "zero":
            w_t = torch.zeros_like(w_t)

        uniform_target = torch.full_like(p_long_raw, 1.0 / max(category_dim, 1))
        target_mix = (w_t * max(0.0, min(1.0, self.target_uniform_mix))).unsqueeze(1)
        p_target = self.normalize_distribution(
            (1.0 - target_mix) * p_long_raw + target_mix * uniform_target
        )
        return w_t, p_long_raw, p_target

    def build_output_dict(self, scores_acc, scores_div, theta_a_last, theta_b_last, w_t, p_long_raw, p_target, pred_cat_dist):
        final_scores = self.blend_final_scores(scores_acc, scores_div, w_t)
        return {
            "final_scores": final_scores,
            "scores_acc": scores_acc,
            "scores_div": scores_div,
            "theta_a_last": theta_a_last,
            "theta_b_last": theta_b_last,
            "w_t": w_t,
            "p_long_raw": p_long_raw,
            "p_target": p_target,
            "pred_cat_dist": pred_cat_dist,
        }

    def select_diversity_candidate_indices(self, components):
        total_items = components["scores_acc"].size(1)
        topk_size = max(2, min(self.div_topk, total_items - 1))
        candidate_scores = components["final_scores"].detach().clone()
        candidate_scores[:, 0] = float("-inf")

        if self.candidate_union_topk > 0:
            pool_size = max(topk_size, min(self.candidate_union_topk, total_items - 1))
            acc_scores = components["scores_acc"].detach().clone()
            div_scores = components["scores_div"].detach().clone()
            acc_scores[:, 0] = float("-inf")
            div_scores[:, 0] = float("-inf")
            _, acc_indices = torch.topk(acc_scores, pool_size, dim=-1)
            _, div_indices = torch.topk(div_scores, pool_size, dim=-1)
            candidate_mask = torch.zeros_like(candidate_scores, dtype=torch.bool)
            candidate_mask.scatter_(1, acc_indices, True)
            candidate_mask.scatter_(1, div_indices, True)
            candidate_scores = candidate_scores.masked_fill(~candidate_mask, float("-inf"))

        _, topk_indices = torch.topk(candidate_scores, topk_size, dim=-1)
        return topk_indices

    def compute_framework_losses(self, loss_acc_ce, components):
        device = components["scores_acc"].device
        theta_a_last = components["theta_a_last"]
        theta_b_last = components["theta_b_last"]
        cosine_sim = F.cosine_similarity(theta_a_last, theta_b_last, dim=-1)
        loss_ortho = torch.mean(cosine_sim ** 2)

        loss_div_final = torch.tensor(0.0, device=device)
        loss_align_mean = torch.tensor(0.0, device=device)
        loss_align_personalized = torch.tensor(0.0, device=device)
        loss_disp_mean = torch.tensor(0.0, device=device)
        loss_disp_personalized = torch.tensor(0.0, device=device)
        loss_aux_cat = torch.tensor(0.0, device=device)
        loss_acc_calibration = torch.tensor(0.0, device=device)

        if self.cat_field and self.num_categories > 0 and components["p_target"] is not None:
            p_target = components["p_target"].detach()
            acc_calibration_scores = components["scores_acc"].clone()
            acc_calibration_scores[:, 0] = float("-inf")
            q_pred = torch.matmul(torch.softmax(acc_calibration_scores, dim=-1), self.i2c_map[:, 1:])
            q_pred = self.normalize_distribution(q_pred)
            loss_acc_calibration = F.kl_div(
                q_pred.clamp_min(1e-9).log(),
                p_target,
                reduction="batchmean",
            )

            pred_cat_dist = components["pred_cat_dist"]
            if pred_cat_dist is not None:
                pred_cat_dist = pred_cat_dist.clamp_min(1e-9)
                loss_aux_cat = F.kl_div(
                    pred_cat_dist.log(),
                    p_target,
                    reduction="batchmean",
                )

            topk_indices = self.select_diversity_candidate_indices(components)
            candidate_div_scores = components["scores_div"].gather(1, topk_indices)
            rank_temperature = max(self.div_rank_tau, 1e-6)
            pi_div = torch.softmax(candidate_div_scores / rank_temperature, dim=-1)
            candidate_cat_mass = self.i2c_map[topk_indices][:, :, 1:]
            q_div = torch.sum(pi_div.unsqueeze(-1) * candidate_cat_mass, dim=1)
            q_div = self.normalize_distribution(q_div)
            loss_align = self.js_divergence_per_sample(q_div, p_target)

            candidate_embs = self.item_embedding(topk_indices).detach()
            candidate_embs = F.normalize(candidate_embs, dim=-1, eps=1e-8)
            sim_matrix = torch.matmul(candidate_embs, candidate_embs.transpose(1, 2))
            sim_sq = sim_matrix ** 2
            pair_mask = torch.triu(torch.ones_like(sim_sq), diagonal=1)
            pair_weight = pi_div.unsqueeze(2) * pi_div.unsqueeze(1)
            pair_mass = torch.sum(pair_weight * pair_mask, dim=(1, 2)).clamp_min(1e-9)
            loss_disp = torch.sum(pair_weight * pair_mask * sim_sq, dim=(1, 2)) / pair_mass
            loss_align_mean = torch.mean(loss_align)
            loss_align_personalized = torch.mean(components["w_t"] * loss_align)
            loss_disp_mean = torch.mean(loss_disp)
            loss_disp_personalized = self.dispersion_weight * torch.mean(
                components["w_t"] * loss_disp
            )
            loss_div_final = loss_align_personalized + loss_disp_personalized

        loss_acc = loss_acc_ce + self.lambda_acc_calibration * loss_acc_calibration
        loss_acc_calibration_weighted = self.lambda_acc_calibration * loss_acc_calibration
        loss_diversity_weighted = self.lambda_diversity * loss_div_final
        loss_aux_cat_weighted = self.lambda_aux_cat * loss_aux_cat
        loss_ortho_weighted = self.lambda_ortho * loss_ortho
        total_loss = loss_acc + loss_diversity_weighted + loss_aux_cat_weighted + loss_ortho_weighted

        self._record_framework_losses(
            {
                "total": total_loss,
                "accuracy": loss_acc,
                "ce": loss_acc_ce,
                "calibration": loss_acc_calibration,
                "calibration_weighted": loss_acc_calibration_weighted,
                "diversity": loss_div_final,
                "diversity_weighted": loss_diversity_weighted,
                "align": loss_align_mean,
                "align_personalized": loss_align_personalized,
                "dispersion": loss_disp_mean,
                "dispersion_personalized": loss_disp_personalized,
                "aux_category": loss_aux_cat,
                "aux_category_weighted": loss_aux_cat_weighted,
                "orthogonal": loss_ortho,
                "orthogonal_weighted": loss_ortho_weighted,
            }
        )
        return total_loss

    def _record_framework_losses(self, losses):
        if self.loss_log_interval <= 0 or not self.training:
            return

        self._loss_log_count += 1
        for name, value in losses.items():
            scalar = value.detach().item()
            self._loss_log_sums[name] = self._loss_log_sums.get(name, 0.0) + scalar

    def reset_framework_loss_log(self):
        self._loss_log_count = 0
        self._loss_log_sums.clear()

    def flush_framework_loss_log(self, epoch_idx):
        if self.loss_log_interval <= 0 or self._loss_log_count <= 0:
            return

        averaged = {
            name: value / self._loss_log_count
            for name, value in self._loss_log_sums.items()
        }
        print(
            f"[CoPEx loss | epoch {epoch_idx} | "
            f"avg {self._loss_log_count} batches] "
            f"total={averaged['total']:.6f} | "
            f"accuracy={averaged['accuracy']:.6f} | "
            f"diversity={averaged['diversity']:.6f} "
            f"(weighted={averaged['diversity_weighted']:.6f})",
            flush=True,
        )
        print(
            f"  ce={averaged['ce']:.6f} | "
            f"calibration={averaged['calibration']:.6f} "
            f"(weighted={averaged['calibration_weighted']:.6f}) | "
            f"align={averaged['align']:.6f} "
            f"(personalized={averaged['align_personalized']:.6f}) | "
            f"dispersion={averaged['dispersion']:.6f} "
            f"(weighted_personalized={averaged['dispersion_personalized']:.6f}) | "
            f"aux_category={averaged['aux_category']:.6f} "
            f"(weighted={averaged['aux_category_weighted']:.6f}) | "
            f"orthogonal={averaged['orthogonal']:.6f} "
            f"(weighted={averaged['orthogonal_weighted']:.6f})",
            flush=True,
        )
        self.reset_framework_loss_log()


class CoPExBERT4RecTransfer(BERT4Rec, CoPExTransferMixin):
    def __init__(self, config, dataset):
        super(CoPExBERT4RecTransfer, self).__init__(config, dataset)
        self.init_transfer_framework(config, dataset, representation_size=self.hidden_size)
        self.accuracy_input_norm = copy.deepcopy(self.LayerNorm)
        self.diversity_input_norm = copy.deepcopy(self.LayerNorm)
        self.accuracy_encoder = self.trm_encoder
        self.diversity_encoder = copy.deepcopy(self.trm_encoder)
        self.accuracy_output_ffn = self.output_ffn
        self.diversity_output_ffn = copy.deepcopy(self.output_ffn)
        self.accuracy_output_ln = self.output_ln
        self.diversity_output_ln = copy.deepcopy(self.output_ln)

    def build_input_embedding(self, item_seq, norm_layer):
        item_emb = self.item_embedding(item_seq)
        seq_length = item_seq.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand(item_seq.size(0), -1)
        position_emb = self.position_embedding(position_ids)
        input_emb = item_emb + position_emb
        input_emb = norm_layer(input_emb)
        input_emb = self.dropout(input_emb)
        return input_emb

    def reconstruct_position_weights(self, position_weights, item_seq_len):
        if position_weights is None:
            return None
        pad = torch.ones(position_weights.size(0), 1, dtype=position_weights.dtype, device=position_weights.device)
        shifted = torch.cat((position_weights, pad), dim=1)
        batch_idx = torch.arange(position_weights.size(0), device=position_weights.device)
        last_position = item_seq_len.clamp(max=shifted.size(1) - 1)
        shifted[batch_idx, last_position] = 1.0
        return shifted[:, 1:]

    def build_branch_attention_mask(self, item_seq, position_weights, branch_strength):
        extended_attention_mask = self.get_attention_mask(item_seq, bidirectional=True)
        if position_weights is None:
            return extended_attention_mask

        branch_strength = float(max(0.0, min(1.0, branch_strength)))
        if branch_strength <= 0.0:
            return extended_attention_mask

        valid_pos_mask = item_seq > 0
        position_weights = torch.where(valid_pos_mask, position_weights, torch.ones_like(position_weights))
        mixed_weights = (1.0 - branch_strength) + branch_strength * position_weights
        branch_bias = torch.log(mixed_weights.clamp_min(1e-9)).unsqueeze(1).unsqueeze(2)
        branch_bias = branch_bias.to(extended_attention_mask.dtype)
        return extended_attention_mask + branch_bias

    def encode_branch(self, item_seq, encoder, input_norm, output_ffn, output_ln, position_weights=None, branch_strength=1.0):
        input_emb = self.build_input_embedding(item_seq, input_norm)
        input_emb = self.apply_branch_scaling(item_seq, input_emb, position_weights, branch_strength)
        extended_attention_mask = self.build_branch_attention_mask(item_seq, position_weights, branch_strength)
        trm_output = encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)[-1]
        ffn_output = output_ffn(trm_output)
        return output_ln(self.output_gelu(ffn_output))

    def encode_user_branches(self, item_seq, item_seq_len):
        _, div_weights, _ = self.compute_semantic_branch_weights(item_seq, item_seq_len)
        test_item_seq = self.reconstruct_test_data(item_seq, item_seq_len)
        test_div_weights = self.reconstruct_position_weights(div_weights, item_seq_len)

        seq_output_acc = self.encode_branch(test_item_seq, self.accuracy_encoder, self.accuracy_input_norm, self.accuracy_output_ffn, self.accuracy_output_ln, position_weights=None, branch_strength=0.0)
        seq_output_div = self.encode_branch(test_item_seq, self.diversity_encoder, self.diversity_input_norm, self.diversity_output_ffn, self.diversity_output_ln, position_weights=test_div_weights, branch_strength=self.div_mask_strength)
        theta_a = self.accuracy_head(seq_output_acc)
        theta_b = self.diversity_head(seq_output_div)
        theta_a_last = gather_indexes_manual(theta_a, item_seq_len - 1)
        theta_b_last = gather_indexes_manual(theta_b, item_seq_len - 1)
        return theta_a, theta_b, theta_a_last, theta_b_last

    def score_items(self, item_seq, item_seq_len):
        _, _, theta_a_last, theta_b_last = self.encode_user_branches(item_seq, item_seq_len)
        item_emb = self.item_embedding.weight[: self.n_items]
        scores_acc = torch.matmul(theta_a_last, item_emb.transpose(0, 1)) + self.output_bias
        scores_div = torch.matmul(theta_b_last, item_emb.transpose(0, 1)) + self.output_bias
        w_t, p_long_raw, p_target = self.compute_diversity_context(item_seq, item_seq_len)
        pred_cat_dist = None
        if self.cat_field is not None and self.num_categories > 0 and self.category_predictor is not None:
            pred_cat_dist = torch.softmax(self.category_predictor(theta_b_last), dim=-1)
        return self.build_output_dict(scores_acc, scores_div, theta_a_last, theta_b_last, w_t, p_long_raw, p_target, pred_cat_dist)

    def calculate_loss(self, interaction):
        if self.loss_type != "CE":
            raise NotImplementedError("The transfer framework currently supports CE loss for BERT4Rec only.")

        masked_item_seq = interaction[self.MASK_ITEM_SEQ]
        masked_index = interaction[self.MASK_INDEX]
        pos_items = interaction[self.POS_ITEMS]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]

        seq_output_acc = self.encode_branch(
            masked_item_seq,
            self.accuracy_encoder,
            self.accuracy_input_norm,
            self.accuracy_output_ffn,
            self.accuracy_output_ln,
            position_weights=None,
            branch_strength=0.0,
        )
        theta_a = self.accuracy_head(seq_output_acc)
        pred_index_map = self.multi_hot_embed(masked_index, masked_item_seq.size(-1))
        pred_index_map = pred_index_map.view(masked_index.size(0), masked_index.size(1), masked_item_seq.size(-1))
        masked_theta = torch.bmm(pred_index_map, theta_a)
        item_emb = self.item_embedding.weight[: self.n_items]
        logits = torch.matmul(masked_theta, item_emb.transpose(0, 1)) + self.output_bias
        loss_terms = self.framework_ce_loss_none(logits.view(-1, item_emb.size(0)), pos_items.view(-1))
        targets = (masked_index > 0).float().view(-1)
        loss_acc_ce = torch.sum(loss_terms * targets) / targets.sum().clamp_min(1.0)

        _, div_weights, _ = self.compute_semantic_branch_weights(masked_item_seq, item_seq_len)
        seq_output_div = self.encode_branch(
            masked_item_seq,
            self.diversity_encoder,
            self.diversity_input_norm,
            self.diversity_output_ffn,
            self.diversity_output_ln,
            position_weights=div_weights,
            branch_strength=self.div_mask_strength,
        )
        theta_b = self.diversity_head(seq_output_div)
        theta_a_last = gather_indexes_manual(theta_a, item_seq_len - 1)
        theta_b_last = gather_indexes_manual(theta_b, item_seq_len - 1)
        scores_acc = torch.matmul(theta_a_last, item_emb.transpose(0, 1)) + self.output_bias
        scores_div = torch.matmul(theta_b_last, item_emb.transpose(0, 1)) + self.output_bias
        w_t, p_long_raw, p_target = self.compute_diversity_context(masked_item_seq, item_seq_len)

        pred_cat_dist = None
        if self.cat_field is not None and self.num_categories > 0 and self.category_predictor is not None:
            pred_cat_dist = torch.softmax(self.category_predictor(theta_b_last), dim=-1)

        components = self.build_output_dict(
            scores_acc,
            scores_div,
            theta_a_last,
            theta_b_last,
            w_t,
            p_long_raw,
            p_target,
            pred_cat_dist,
        )
        return self.compute_framework_losses(loss_acc_ce, components)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        return self.score_items(item_seq, item_seq_len)["final_scores"]


class CoPExSASRecTransfer(SASRec, CoPExTransferMixin):
    def __init__(self, config, dataset):
        super(CoPExSASRecTransfer, self).__init__(config, dataset)
        self.init_transfer_framework(config, dataset, representation_size=self.hidden_size)
        self.accuracy_input_norm = copy.deepcopy(self.LayerNorm)
        self.diversity_input_norm = copy.deepcopy(self.LayerNorm)
        self.accuracy_encoder = self.trm_encoder
        self.diversity_encoder = copy.deepcopy(self.trm_encoder)

    def build_input_embedding(self, item_seq, norm_layer):
        item_emb = self.item_embedding(item_seq)
        seq_length = item_seq.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand(item_seq.size(0), -1)
        position_emb = self.position_embedding(position_ids)
        input_emb = item_emb + position_emb
        input_emb = norm_layer(input_emb)
        input_emb = self.dropout(input_emb)
        return input_emb

    def build_branch_attention_mask(self, item_seq, position_weights, branch_strength):
        extended_attention_mask = self.get_attention_mask(item_seq)
        if position_weights is None:
            return extended_attention_mask

        branch_strength = float(max(0.0, min(1.0, branch_strength)))
        if branch_strength <= 0.0:
            return extended_attention_mask

        valid_pos_mask = item_seq > 0
        position_weights = torch.where(valid_pos_mask, position_weights, torch.ones_like(position_weights))
        mixed_weights = (1.0 - branch_strength) + branch_strength * position_weights
        branch_bias = torch.log(mixed_weights.clamp_min(1e-9)).unsqueeze(1).unsqueeze(2)
        branch_bias = branch_bias.to(extended_attention_mask.dtype)
        return extended_attention_mask + branch_bias

    def encode_branch(self, item_seq, encoder, norm_layer, position_weights=None, branch_strength=1.0):
        input_emb = self.build_input_embedding(item_seq, norm_layer)
        input_emb = self.apply_branch_scaling(item_seq, input_emb, position_weights, branch_strength)
        extended_attention_mask = self.build_branch_attention_mask(item_seq, position_weights, branch_strength)
        trm_output = encoder(
            input_emb,
            extended_attention_mask,
            output_all_encoded_layers=True,
        )
        return trm_output[-1]

    def encode_user_branches(self, item_seq, item_seq_len):
        _, div_weights, _ = self.compute_semantic_branch_weights(item_seq, item_seq_len)
        seq_output_acc = self.encode_branch(
            item_seq,
            self.accuracy_encoder,
            self.accuracy_input_norm,
            position_weights=None,
            branch_strength=0.0,
        )
        seq_output_div = self.encode_branch(
            item_seq,
            self.diversity_encoder,
            self.diversity_input_norm,
            position_weights=div_weights,
            branch_strength=self.div_mask_strength,
        )
        theta_a = self.accuracy_head(seq_output_acc)
        theta_b = self.diversity_head(seq_output_div)
        theta_a_last = gather_indexes_manual(theta_a, item_seq_len - 1)
        theta_b_last = gather_indexes_manual(theta_b, item_seq_len - 1)
        return theta_a, theta_b, theta_a_last, theta_b_last

    def score_items(self, item_seq, item_seq_len):
        _, _, theta_a_last, theta_b_last = self.encode_user_branches(item_seq, item_seq_len)
        item_emb = self.item_embedding.weight
        scores_acc = torch.matmul(theta_a_last, item_emb.transpose(0, 1))
        scores_div = torch.matmul(theta_b_last, item_emb.transpose(0, 1))
        w_t, p_long_raw, p_target = self.compute_diversity_context(item_seq, item_seq_len)
        pred_cat_dist = None
        if self.cat_field is not None and self.num_categories > 0 and self.category_predictor is not None:
            pred_cat_dist = torch.softmax(self.category_predictor(theta_b_last), dim=-1)
        return self.build_output_dict(scores_acc, scores_div, theta_a_last, theta_b_last, w_t, p_long_raw, p_target, pred_cat_dist)

    def calculate_loss(self, interaction):
        if self.loss_type != "CE":
            raise NotImplementedError("The transfer framework currently supports CE loss for SASRec only.")
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        components = self.score_items(item_seq, item_seq_len)
        loss_acc_ce = self.framework_ce_loss(components["scores_acc"], pos_items)
        return self.compute_framework_losses(loss_acc_ce, components)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        return self.score_items(item_seq, item_seq_len)["final_scores"]


FRAMEWORK_MODEL_REGISTRY = {
    "BERT4Rec": CoPExBERT4RecTransfer,
    "SASRec": CoPExSASRecTransfer,
}
