"""Run configuration.

A JSON config has three sections — ``model``, ``data``, ``train`` — mapped onto the
dataclasses below. :func:`load_config` applies ``section.key=value`` overrides on top
(e.g. ``model.n_players=1``), casting each value to the field's declared type.

Defaults are the CCG recipe (Appendix A, Table 3); the multi-label / single-label
difference (``model.loss``, ``model.sem_input``) is set by ``configs/ccg.json`` /
``configs/ccg_20ng.json``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Dict, List, Optional, Sequence


@dataclass
class ModelArgs:
    # "ccg"     — players + Neural SEM + CCR + CIL + RLE
    # "roberta" — fine-tuned encoder + linear head (RoBERTa baseline; loss below)
    method: str = "ccg"
    backbone: str = "roberta-base"
    pooling: str = "mean"
    dropout: float = 0.1
    # Classification loss (both methods): "bce" = per-label sigmoid BCE (multi-label datasets); "ce" = softmax
    # cross-entropy (single-label datasets only; predictions are then softmax probabilities).
    loss: str = "bce"

    # ---- CCG ------------------------------------------------------------------------
    n_players: int = 5                 # N (Table 3); 1 == "w/o MPD"
    player_dim: int = 768              # d of each player's causal feature encoder h_k
    sem_hidden: int = 256              # Neural SEM MLP hidden dim (Appendix A)
    sem_init: float = 0.02             # init std of the factorised SEM pair weights p_i, q_j (theta_ij = p_i ⊙ q_j)
    # h_ij(x): "features" (pair MLP over h_k(x)) or "parents" (the parent's predicted probability)
    sem_input: str = "features"
    # Weight of the label-level SEM fit BCE(y_i, σ(Σ_j w_ij y_j + b_i)) on the observed label vectors: gives W^(1) a
    # data term that does not vanish when the classifier fits (0 = off: W only sees the classifier's residuals).
    sem_fit_weight: float = 1.0
    use_cgm: bool = True               # causal graph modelling: SEM parent term + L_causal
    use_ccr: bool = True               # counterfactual curiosity reward
    use_cil: bool = True               # causal invariance loss (contrastive + cross-env CE)
    use_rle: bool = True               # rare-label enhancement: alpha(l), eta, 1/(1+freq) reward weight
    gamma_ideal: float = 0.5           # gamma: co-occurrence vs semantic ideal weights
    eta_rare: float = 1.5              # eta: rare-edge enhancement
    lambda_selfloop: float = 0.1       # lambda: self-loop (l0) suppression
    causal_weight: float = 1.0         # weight of L_causal in the total loss
    edge_topk: int = 3                 # K: top-K outgoing strengths per label form edges
    edge_percentile: float = 95.0      # dynamic percentile of positive weights (after warm-up)
    edge_warmup_epochs: int = 5        # warm-up before the percentile rule is active
    rare_fraction: float = 0.3         # L_rare = bottom 30% labels by train frequency
    alpha_power: float = 0.25          # alpha(l) ∝ freq(l)^-0.25, normalised to mean 1
    reward_weight: float = 0.1         # weight of -mean_k C_k(x) in the total loss
    beta_start: float = 1.0            # diversity coefficient, annealed 1.0 -> 0.2
    beta_end: float = 0.2
    gamma_r_start: float = 0.2         # counterfactual-consistency coefficient, annealed 0.2 -> 1.0
    gamma_r_end: float = 1.0
    cf_ratio_min: float = 0.10         # perturb 10-15% of tokens for x_cf
    cf_ratio_max: float = 0.15
    cf_low_saliency_pool: float = 0.5  # sample perturbed tokens from the lowest-saliency half
    n_aug_views: int = 3               # M augmented environments
    contrastive_weight: float = 0.01   # L_inv scale vs L_base, chosen on validation mAP from {1, 0.1, 0.01, 0.001}
    xenv_weight: float = 1.0
    aux_player_weight: float = 1.0     # loss of each player on its non-owned labels (defines pi_{-k})


@dataclass
class DataArgs:
    dataset_dir: str = ""
    max_seq_length: int = 256


@dataclass
class TrainArgs:
    seed: int = 42
    batch_size: int = 16
    eval_batch_size: int = 64
    lr_encoder: float = 2e-5
    lr_other: float = 1e-4
    lr_graph: float = 0.01             # learning rate of W^(1) (causal_w)
    weight_decay: float = 0.01
    max_epochs: int = 30
    patience: int = 5                  # early stopping on the validation select_metric
    select_metric: str = "macro_f1"    # validation metric for early stopping / weight selection ("macro_f1", "map", ...)
    grad_clip: float = 1.0
    warmup_ratio: float = 0.06         # linear warm-up then linear decay
    bf16: bool = True                  # autocast on CUDA; ignored on CPU
    num_workers: int = 4
    log_every: int = 50
    checkpoint_minutes: float = 10.0   # resumable checkpoint (<output_dir>/ckpt) at most this often; 0 = off
    output_dir: str = "runs/run"


@dataclass
class RunConfig:
    model: ModelArgs = field(default_factory=ModelArgs)
    data: DataArgs = field(default_factory=DataArgs)
    train: TrainArgs = field(default_factory=TrainArgs)

    def to_dict(self) -> Dict[str, dict]:
        return {"model": asdict(self.model), "data": asdict(self.data), "train": asdict(self.train)}

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)


def _cast(value: str, typ) -> object:
    name = typ if isinstance(typ, str) else typ.__name__
    if name == "bool":
        if value.lower() in ("1", "true", "yes"):
            return True
        if value.lower() in ("0", "false", "no"):
            return False
        raise ValueError(f"not a bool: {value!r}")
    if name == "int":
        return int(value)
    if name == "float":
        return float(value)
    return value


def load_config(path: Optional[str], overrides: Sequence[str] = ()) -> RunConfig:
    raw: Dict[str, dict] = {}
    if path:
        with open(path) as fh:
            raw = json.load(fh)
    unknown = set(raw) - {"model", "data", "train"}
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    cfg = RunConfig(
        model=ModelArgs(**raw.get("model", {})),
        data=DataArgs(**raw.get("data", {})),
        train=TrainArgs(**raw.get("train", {})),
    )
    for item in overrides:
        key, eq, value = item.partition("=")
        section, dot, name = key.partition(".")
        target = getattr(cfg, section, None) if section in ("model", "data", "train") else None
        if target is None or not eq or not dot:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        types = {f.name: f.type for f in fields(target)}
        if name not in types:
            raise ValueError(f"unknown field {section}.{name}")
        setattr(target, name, _cast(value, types[name]))
    return cfg


__all__: List[str] = ["DataArgs", "ModelArgs", "RunConfig", "TrainArgs", "load_config"]
