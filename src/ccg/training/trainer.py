"""Training / evaluation loop of the two methods.

* ``ccg``     — L_base (alpha-weighted BCE or softmax CE, §3.8) + L_causal (§3.4) + label-SEM fit
                + CIL = contrastive + cross-environment CE over M augmented views (§3.7)
                - reward_weight * mean_k C_k(x) (§3.6) + a loss for every player on the labels it
                does not own (needed for pi_{-k} in the diversity term).
* ``roberta`` — encoder + linear head, plain BCE or softmax CE.

Optimisation follows Appendix A: AdamW (2e-5 encoder / 1e-4 rest / ``train.lr_graph`` for W^(1), wd 0.01),
batch 16, grad-clip 1.0, max 30 epochs, early stopping with patience 5 on ``train.select_metric``
(validation macro-F1). The best-validation weights are written to ``<output_dir>/model.safetensors`` and
evaluated on the test split(s).
"""
from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from ccg.config import RunConfig
from ccg.data import MLCCollator, PreparedData
from ccg.losses import (
    bernoulli_js,
    bernoulli_kl,
    causal_graph_loss,
    classification_loss,
    contrastive_invariance,
    label_weights,
    low_saliency_perturbation,
    prior_offset,
)
from ccg.metrics import bottom_fraction_labels, evaluate_predictions
from ccg.modeling import CCGModel, EncoderClassifier
from ccg.modeling.graph import (
    cooccurrence_prior,
    edge_mask,
    graph_drift,
    ideal_weights,
    partition_labels,
    random_partition,
    rare_edge_weights,
)
from ccg.utils import detect_bf16, seed_everything

WEIGHTS = "model.safetensors"   # best-validation weights (fp32 state_dict) in the output directory


def _pad_cat(ids: List[torch.Tensor], masks: List[torch.Tensor], pad_id: int):
    T = max(x.size(1) for x in ids)
    ids = [F.pad(x, (0, T - x.size(1)), value=pad_id) for x in ids]
    masks = [F.pad(m, (0, T - m.size(1)), value=0) for m in masks]
    return torch.cat(ids), torch.cat(masks)


class EpochSampler(torch.utils.data.Sampler):
    """Batches of epoch e: a uniform permutation from the epoch's own generator (seed * 1000 + e), cut into batches of
    ``batch_size``. The order does not depend on the DataLoader's iterator lifecycle (with persistent workers the
    loader draws a worker seed from its generator only for its first iterator), so a run resumed at any epoch, or
    inside one, trains on the batches of an uninterrupted run. ``set_epoch(e, skip)`` drops the epoch's first
    ``skip`` batches without loading them."""

    def __init__(self, n: int, batch_size: int, seed: int):
        self.n, self.batch_size, self.seed = n, batch_size, seed
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        order = torch.randperm(self.n, generator=g)
        for b in range(self.skip, math.ceil(self.n / self.batch_size)):
            yield order[b * self.batch_size:(b + 1) * self.batch_size].tolist()

    def __len__(self) -> int:
        return math.ceil(self.n / self.batch_size) - self.skip


class Trainer:
    """Builds the model of ``cfg`` on ``data`` (nothing is written before :meth:`fit`). The model is a deterministic
    function of the config and the dataset (train labels -> label prior w~, player partition, initial edges), so
    a trained run is restored by this constructor + ``load_state_dict`` (:func:`ccg.training.load_trained`)."""

    def __init__(self, cfg: RunConfig, data: PreparedData, device: Optional[str] = None):
        self.cfg, self.data = cfg, data
        m, t = cfg.model, cfg.train
        seed_everything(t.seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp = bool(t.bf16 and self.device.type == "cuda" and detect_bf16())
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.L = data.num_labels
        self.Y_train = data.labels("train")
        self.train_counts = self.Y_train.sum(axis=0)
        if m.loss not in ("bce", "ce") or (m.loss == "ce" and not data.single_label):
            raise ValueError(f"model.loss={m.loss!r}: 'bce', or 'ce' on single-label datasets")
        self.tokenizer = AutoTokenizer.from_pretrained(m.backbone)
        self.out_dir = Path(t.output_dir)
        self.graph: Dict[str, np.ndarray] = {}
        if m.method == "roberta":
            self.model = EncoderClassifier(m, self.L)
        elif m.method == "ccg":
            self._build_ccg()
        else:
            raise ValueError(f"unknown method {m.method!r}")
        self.model.to(self.device)

    # ------------------------------------------------------------------ setup
    def _prior_weights(self) -> np.ndarray:
        """Ideal causal weights w~ = gamma f_co + (1 - gamma) f_sem (§3.4)."""
        if self.data.label_semantic is None:
            raise ValueError("the label graph needs label_semantic.npy (scripts/prepare_data.py)")
        return ideal_weights(cooccurrence_prior(self.Y_train), self.data.label_semantic, self.cfg.model.gamma_ideal)

    def _build_ccg(self) -> None:
        m, t = self.cfg.model, self.cfg.train
        n_players = max(1, m.n_players)
        rare = bottom_fraction_labels(self.train_counts, m.rare_fraction)
        alpha = label_weights(self.train_counts, m.alpha_power) if m.use_rle else np.ones(self.L, np.float32)
        freq = self.train_counts / len(self.Y_train)
        omega = 1.0 / (1.0 + freq) if m.use_rle else np.ones(self.L)
        self.alpha = torch.as_tensor(alpha, dtype=torch.float32, device=self.device)
        self.omega = torch.as_tensor(omega, dtype=torch.float32, device=self.device)
        ideal = None
        if m.use_cgm:
            ideal = self._prior_weights()
            psi = rare_edge_weights(rare, m.eta_rare if m.use_rle else 1.0)
            E0 = edge_mask(torch.as_tensor(ideal), m.edge_topk).numpy()
            self.ideal = torch.as_tensor(ideal, device=self.device)
            self.psi = torch.as_tensor(psi, device=self.device)
            self.graph.update(ideal=ideal, initial_edges=E0, rare=rare)
            owner = partition_labels(ideal, E0, n_players, t.seed)
        else:
            owner = random_partition(self.L, n_players, t.seed)
        self.graph["owner"] = owner
        self.model = CCGModel(m, self.L, owner=owner, ideal=ideal)
        if m.use_cgm:
            self.model.set_edges(torch.as_tensor(E0))
            if m.sem_fit_weight > 0:   # label SEM starts at the prior log-odds of every label
                b = prior_offset(self.train_counts, len(self.Y_train))
                self.model.sem_bias.data.copy_(torch.as_tensor(b))
        self.special_ids = torch.as_tensor(sorted(set(self.tokenizer.all_special_ids)), device=self.device)
        self.cf_gen = torch.Generator(device=self.device.type).manual_seed(t.seed)

    def _loader(self, split: str, train: bool) -> DataLoader:
        m, t = self.cfg.model, self.cfg.train
        n_views = m.n_aug_views if (train and m.method == "ccg" and m.use_cil) else 0
        if n_views and any(len(ex.get("views", [])) < n_views for ex in self.data.splits[split]):
            raise ValueError(f"CIL needs {n_views} augmented views per train example (train_views.jsonl, "
                             "scripts/prepare_data.py --n-views)")
        collator = MLCCollator(self.tokenizer, self.L, max_length=self.cfg.data.max_seq_length, n_views=n_views)
        rows = self.data.splits[split]
        common = dict(collate_fn=collator, num_workers=t.num_workers, persistent_workers=t.num_workers > 0,
                      pin_memory=self.device.type == "cuda")
        if train:
            self._train_sampler = EpochSampler(len(rows), t.batch_size, t.seed)
            return DataLoader(rows, batch_sampler=self._train_sampler, **common)
        return DataLoader(rows, batch_size=t.eval_batch_size, **common)

    def _optimizer(self):
        t = self.cfg.train
        enc, other_decay, other_nodecay, graph = [], [], [], []
        for name, p in self.model.named_parameters():
            if name.startswith("backbone."):
                enc.append(p)
            elif name == "causal_w":
                graph.append(p)
            elif name.endswith("bias") or "LayerNorm" in name or ".norm" in name or p.dim() == 1:
                other_nodecay.append(p)
            else:
                other_decay.append(p)
        groups = [
            {"params": enc, "lr": t.lr_encoder, "weight_decay": t.weight_decay},
            {"params": other_decay, "lr": t.lr_other, "weight_decay": t.weight_decay},
            {"params": other_nodecay, "lr": t.lr_other, "weight_decay": 0.0},
            {"params": graph, "lr": t.lr_graph, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW([g for g in groups if g["params"]])

    # ------------------------------------------------------------------ steps
    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp)

    def _step_roberta(self, batch) -> Dict[str, torch.Tensor]:
        with self._autocast():
            logits = self.model(batch["input_ids"], batch["attention_mask"])
        loss = classification_loss(logits, batch["labels"], kind=self.cfg.model.loss)
        return {"base": loss, "loss": loss}

    def _step_ccg(self, batch) -> Dict[str, torch.Tensor]:
        m = self.cfg.model
        model: CCGModel = self.model
        ids, mask, y = batch["input_ids"], batch["attention_mask"], batch["labels"]
        B = ids.size(0)
        captured: Dict[str, torch.Tensor] = {}
        hook = None
        if m.use_ccr:
            hook = model.backbone.input_embeddings().register_forward_hook(
                lambda _m, _i, o: captured.__setitem__("emb", o)
            )
        with self._autocast():
            out = model(ids, mask)
        if hook is not None:
            hook.remove()
        base = classification_loss(out.logits, y, kind=m.loss, alpha=self.alpha)
        terms: Dict[str, torch.Tensor] = {"base": base}
        own = model.own.float()                                                # (N, L)
        N = own.size(0)
        if N > 1 and m.aux_player_weight > 0:
            if m.loss == "ce":   # every player predicts a full softmax over the labels
                L = out.player_logits.size(-1)
                terms["aux"] = m.aux_player_weight * classification_loss(
                    out.player_logits.reshape(N * B, L), y.repeat(N, 1), kind="ce", alpha=self.alpha
                )
            else:
                bce = F.binary_cross_entropy_with_logits(
                    out.player_logits.float(), y.unsqueeze(0).expand(N, -1, -1), reduction="none"
                )
                not_own = (1.0 - own)[:, None, :]
                terms["aux"] = m.aux_player_weight * (bce * not_own).sum() / (not_own.sum() * B)
        if m.use_cgm:
            terms["causal"] = m.causal_weight * causal_graph_loss(
                model.causal_w, self.ideal, self.psi, lambda_selfloop=m.lambda_selfloop
            )
            if m.sem_fit_weight > 0:
                terms["sem_fit"] = m.sem_fit_weight * F.binary_cross_entropy_with_logits(model.label_sem_logits(y), y)

        extra_ids, extra_mask = [], []
        M = 0
        if m.use_cil:
            M = m.n_aug_views
            extra_ids.append(batch["view_input_ids"])
            extra_mask.append(batch["view_attention_mask"])
        if m.use_ccr:
            emb = captured["emb"]
            grad = torch.autograd.grad(base, emb, retain_graph=True)[0]
            saliency = (grad * emb).sum(-1).abs().detach()                     # (B, T)
            cf_ids = low_saliency_perturbation(
                ids, mask, saliency,
                special_ids=self.special_ids, mask_token_id=self.tokenizer.mask_token_id,
                vocab_size=len(self.tokenizer), ratio_min=m.cf_ratio_min, ratio_max=m.cf_ratio_max,
                low_pool=m.cf_low_saliency_pool, generator=self.cf_gen,
            )
            extra_ids.append(cf_ids)
            extra_mask.append(mask)
        if extra_ids:
            x2, m2 = _pad_cat(extra_ids, extra_mask, self.tokenizer.pad_token_id)
            with self._autocast():
                out2 = model(x2, m2)
        if m.use_cil:
            feats = [out.features] + [out2.features[:, k * B:(k + 1) * B] for k in range(M)]
            terms["contrast"] = m.contrastive_weight * contrastive_invariance(feats)
            terms["xenv"] = m.xenv_weight * torch.stack([
                classification_loss(out2.logits[k * B:(k + 1) * B], y, kind=m.loss, alpha=self.alpha)
                for k in range(M)
            ]).mean()
        if m.use_ccr:
            progress = min(1.0, self.global_step / max(1, self.total_steps))
            beta = m.beta_start + (m.beta_end - m.beta_start) * progress
            gamma_r = m.gamma_r_start + (m.gamma_r_end - m.gamma_r_start) * progress
            p = self._probs(out.player_logits)                                 # (N, B, L)
            n_own = own.sum(dim=1)[:, None]                                    # (N, 1)
            ownb = own[:, None, :]
            acc = y * p + (1 - y) * (1 - p)
            r_acc = (acc * self.omega * ownb).sum(-1) / n_own                  # (N, B)
            if N > 1:
                q = ((p.sum(0, keepdim=True) - p) / (N - 1)).detach()
                r_div = (bernoulli_kl(p, q) * ownb).sum(-1) / n_own
            else:
                r_div = torch.zeros_like(r_acc)
            p_cf = self._probs(out2.player_logits[:, M * B:(M + 1) * B])
            r_cf = -(bernoulli_js(p, p_cf) * ownb).sum(-1) / n_own
            reward = (r_acc + beta * r_div + gamma_r * r_cf).mean()
            terms["reward"] = -m.reward_weight * reward
        terms["loss"] = sum(terms.values())
        return terms

    # ------------------------------------------------------------------ loops
    def _to_device(self, batch):
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def _probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Per-label probabilities: softmax over labels for the "ce" loss, sigmoid otherwise."""
        z = logits.float()
        return torch.softmax(z, dim=-1) if self.cfg.model.loss == "ce" else torch.sigmoid(z)

    @torch.no_grad()
    def predict(self, split: str) -> np.ndarray:
        self.model.eval()
        probs = []
        for batch in self._loader(split, train=False):
            batch = self._to_device(batch)
            with self._autocast():
                out = self.model(batch["input_ids"], batch["attention_mask"])
            logits = out if isinstance(out, torch.Tensor) else out.logits
            probs.append(self._probs(logits).cpu())
        return torch.cat(probs).numpy()

    def evaluate(self, split: str):
        probs = self.predict(split)
        metrics = evaluate_predictions(
            probs, self.data.labels(split), self.train_counts, single_label=self.data.single_label
        )
        return metrics, probs

    def _update_edges(self, epoch: int) -> None:
        m = self.cfg.model
        if m.method == "ccg" and m.use_cgm:
            pct = m.edge_percentile if epoch >= m.edge_warmup_epochs else None
            self.model.set_edges(edge_mask(self.model.causal_w.detach(), m.edge_topk, pct))

    # ------------------------------------------------------------------ checkpoints
    def _save_checkpoint(self, ckpt_dir: Path, opt, sched, state: dict, best_state: Optional[dict], best_dirty: bool) -> bool:
        """Resumable state (preemptible machines): model/optimiser/scheduler + loop bookkeeping, and the
        best-validation weights. Written atomically. The checkpoint only protects against preemption, so a failed
        write (e.g. a network file system refusing to open a file) is retried and then skipped until the next
        interval instead of ending the run. Returns whether every file was written."""
        payload = {
            "model": self.model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "global_step": self.global_step, **state,
        }
        files = ([("best.pt", best_state)] if best_dirty and best_state is not None else []) + [("last.pt", payload)]
        for attempt in range(1, 4):
            try:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                for name, obj in files:
                    tmp = ckpt_dir / f"{name}.tmp"
                    tmp.unlink(missing_ok=True)
                    torch.save(obj, tmp)
                    tmp.rename(ckpt_dir / name)
                return True
            except (OSError, RuntimeError) as e:   # torch.save reports an unopenable file as RuntimeError
                print(json.dumps({"checkpoint_write_failed": str(e), "attempt": attempt}), flush=True)
                time.sleep(30)
        return False

    def fit(self) -> dict:
        m, t = self.cfg.model, self.cfg.train
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.save(str(self.out_dir / "config.json"))
        train_loader = self._loader("train", train=True)
        steps_per_epoch = len(train_loader)
        self.total_steps = steps_per_epoch * t.max_epochs
        warmup = int(t.warmup_ratio * self.total_steps)
        opt = self._optimizer()
        total = self.total_steps

        def lr_lambda(s: int) -> float:  # linear warm-up, then linear decay to 0 at max_epochs
            if s < warmup:
                return (s + 1) / max(1, warmup)
            return max(0.0, (total - s) / max(1, total - warmup))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        step_fn = self._step_ccg if m.method == "ccg" else self._step_roberta
        self.global_step = 0
        sel = t.select_metric
        best = {sel: -math.inf}
        best_state = None
        bad_epochs, start_epoch, prior_seconds = 0, 0, 0.0
        resume_it, resume_sums = 0, {}   # mid-epoch resume: batches of start_epoch already trained, their loss sums
        history = []
        ckpt_dir = self.out_dir / "ckpt"
        if t.checkpoint_minutes and (ckpt_dir / "last.pt").exists():
            ck = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            self.global_step = ck["global_step"]
            best, bad_epochs, history = ck["best"], ck["bad_epochs"], ck["history"]
            start_epoch, prior_seconds = ck["epoch"] + 1, ck["train_seconds"]
            if ck.get("mid"):   # saved inside an epoch: continue that epoch after its first `it` batches
                start_epoch, resume_it, resume_sums = ck["mid"]["epoch"], ck["mid"]["it"], ck["mid"]["sums"]
            if (ckpt_dir / "best.pt").exists():
                best_state = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
            print(json.dumps({"resumed_from_epoch": ck["epoch"], "global_step": self.global_step,
                              **({"mid_epoch": start_epoch, "batches_done": resume_it} if resume_it else {})}),
                  flush=True)
        stopped = start_epoch > 0 and bad_epochs >= t.patience
        t_start = time.time()
        last_save = time.time()
        best_dirty = False
        log_fh = open(self.out_dir / "train_log.jsonl", "a" if start_epoch or resume_it else "w")
        for epoch in range(start_epoch, t.max_epochs):
            if stopped:
                break
            self.model.train()
            if m.method == "ccg":
                self.cf_gen.manual_seed(t.seed * 1000 + epoch)
            skip = resume_it if epoch == start_epoch else 0   # batches of this epoch a mid-epoch checkpoint trained
            self._train_sampler.set_epoch(epoch, skip)
            sums: Dict[str, float] = dict(resume_sums) if skip else {}
            t0 = time.time()
            for it, batch in enumerate(train_loader, start=skip):
                batch = self._to_device(batch)
                terms = step_fn(batch)
                opt.zero_grad(set_to_none=True)
                names = list(terms)
                vals = dict(zip(names, torch.stack([terms[k].detach().float() for k in names]).tolist()))
                terms["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
                opt.step()
                sched.step()
                self.global_step += 1
                self._update_edges(epoch)
                for k, v in vals.items():
                    sums[k] = sums.get(k, 0.0) + v
                if t.log_every and self.global_step % t.log_every == 0:
                    print(json.dumps({"step": self.global_step, "epoch": epoch, **{k: round(v, 5) for k, v in vals.items()}}),
                          flush=True)
                if t.checkpoint_minutes and it + 1 < steps_per_epoch \
                        and time.time() - last_save >= 60 * t.checkpoint_minutes:
                    # long epochs on preemptible machines: a restart continues inside the epoch (data order and LR
                    # schedule are those of an uninterrupted run; the dropout / counterfactual RNG streams are not)
                    state = {"epoch": epoch - 1, "best": best, "bad_epochs": bad_epochs, "history": history,
                             "train_seconds": prior_seconds + time.time() - t_start,
                             "mid": {"epoch": epoch, "it": it + 1, "sums": dict(sums)}}
                    if self._save_checkpoint(ckpt_dir, opt, sched, state, best_state, best_dirty):
                        best_dirty = False
                    last_save = time.time()
            n_it = it + 1
            val, _ = self.evaluate("validation")
            rec = {
                "epoch": epoch, "train": {k: v / n_it for k, v in sums.items()}, "val": val,
                "epoch_seconds": round(time.time() - t0, 1),
            }
            history.append(rec)
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()
            print(json.dumps({"epoch": epoch, "val": {k: round(v, 2) for k, v in val.items()}, "sec": rec["epoch_seconds"]}), flush=True)
            if val[sel] > best[sel]:
                best = dict(val, epoch=epoch)
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
                best_dirty = True
                bad_epochs = 0
            else:
                bad_epochs += 1
                stopped = bad_epochs >= t.patience
            if t.checkpoint_minutes and not stopped and epoch + 1 < t.max_epochs \
                    and time.time() - last_save >= 60 * t.checkpoint_minutes:
                state = {"epoch": epoch, "best": best, "bad_epochs": bad_epochs, "history": history,
                         "train_seconds": prior_seconds + time.time() - t_start}
                if self._save_checkpoint(ckpt_dir, opt, sched, state, best_state, best_dirty):
                    best_dirty = False
                last_save = time.time()
        log_fh.close()
        train_seconds = prior_seconds + time.time() - t_start
        self.model.load_state_dict(best_state)
        save_file({k: v.contiguous() for k, v in best_state.items()}, str(self.out_dir / WEIGHTS))
        test, probs = self.evaluate("test")
        np.save(self.out_dir / "test_probs.npy", probs.astype(np.float16))
        _, val_probs = self.evaluate("validation")
        np.save(self.out_dir / "val_probs.npy", val_probs.astype(np.float16))
        extra = {}
        for split in sorted(s for s in self.data.splits if s.startswith("test_")):
            extra[split], extra_probs = self.evaluate(split)
            np.save(self.out_dir / f"{split}_probs.npy", extra_probs.astype(np.float16))
        graph_stats = None
        if m.method == "ccg" and m.use_cgm:
            W, E = self.model.causal_w.detach().cpu().numpy(), self.model.edges.cpu().numpy()
            self.graph.update(W=W, edges=E)
            graph_stats = graph_drift(W, self.graph["ideal"], E, self.graph["initial_edges"])
        if self.graph:
            np.savez_compressed(self.out_dir / "graph.npz", **self.graph)
        result = {
            "dataset": self.data.name,
            "method": m.method,
            "seed": t.seed,
            "best_epoch": best["epoch"],
            "epochs_run": len(history),
            "val": {k: v for k, v in best.items() if k != "epoch"},
            "test": test,
            **extra,
            "train_seconds": round(train_seconds, 1),
            "n_params": sum(p.numel() for p in self.model.parameters()),
            "sizes": {s: len(v) for s, v in self.data.splits.items()},
            "num_labels": self.L,
            "config": asdict(self.cfg),
            "graph": graph_stats,
        }
        with open(self.out_dir / "results.json", "w") as fh:
            json.dump(result, fh, indent=2)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        return result
