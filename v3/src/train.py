"""
src/train.py - Two-stage curriculum training for SwiggyRanker v1.0

Stage 1 — Warm-Up (default: 8 epochs)
  - Random in-batch negatives only
  - InfoNCE loss (τ=0.07)
  - AdamW lr=3e-3, CosineAnnealingLR
  - Builds a reasonable initial embedding space

Stage 2 — Refinement (default: 17 epochs)
  - BM25 hard negatives (num_negatives=7)
  - Multi-positive InfoNCE (all augmented variants of same entity)
  - Self-teaching KL (clean → noisy queries via current document index)
  - AdamW lr=1e-3, OneCycleLR

Checkpointing:
  - Model version string embedded in checkpoint for compatibility guard
  - Saves best checkpoint by val Recall@5
  - Also saves final checkpoint

EarlyStopping:
  - Monitored on val Recall@5, patience=5 epochs
"""

import os
import time
import random
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
from collections import defaultdict

from .model   import DualStreamBiEncoder, create_model, MODEL_VERSION
from .losses  import CombinedLoss
from .indexer import EmbeddingIndex
from .data    import DataGenerator, ENTITY_CATALOG


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers (version-locked for compatibility)
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    model: DualStreamBiEncoder,
    optimizer: AdamW,
    epoch: int,
    metrics: Dict[str, float],
    path: str,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model_version":    MODEL_VERSION,          # compatibility guard
            "model_state_dict": model.state_dict(),
            "optimizer_state":  optimizer.state_dict(),
            "epoch":            epoch,
            "metrics":          metrics,
        },
        path,
    )


def load_checkpoint(path: str, device: torch.device = torch.device("cpu")):
    """
    Load a checkpoint. Raises ValueError if model version mismatch.
    Returns (model, epoch, metrics).
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    saved_ver = ckpt.get("model_version", "unknown")
    if saved_ver != MODEL_VERSION:
        raise ValueError(
            f"Checkpoint version mismatch: saved={saved_ver!r}, expected={MODEL_VERSION!r}. "
            "Retrain the model."
        )
    model = create_model().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["epoch"], ckpt.get("metrics", {})


# ──────────────────────────────────────────────────────────────────────────────
# Multi-positive mask builder
# ──────────────────────────────────────────────────────────────────────────────

def build_positive_mask(entities: list) -> torch.Tensor:
    """
    (B, B) boolean tensor where mask[i,j]=True iff entities[i] == entities[j].
    """
    B = len(entities)
    mask = torch.zeros(B, B, dtype=torch.bool)
    for i in range(B):
        for j in range(B):
            if entities[i] == entities[j]:
                mask[i, j] = True
    return mask


# ──────────────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Two-stage curriculum trainer for DualStreamBiEncoder.

    Args:
        model:          DualStreamBiEncoder instance
        train_loader:   DataLoader for training
        val_loader:     DataLoader for validation
        generator:      DataGenerator (for entity catalog access)
        output_dir:     Directory for checkpoint files
        warmup_epochs:  Number of Stage 1 epochs
        total_epochs:   Total epochs (Stage 1 + Stage 2)
        lr_warmup:      Stage 1 learning rate
        lr_refine:      Stage 2 learning rate
        temperature:    InfoNCE temperature (τ)
        mp_weight:      Multi-positive loss weight
        st_weight:      Self-teaching KL weight
        patience:       Early stopping patience on val Recall@5
    """

    def __init__(
        self,
        model: DualStreamBiEncoder,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        generator:    DataGenerator,
        output_dir:   str   = "output",
        warmup_epochs: int  = 8,
        total_epochs:  int  = 25,
        lr_warmup:     float = 3e-3,
        lr_refine:     float = 1e-3,
        temperature:   float = 0.07,
        mp_weight:     float = 0.3,
        st_weight:     float = 0.2,
        patience:      int   = 5,
        device:        Optional[torch.device] = None,
    ):
        self.model          = model
        self.train_loader   = train_loader
        self.val_loader     = val_loader
        self.generator      = generator
        self.output_dir     = output_dir
        self.warmup_epochs  = warmup_epochs
        self.total_epochs   = total_epochs
        self.lr_warmup      = lr_warmup
        self.lr_refine      = lr_refine
        self.temperature    = temperature
        self.patience       = patience
        self.device         = device or torch.device("cpu")
        self.model.to(self.device)

        self.loss_fn = CombinedLoss(
            temperature=temperature,
            mp_weight=mp_weight,
            st_weight=st_weight,
        )

        self.history: Dict[str, list] = defaultdict(list)

        # Pre-compute entity catalog embeddings for self-teaching (refreshed each epoch)
        self._doc_emb_cache: Optional[torch.Tensor] = None

    # ── Document embedding cache (for self-teaching KL) ──

    def _refresh_doc_embeddings(self) -> torch.Tensor:
        """Encode all catalog entities and cache. ~150 entities = fast."""
        self.model.eval()
        with torch.no_grad():
            emb = self.model.encode_texts(self.generator.entity_catalog)
        self.model.train()
        return emb   # (|catalog|, 128)

    # ── Validation: Recall@5 ──

    def _validate(self) -> float:
        """
        Compute Recall@5 on validation set.
        For each query, score against all catalog entities,
        return True if the correct entity appears in top-5.
        """
        self.model.eval()
        doc_emb = self._refresh_doc_embeddings()  # (M, 128)
        catalog  = self.generator.entity_catalog

        hits = 0
        total = 0
        with torch.no_grad():
            for batch in self.val_loader:
                q_emb = self.model.encode_texts(batch["query_texts"])  # (B, 128)
                scores = torch.mm(q_emb, doc_emb.t())                  # (B, M)
                top5 = scores.topk(5, dim=1).indices                   # (B, 5)
                for i, entity in enumerate(batch["entities"]):
                    try:
                        entity_idx = catalog.index(entity)
                        if entity_idx in top5[i].tolist():
                            hits += 1
                    except ValueError:
                        pass
                    total += 1

        self.model.train()
        return hits / max(total, 1)

    # ── Single training step ──

    def _train_step(
        self,
        batch: Dict,
        optimizer: AdamW,
        is_refinement: bool,
    ) -> Dict[str, float]:
        optimizer.zero_grad()

        # Forward
        out = self.model(batch)
        q   = out["query_emb"]
        p   = out["pos_emb"]
        n   = out["neg_emb"]   # (B, N, 128) or (B, 0, 128)

        # Multi-positive mask (refinement only)
        pos_mask = None
        if is_refinement:
            pos_mask = build_positive_mask(batch["entities"]).to(self.device)

        # Self-teaching pairs: clean → noisy (refinement only)
        clean_emb = noisy_emb = doc_emb = None
        if is_refinement and self._doc_emb_cache is not None:
            aug_flags = batch.get("is_augmented", [])
            clean_texts = [t for t, aug in zip(batch["query_texts"], aug_flags) if not aug]
            noisy_texts = [t for t, aug in zip(batch["query_texts"], aug_flags) if aug]
            if len(clean_texts) >= 2 and len(noisy_texts) >= 2:
                with torch.no_grad():
                    clean_emb = self.model.encode_texts(clean_texts)
                noisy_emb = self.model.encode_texts(noisy_texts)
                doc_emb   = self._doc_emb_cache

        loss, loss_dict = self.loss_fn(
            q, p,
            n if n.size(1) > 0 else None,
            positive_mask=pos_mask,
            clean_emb=clean_emb,
            noisy_emb=noisy_emb,
            doc_emb=doc_emb,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        return loss_dict

    # ── Full training loop ──

    def train(self) -> Dict[str, list]:
        os.makedirs(self.output_dir, exist_ok=True)
        best_recall = 0.0
        no_improve  = 0

        print(f"\n{'='*60}")
        print(f"SwiggyRanker v1.0 -- Training")
        print(f"  Parameters:   {self.model.count_parameters():,}")
        print(f"  Model size:   {self.model.model_size_mb():.2f} MB")
        print(f"  Device:       {self.device}")
        print(f"  Warm-up:      {self.warmup_epochs} epochs  (InfoNCE only)")
        print(f"  Refinement:   {self.total_epochs - self.warmup_epochs} epochs  (MP + ST + InfoNCE)")
        print(f"  Total epochs: {self.total_epochs}")
        print(f"{'='*60}\n")

        for epoch in range(1, self.total_epochs + 1):
            is_warmup     = epoch <= self.warmup_epochs
            is_refinement = not is_warmup
            stage_label   = "WARM-UP" if is_warmup else "REFINE"

            # ── Set up optimizer & scheduler for each stage ──
            if epoch == 1:
                optimizer = AdamW(
                    self.model.parameters(),
                    lr=self.lr_warmup,
                    weight_decay=1e-4,
                )
                scheduler = CosineAnnealingLR(
                    optimizer, T_max=self.warmup_epochs, eta_min=1e-4
                )
            elif epoch == self.warmup_epochs + 1:
                # Switch to refinement optimizer + scheduler
                optimizer = AdamW(
                    self.model.parameters(),
                    lr=self.lr_refine,
                    weight_decay=1e-4,
                )
                refine_steps = (self.total_epochs - self.warmup_epochs) * len(self.train_loader)
                scheduler = OneCycleLR(
                    optimizer,
                    max_lr=self.lr_refine,
                    total_steps=max(1, refine_steps),
                    pct_start=0.1,
                    anneal_strategy="cos",
                    div_factor=10,
                    final_div_factor=100,
                )

            # Refresh doc embedding cache for self-teaching
            if is_refinement and (epoch == self.warmup_epochs + 1 or epoch % 3 == 0):
                self._doc_emb_cache = self._refresh_doc_embeddings()

            # ── Training epoch ──
            self.model.train()
            epoch_losses: Dict[str, float] = defaultdict(float)
            n_batches = 0
            t0 = time.time()

            for batch in self.train_loader:
                step_losses = self._train_step(batch, optimizer, is_refinement)
                for k, v in step_losses.items():
                    epoch_losses[k] += v
                n_batches += 1

                if is_refinement or isinstance(scheduler, OneCycleLR):
                    scheduler.step()

            if isinstance(scheduler, CosineAnnealingLR):
                scheduler.step()

            # Averages
            avg = {k: v / max(n_batches, 1) for k, v in epoch_losses.items()}
            elapsed = time.time() - t0

            # ── Validation ──
            recall5 = self._validate()

            # ── Logging ──
            self.history["epoch"].append(epoch)
            self.history["stage"].append(stage_label)
            self.history["total_loss"].append(avg.get("total", 0))
            self.history["infonce"].append(avg.get("infonce", 0))
            self.history["multi_positive"].append(avg.get("multi_positive", 0))
            self.history["self_teach"].append(avg.get("self_teach", 0))
            self.history["recall5"].append(recall5)
            self.history["epoch_time"].append(elapsed)

            print(
                f"Epoch {epoch:2d}/{self.total_epochs} [{stage_label:7s}]  "
                f"loss={avg.get('total',0):.4f}  "
                f"infonce={avg.get('infonce',0):.4f}  "
                f"mp={avg.get('multi_positive',0):.4f}  "
                f"kl={avg.get('self_teach',0):.4f}  "
                f"Recall@5={recall5:.4f}  "
                f"({elapsed:.1f}s)"
            )

            # ── Checkpoint best ──
            if recall5 > best_recall:
                best_recall = recall5
                no_improve  = 0
                save_checkpoint(
                    self.model, optimizer, epoch,
                    {"recall5": recall5, "loss": avg.get("total", 0)},
                    os.path.join(self.output_dir, "best_model.pt"),
                )
                print(f"  [BEST] New best Recall@5={best_recall:.4f} -- saved best_model.pt")
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    print(f"\n  [Early Stop] No improvement for {self.patience} epochs.")
                    break

        # ── Save final checkpoint ──
        save_checkpoint(
            self.model, optimizer, self.total_epochs,
            {"recall5": best_recall},
            os.path.join(self.output_dir, "final_model.pt"),
        )
        print(f"\nTraining complete. Best Recall@5: {best_recall:.4f}")
        return dict(self.history)


def run_training(
    seed_path: str = "data.json",
    output_dir: str = "output",
    warmup_epochs: int = 8,
    total_epochs:  int = 25,
    batch_size:    int = 64,
    aug_multiplier: int = 6,
    num_negatives: int = 7,
) -> DualStreamBiEncoder:
    """
    Full training pipeline. Returns the best-trained model.
    Designed to be called from main.py.
    """
    import torch
    from .data import create_dataloaders

    print("Loading and augmenting data...")
    train_loader, val_loader, gen = create_dataloaders(
        seed_path,
        batch_size=batch_size,
        aug_multiplier=aug_multiplier,
        num_negatives=num_negatives,
    )

    model = create_model()

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        generator=gen,
        output_dir=output_dir,
        warmup_epochs=warmup_epochs,
        total_epochs=total_epochs,
    )

    history = trainer.train()

    # Reload best checkpoint
    best_model, epoch, metrics = load_checkpoint(
        os.path.join(output_dir, "best_model.pt")
    )
    print(f"\nLoaded best model from epoch {epoch} (Recall@5={metrics.get('recall5',0):.4f})")
    return best_model, gen
