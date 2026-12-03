"""Generic training loop with model selection on the validation set.

Differences with the original notebook (all deliberate, see docs/):
  * the checkpoint kept is the one with the best validation score, not the last
    epoch (optional early stopping with `patience`);
  * evaluation uses full-graph inference (deterministic), also for models trained
    with neighbour sampling.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader


@dataclass
class TrainConfig:
    epochs: int = 10_000
    lr: float = 1e-4
    weight_decay: float = 5e-3
    clip: float = 1.0
    loss: str = "notebook"  # notebook | mape | l1 | mse
    eval_every: int = 10
    # in evaluations (patience * eval_every epochs); None = train for all epochs and
    # only keep the best validation checkpoint
    patience: int | None = None
    sampling: bool = False
    num_neighbors: tuple[int, ...] = (10, 5)
    batch_size: int = 64


def compute_loss(name: str, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if name == "notebook":  # authors' call: MAPE divided by the PREDICTION
        return torch.mean(torch.abs((pred - y) / (pred + 1e-7))) * 100
    if name == "mape":  # MAPE divided by the target
        return torch.mean(torch.abs((pred - y) / (y + 1e-7))) * 100
    if name == "l1":
        return torch.mean(torch.abs(pred - y))
    if name == "mse":
        return torch.mean((pred - y) ** 2)
    raise ValueError(f"unknown loss {name}")


@torch.no_grad()
def predict(model, data: Data) -> torch.Tensor:
    model.eval()
    return model(data.x, data.edge_index).squeeze(-1)


def selection_score(pred: torch.Tensor, y: torch.Tensor) -> float:
    """Validation MAPE (divided by the target), on the model's output scale."""
    return float(torch.mean(torch.abs(pred - y) / y) * 100)


def fit(model, data: Data, cfg: TrainConfig) -> dict:
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = None
    if cfg.sampling:
        loader = NeighborLoader(
            data,
            num_neighbors=list(cfg.num_neighbors),
            batch_size=cfg.batch_size,
            input_nodes=data.train_mask,
        )

    best = {"score": float("inf"), "epoch": -1, "state": None}
    history, bad, n_updates = [], 0, 0
    for epoch in range(cfg.epochs):
        model.train()
        if loader is None:
            opt.zero_grad()
            out = model(data.x, data.edge_index).squeeze(-1)
            loss = compute_loss(cfg.loss, out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip)
            opt.step()
            n_updates += 1
            train_loss = loss.item()
        else:
            total = 0.0
            for batch in loader:
                opt.zero_grad()
                out = model(batch.x, batch.edge_index).squeeze(-1)
                # loss on the seed nodes only (the notebook also used sampled neighbours)
                n_seed = batch.batch_size
                loss = compute_loss(cfg.loss, out[:n_seed], batch.y[:n_seed])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip)
                opt.step()
                total += loss.item()
                n_updates += 1
            train_loss = total / len(loader)

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            pred = predict(model, data)
            score = selection_score(pred[data.val_mask], data.y[data.val_mask])
            history.append({"epoch": epoch, "train_loss": train_loss, "val_mape": score})
            if score < best["score"]:
                best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
                bad = 0
            else:
                bad += 1
                if cfg.patience is not None and bad >= cfg.patience:
                    break

    model.load_state_dict(best["state"])
    return {
        "best_epoch": best["epoch"],
        "best_val_mape": best["score"],
        "stopped_epoch": epoch,
        "n_updates": n_updates,
        "history": history,
    }
