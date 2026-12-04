"""Generic training loop with model selection on the validation set.

Differences with the original notebook (all deliberate, see docs/):
  * the checkpoint kept is the one with the best validation score, not the last epoch;
  * evaluation uses full-graph inference (deterministic), also for models trained
    with neighbour sampling.

Models are called as model(x, edge_index, edge_attr); models that do not use edge
features simply ignore the third argument.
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
    loss: str = "notebook"  # notebook | mape | l1
    select: str = "mape"  # validation score: mape | l1
    eval_every: int = 10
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
    raise ValueError(f"unknown loss {name}")


@torch.no_grad()
def predict(model, data: Data) -> torch.Tensor:
    model.eval()
    return model(data.x, data.edge_index, data.edge_attr).squeeze(-1)


def selection_score(name: str, pred: torch.Tensor, y: torch.Tensor) -> float:
    if name == "mape":  # divided by the target, on the model's output scale
        return float(torch.mean(torch.abs(pred - y) / y) * 100)
    return float(torch.mean(torch.abs(pred - y)))


def fit(model, train: Data, val: Data, cfg: TrainConfig) -> dict:
    """Train on train.train_mask, keep the checkpoint that is best on val.val_mask."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = None
    if cfg.sampling:
        loader = NeighborLoader(
            train,
            num_neighbors=list(cfg.num_neighbors),
            batch_size=cfg.batch_size,
            input_nodes=train.train_mask,
        )
    batches = loader if loader is not None else [train]

    def step(out, y):
        loss = compute_loss(cfg.loss, out, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip)
        opt.step()

    best = {"score": float("inf"), "epoch": -1, "state": None}
    n_updates = 0
    for epoch in range(cfg.epochs):
        model.train()
        for batch in batches:
            out = model(batch.x, batch.edge_index, batch.edge_attr).squeeze(-1)
            if loader is None:
                step(out[batch.train_mask], batch.y[batch.train_mask])
            else:  # loss on the seed nodes only (the notebook also used sampled neighbours)
                step(out[: batch.batch_size], batch.y[: batch.batch_size])
            n_updates += 1

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            pred = predict(model, val)
            score = selection_score(cfg.select, pred[val.val_mask], val.y[val.val_mask])
            if score < best["score"]:
                best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}

    model.load_state_dict(best["state"])
    return {"best_epoch": best["epoch"], "n_updates": n_updates}
