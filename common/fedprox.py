"""
fedprox.py — FedProx aggregation for HA-SplitFed

Standard FedAvg averages ALL client weights.
Here we do PARTIAL FedProx:
  - Only the shared backbone weights are aggregated
  - Per-client model private parts (input stems) are NOT aggregated
  - Proximal term penalizes client drift from global model

FedProx loss = CrossEntropy + (mu/2) * ||w - w_global||^2
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple


# ── FedProx proximal loss term ────────────────────────────────────────────────

def fedprox_loss(local_model: nn.Module,
                 global_weights: dict,
                 mu: float) -> torch.Tensor:
    """
    Compute proximal term: (mu/2) * ||w_local - w_global||^2
    Only computed over parameters that exist in global_weights.
    Add this to your CrossEntropy loss during client training.
    """
    device   = next(local_model.parameters()).device
    proximal = torch.zeros(1, device=device, requires_grad=True)
    local_sd = local_model.state_dict()
    added    = False

    for key in global_weights:
        if key in local_sd:
            p_local  = local_sd[key].float().to(device)
            p_global = global_weights[key].float().to(device)
            proximal = proximal + (p_local - p_global).norm(2) ** 2
            added    = True

    if not added:
        return torch.zeros(1, device=device, requires_grad=False).sum()

    return (mu / 2.0) * proximal.sum()


# ── Weighted FedAvg ───────────────────────────────────────────────────────────

def fedavg(weight_list: List[dict],
           sample_counts: List[int]) -> dict:
    """
    Weighted FedAvg — skips keys with mismatched shapes.
    This is required when clients have heterogeneous architectures
    since their weight tensors have different shapes and cannot be averaged.
    Only keys present in ALL clients with IDENTICAL shapes are averaged.
    """
    total = sum(sample_counts)
    averaged = {}

    # Find keys present in all clients
    common_keys = set(weight_list[0].keys())
    for w in weight_list[1:]:
        common_keys &= set(w.keys())

    for key in common_keys:
        shapes = [w[key].shape for w in weight_list]
        # Skip if any shape differs
        if len(set(shapes)) > 1:
            continue
        averaged[key] = sum(
            w[key].float() * (n / total)
            for w, n in zip(weight_list, sample_counts)
        )
    return averaged


# ── Partial FedAvg (backbone only) ───────────────────────────────────────────

def partial_fedavg(backbone_weights_list: List[dict],
                   sample_counts: List[int]) -> dict:
    """
    FedAvg applied ONLY to shared backbone weights.
    Client-side private model weights are NOT included.

    Args:
        backbone_weights_list: list of backbone state_dicts from each client
        sample_counts:         number of samples per client

    Returns:
        aggregated backbone state_dict
    """
    return fedavg(backbone_weights_list, sample_counts)


# ── Async-tolerant aggregation (straggler handling) ──────────────────────────

class AsyncAggregator:
    """
    Async aggregation buffer — collects client updates as they arrive.
    Does NOT wait for all clients before updating global model.

    Policy:
      - Aggregate immediately when min_clients have reported
      - Stale updates (from slow clients) are still included but
        weighted by a staleness factor: w_stale = w / (1 + staleness)
    """

    def __init__(self, num_clients: int, min_clients: int = None,
                 max_staleness: int = 3):
        self.num_clients   = num_clients
        self.min_clients   = min_clients or max(1, num_clients // 2 + 1)
        self.max_staleness = max_staleness
        self.buffer: Dict[int, dict] = {}  # client_id → {weights, samples, round}
        self.global_round  = 0

    def add_update(self, client_id: int, backbone_weights: dict,
                   num_samples: int, client_round: int):
        """Buffer one client's update."""
        staleness = max(0, self.global_round - client_round)
        if staleness <= self.max_staleness:
            self.buffer[client_id] = {
                "weights":   backbone_weights,
                "samples":   num_samples,
                "staleness": staleness,
                "round":     client_round
            }

    def ready(self) -> bool:
        """True when enough clients have reported."""
        return len(self.buffer) >= self.min_clients

    def aggregate(self) -> Tuple[dict, List[int]]:
        """
        Aggregate buffered updates with staleness penalty.
        Returns (aggregated_weights, list_of_included_client_ids)
        """
        if not self.buffer:
            raise RuntimeError("No updates in buffer to aggregate")

        weight_list   = []
        sample_counts = []
        client_ids    = []

        for cid, entry in self.buffer.items():
            staleness_factor = 1.0 / (1.0 + entry["staleness"])
            effective_samples = int(entry["samples"] * staleness_factor)
            weight_list.append(entry["weights"])
            sample_counts.append(max(1, effective_samples))
            client_ids.append(cid)

        aggregated = partial_fedavg(weight_list, sample_counts)
        self.buffer.clear()
        self.global_round += 1

        return aggregated, client_ids
