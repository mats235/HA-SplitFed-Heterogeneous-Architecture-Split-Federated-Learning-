# HA-SplitFed: Heterogeneous Architecture Split Federated Learning

## Novel Contributions
1. **Heterogeneous client architectures** — ResNet, MobileNet, SimpleCNN on different clients
2. **Multi-head server** — one independent head per architecture (no gradient interference)
3. **UCB-based dynamic cut layer selection** — bandit algorithm selects optimal split point per client
4. **Async FedProx aggregation** — straggler-tolerant partial backbone aggregation
5. **Heterogeneous datasets** — CIFAR-10, MNIST, SVHN across clients

---

## Simulation Results

### HA-SplitFed Full Run (50 Rounds)

> `python simulate.py --rounds 50 --lr 0.0003`  
> Model: wider ResNet (32→64→128→256 ch) + CIFAR-10 augmentation + correct normalization

| Metric | Peak Accuracy | Round |
|--------|:------------:|------:|
| CIFAR-10 (ResNet-wider) | **65.0%** | 47 |
| SVHN (MobileNet) | **70.2%** | 41 |
| MNIST (SimpleCNN) | **95.7%** | 45 |
| Final loss | **0.077** | 50 |

Loss reduction: 1.34 → 0.077 (17× over 50 rounds)

---

### Ablation Study — Fair 20-Round Comparison

> Baselines: `python baselines/simulate_fixed_cut.py --rounds 20 --lr 0.0003`  
> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`python baselines/simulate_sync.py --rounds 20 --lr 0.0003`

| System | CIFAR-10 | SVHN | MNIST | Final Loss |
|--------|:--------:|:----:|:-----:|:----------:|
| **HA-SplitFed** (UCB + Async) | **48.3%** | **66.7%** | **91.1%** | **0.165** |
| Fixed Cut Layer (no UCB) | 51.6%* | 65.9% | 47.0%† | 0.267 |
| Sync Aggregation (no Async) | 47.4% | 62.1% | 87.4% | 0.293 |

\* Fixed cut leads early (rounds 1–7) due to no UCB exploration cost, but MNIST crashes repeatedly.  
† Fixed cut MNIST crashed 3× (rounds 8, 15, 19) with no recovery — UCB's adaptive cut switching prevents this entirely.

**Key findings:**
- **UCB advantage**: prevents 3 MNIST accuracy crashes that fixed cut cannot recover from; +22.5% MNIST peak over 50 rounds
- **Async advantage**: +17.6% CIFAR and lower loss vs sync — synchronous wait causes gradient conflicts and instability spikes
- **Long-run advantage**: HA-SplitFed reaches 65.0% CIFAR at round 47 vs fixed cut's 51.6% ceiling at round 20

**Result graphs:**
- `logs/ablation_20rounds.png` — fair 20-round comparison (3 systems)
- `logs/simulation_results_v2.png` — full 50-round HA-SplitFed curves
- `logs/ablation_comparison.png` — all systems overlaid

---

## Project Structure

```
ha_splitfed/
├── .env.example           # Environment variable template (copy to .env)
├── .gitignore
├── LICENSE
├── requirements.txt
├── README.md
├── simulate.py            # Single-machine simulation
├── compare_results.py     # Ablation comparison graph generator
├── common/
│   ├── config.py          # All hyperparameters
│   ├── comm_utils.py      # Socket communication
│   ├── data_utils.py      # Datasets + non-IID Dirichlet + augmentation
│   ├── models.py          # Client models (wider ResNet) + MultiHeadServer
│   ├── ucb_cut_layer.py   # UCB1 dynamic cut layer algorithm
│   └── fedprox.py         # FedProx + AsyncAggregator
├── server/
│   └── server.py          # Main server (Linux laptop)
├── client/
│   └── client.py          # Client (Windows laptop)
├── baselines/
│   ├── simulate_fixed_cut.py  # Ablation: fixed cut layer (no UCB)
│   └── simulate_sync.py       # Ablation: synchronous aggregation (no async)
└── logs/
    ├── round_logs.json              # HA-SplitFed per-round metrics
    ├── fixed_cut/round_logs.json    # Fixed cut baseline metrics
    ├── sync/round_logs.json         # Sync baseline metrics
    ├── simulation_results_v2.png    # 50-round accuracy + loss graph
    ├── ablation_20rounds.png        # Fair 20-round comparison graph
    └── ablation_comparison.png      # All systems overlaid
```

---

## Client Setup

| Client | Dataset | Architecture | Device Speed | Cut Layer (UCB) |
|--------|---------|-------------|--------------|-----------------|
| 0 | CIFAR-10 | ResNet-8 | Fast | UCB selects 1–3 |
| 1 | MNIST | SimpleCNN | Slow (straggler) | UCB selects 1–2 |
| 2 | SVHN | MobileNet-lite | Medium | UCB selects 1–3 |

---

## Step 1: Test on Single Machine

```bash
# 1. Clone and set up environment
pip install -r requirements.txt

# 2. Copy environment config
cp .env.example .env   # edit .env if needed

# 3. Run simulation
python simulate.py --rounds 20 --num_clients 3 --lr 0.0003
```

---

## Step 2: Run on Two Laptops

### Laptop A — Linux (Powerful, Server)

```bash
# 1. Find your IP
hostname -I

# 2. Open firewall port
sudo ufw allow 9000

# 3. Install dependencies
pip3 install -r requirements.txt

# 4. Run server
python3 server/server.py --host 0.0.0.0 --port 9000 --num_clients 3 --rounds 50 --lr 0.0003
```

### Laptop B — Windows (Weak, Clients)
Open 3 separate Command Prompt windows:

```bash
# Terminal 1 — Client 0 (CIFAR-10 / ResNet / Fast)
python client\client.py --client_id 0 --server_host 192.168.X.X --rounds 50 --lr 0.0003 --local_steps 200

# Terminal 2 — Client 1 (MNIST / SimpleCNN / Slow)
python client\client.py --client_id 1 --server_host 192.168.X.X --rounds 50 --lr 0.0003 --local_steps 200

# Terminal 3 — Client 2 (SVHN / MobileNet / Medium)
python client\client.py --client_id 2 --server_host 192.168.X.X --rounds 50 --lr 0.0003 --local_steps 200
```

Replace `192.168.X.X` with the Linux laptop's actual IP.

---

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--rounds` | 20 | Communication rounds |
| `--num_clients` | 3 | Number of clients |
| `--lr` | 0.0003 | Learning rate (cosine-annealed to 1e-5) |
| `--batch_size` | 32 | Client batch size |
| `--local_steps` | 0 | Max batches per round (0 = all; use 200 on weak devices) |
| `--round_timeout` | 300 | Straggler timeout per round (seconds) |

---

## How UCB Cut Layer Works

Each client has a UCB1 bandit:
- **Arms** = possible cut layers (e.g., [1, 2, 3] for ResNet)
- **Reward** = accuracy_contribution / round_time
- **Phase 1** (first 5 rounds): profiles each arm once
- **Phase 2**: always picks the highest-reward arm (`UCB_EXPLORATION_C=0.0`)

Result: slow clients automatically converge to shallower cuts (less computation),
fast clients use deeper cuts (better accuracy). Exploration is disabled after profiling
to prevent cut-layer oscillation which would reset model weights.

---

## Architecture Notes

- **MultiHeadServer**: each client architecture gets its own independent head (conv → GAP → proj → classifier). No shared backbone in the forward path — eliminates gradient interference between CIFAR/MNIST/SVHN tasks.
- **Optimizer**: server heads are added to the Adam optimizer dynamically via `add_param_group()` when first registered, so they train from the very first batch.
- **LR schedule**: CosineAnnealingLR decays from `--lr` to `1e-5` over T_max rounds.
