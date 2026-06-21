"""
client.py — HA-SplitFed Client (run on Windows weak laptop)

Each client instance:
  - Has a unique architecture (resnet / mobilenet / simplecnn)
  - Has a unique dataset (cifar10 / mnist / svhn)
  - Receives UCB-recommended cut layer from server each round
  - Simulates device speed (fast / medium / slow) via configurable delay
  - Uses FedProx loss to prevent drift from global backbone

Usage (Windows — run 3 separate terminals):
    python client.py --client_id 0 --server_host 192.168.X.X
    python client.py --client_id 1 --server_host 192.168.X.X
    python client.py --client_id 2 --server_host 192.168.X.X
"""

import argparse
import logging
import os
import socket
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from common.comm_utils  import (recv_dict, recv_tensor, recv_weights,
                                 send_dict, send_tensor, send_weights,
                                 set_keepalive)
from common.config      import (CLIENT_CONFIGS, CLIENT_CONNECT_RETRIES,
                                 CLIENT_RETRY_WAIT, FEDPROX_MU,
                                 SERVER_HOST, SERVER_PORT, STRAGGLER_DELAYS)
from common.data_utils  import get_client_loader
from common.fedprox     import fedprox_loss
from common.models      import get_client_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [CLIENT-%(name)s] %(message)s",
    datefmt="%H:%M:%S"
)


def run_client(args):
    log = logging.getLogger(str(args.client_id))

    # ── Load client config ───────────────────────────────────────────────────
    cfg     = CLIENT_CONFIGS[args.client_id]
    arch    = cfg["arch"]
    dataset = cfg["dataset"]
    speed   = cfg["speed"]
    alpha   = cfg["alpha"]
    delay   = STRAGGLER_DELAYS[speed]

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"arch={arch} dataset={dataset} speed={speed} "
             f"delay={delay}s device={device}")

    # ── Load data ────────────────────────────────────────────────────────────
    train_loader = get_client_loader(
        dataset_name=dataset,
        client_id=args.client_id,
        num_clients=args.num_clients,
        alpha=alpha,
        batch_size=args.batch_size,
        data_dir=args.data_dir
    )
    num_samples = len(train_loader.dataset)
    log.info(f"Dataset loaded: {num_samples} samples")

    # ── Initial model (cut_layer will be updated each round by UCB) ──────────
    current_cut = 2 if arch != "simplecnn" else 1
    client_model = get_client_model(arch, current_cut).to(device)
    optimizer    = optim.Adam(client_model.parameters(), lr=args.lr)
    criterion    = nn.CrossEntropyLoss()

    # ── Training rounds ───────────────────────────────────────────────────────
    for rnd in range(1, args.rounds + 1):
        log.info(f"Round {rnd}/{args.rounds} connecting to {args.server_host}:{args.port}")

        # Connect to server with retries
        sock      = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        set_keepalive(sock)
        connected = False
        for attempt in range(CLIENT_CONNECT_RETRIES):
            try:
                sock.connect((args.server_host, args.port))
                connected = True
                break
            except (ConnectionRefusedError, OSError):
                log.warning(f"  Retry {attempt+1}/{CLIENT_CONNECT_RETRIES} ...")
                time.sleep(CLIENT_RETRY_WAIT)

        if not connected:
            log.error(f"Round {rnd}: could not connect. Skipping.")
            continue

        try:
            # ── Step 1: Send initial handshake (arch/dataset info) ────────────
            send_dict(sock, {
                "client_id":   args.client_id,
                "arch":        arch,
                "dataset":     dataset,
                "num_samples": num_samples,
            })

            # ── Step 2: Receive UCB-recommended cut layer from server ─────────
            server_msg      = recv_dict(sock)
            recommended_cut = server_msg["recommended_cut_layer"]

            # Rebuild model if cut layer changed
            if recommended_cut != current_cut:
                log.info(f"  UCB changed cut: {current_cut} → {recommended_cut}")
                current_cut  = recommended_cut
                client_model = get_client_model(arch, current_cut).to(device)
                optimizer    = optim.Adam(client_model.parameters(), lr=args.lr)

            # Send actual cut layer + CORRECT in_channels (after model rebuild)
            send_dict(sock, {
                "actual_cut_layer": current_cut,
                "in_channels":      client_model.output_channels(),
            })

            # Receive backbone weights AFTER full handshake
            backbone_state = recv_weights(sock)

            # ── Step 3: Train one epoch ───────────────────────────────────────
            client_model.train()
            total_loss  = 0.0
            num_batches = 0

            for batch_idx, (x, y) in enumerate(train_loader):
                if args.local_steps and batch_idx >= args.local_steps:
                    break

                # Simulate straggler delay
                if delay > 0:
                    time.sleep(delay)

                x, y = x.to(device), y.to(device)

                optimizer.zero_grad()

                # Client forward pass → smashed data at cut layer
                smashed = client_model(x)

                # Send smashed data + labels to server
                send_dict(sock, {"type": "batch"})
                send_tensor(sock, smashed.detach())
                send_tensor(sock, y)

                # Receive gradient from server
                grad_smashed = recv_tensor(sock).to(device)

                # FedProx regularization on client backbone
                prox = fedprox_loss(client_model, backbone_state, FEDPROX_MU)

                # Backward: smashed grad first, then proximal term if applicable
                smashed.backward(grad_smashed)
                if prox.requires_grad:
                    prox.backward()
                optimizer.step()

                total_loss  += (grad_smashed.abs().mean().item())
                num_batches += 1

                if batch_idx % 20 == 0:
                    log.info(f"  Round {rnd} Batch {batch_idx}/{len(train_loader)}")

            # ── Step 4: Signal end of training ───────────────────────────────
            send_dict(sock, {"type": "done"})

            # ── Step 5: Send backbone-equivalent weights to server ────────────
            # We send ALL client model weights; server uses them as proxy
            # for backbone aggregation (partial FedAvg filters on server side)
            send_weights(sock, client_model.state_dict())

            log.info(f"Round {rnd} complete | "
                     f"batches={num_batches} cut={current_cut}")

        except Exception as e:
            log.error(f"Round {rnd} error: {e}", exc_info=True)
            send_dict(sock, {"type": "done"})
        finally:
            try:
                sock.close()
            except Exception:
                pass

    log.info("All rounds complete.")


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HA-SplitFed Client")
    parser.add_argument("--client_id",    type=int, required=True,
                        choices=[0, 1, 2],
                        help="0=CIFAR/ResNet, 1=MNIST/SimpleCNN, 2=SVHN/MobileNet")
    parser.add_argument("--server_host",  default="192.168.1.100",
                        help="IP address of server laptop (Linux)")
    parser.add_argument("--port",         type=int, default=SERVER_PORT)
    parser.add_argument("--num_clients",  type=int, default=3)
    parser.add_argument("--rounds",       type=int, default=20)
    parser.add_argument("--lr",           type=float, default=0.001)
    parser.add_argument("--batch_size",   type=int, default=32)
    parser.add_argument("--local_steps",  type=int, default=200,
                        help="Max batches per round. Limits round time on slow CPU devices.")
    parser.add_argument("--data_dir",     default="./data")
    args = parser.parse_args()
    run_client(args)
