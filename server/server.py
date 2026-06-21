"""
server.py — HA-SplitFed Server (run on Linux powerful laptop)

Handles:
  1. Multi-head server — one head per client architecture
  2. UCB-based cut layer recommendation per client
  3. Async aggregation with straggler tolerance
  4. Partial FedProx on shared backbone only
  5. Per-round evaluation and logging

Usage (Linux):
    python3 server/server.py --num_clients 3 --rounds 20
"""

import argparse
import json
import logging
import os
import socket
import sys
import threading
import time

import torch
import torch.nn as nn
import torch.optim as optim

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from common.comm_utils   import (recv_dict, recv_tensor, recv_weights,
                                  send_dict, send_tensor, send_weights,
                                  set_keepalive)
from common.config       import (CLIENT_CONFIGS, DATA_DIR, LOG_DIR, NUM_CLASSES,
                                  SAVE_EVERY_N_ROUNDS, SERVER_HOST,
                                  SERVER_PORT, SHARED_EMBEDDING_DIM,
                                  FEDPROX_MU)
from common.data_utils   import get_test_loader
from common.fedprox      import AsyncAggregator
from common.models       import MultiHeadServer, get_client_model
from common.ucb_cut_layer import UCBRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SERVER] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("server")


# ═══════════════════════════════════════════════════════════════════════════════
#  Per-client connection handler
# ═══════════════════════════════════════════════════════════════════════════════

class ClientHandler(threading.Thread):
    """
    Handles one client connection per round.
    Runs in its own thread — multiple clients train in parallel.
    """

    def __init__(self, conn, addr, client_id,
                 server_model, optimizer, criterion,
                 ucb_registry, result_store,
                 server_lock, done_event, device):
        super().__init__(daemon=True)
        self.conn          = conn
        self.addr          = addr
        self.client_id     = client_id
        self.server_model  = server_model
        self.optimizer     = optimizer
        self.criterion     = criterion
        self.ucb           = ucb_registry
        self.result_store  = result_store
        self.lock          = server_lock
        self.done_event    = done_event
        self.device        = device

    def run(self):
        try:
            # ── Step 1: Receive initial handshake (arch/dataset, no in_channels yet)
            info = recv_dict(self.conn)
            cid         = info["client_id"]  # use client's own id, not connection order
            arch        = info["arch"]
            dataset     = info["dataset"]
            num_samples = info["num_samples"]

            # ── Step 2: Register UCB, select cut layer, send to client ───────
            with self.lock:
                self.ucb.register(cid, arch)

            recommended_cut = self.ucb.select(cid)
            send_dict(self.conn, {"recommended_cut_layer": recommended_cut})

            # ── Step 3: Receive actual cut + correct in_channels from client ─
            ack         = recv_dict(self.conn)
            actual_cut  = ack["actual_cut_layer"]
            in_channels = ack["in_channels"]

            log.info(f"Client {cid} | arch={arch} dataset={dataset} "
                     f"samples={num_samples} in_ch={in_channels} "
                     f"UCB recommended={recommended_cut} actual={actual_cut}")

            # ── Step 4: Register/update server head with correct in_channels ─
            with self.lock:
                self.server_model.register_head(arch, in_channels)
                self.server_model.heads[arch].to(self.device)
                # Critical: add new head's parameters to optimizer so they train.
                # Without this, heads stay at random init and never learn.
                known_ids = {id(p) for grp in self.optimizer.param_groups
                             for p in grp['params']}
                new_params = [p for p in self.server_model.heads[arch].parameters()
                              if id(p) not in known_ids]
                if new_params:
                    self.optimizer.add_param_group({'params': new_params})

            # ── Step 5: Send backbone weights to client ───────────────────────
            with self.lock:
                backbone_state = self.server_model.get_backbone_state()
            send_weights(self.conn, backbone_state)

            # ── Step 6: Training loop ────────────────────────────────────────
            round_start   = time.time()
            total_loss    = 0.0
            num_batches   = 0

            while True:
                signal = recv_dict(self.conn)
                if signal["type"] == "done":
                    break

                # Receive smashed data + labels
                smashed = recv_tensor(self.conn).to(self.device)
                labels  = recv_tensor(self.conn).to(self.device)

                smashed.requires_grad_(True)

                # Forward through correct head + backbone
                with self.lock:
                    self.optimizer.zero_grad()
                    logits = self.server_model(smashed, arch)
                    loss   = self.criterion(logits, labels)
                    loss.backward()
                    self.optimizer.step()

                total_loss  += loss.item()
                num_batches += 1

                # Send gradient back to client for backprop
                send_tensor(self.conn, smashed.grad.detach().cpu())

            round_time = time.time() - round_start
            avg_loss   = total_loss / max(num_batches, 1)

            # ── Step 7: Receive client backbone weights for aggregation ──────
            client_backbone = recv_weights(self.conn)

            # ── Step 8: Update UCB with round results ────────────────────────
            self.ucb.update(cid, actual_cut, round_time, avg_loss)

            # ── Step 9: Store results for aggregation ────────────────────────
            with self.lock:
                self.result_store[cid] = {
                    "backbone_weights": client_backbone,
                    "num_samples":      num_samples,
                    "avg_loss":         avg_loss,
                    "round_time":       round_time,
                    "arch":             arch,
                    "cut_layer":        actual_cut,
                }

            log.info(f"Client {cid} | loss={avg_loss:.4f} "
                     f"time={round_time:.1f}s cut={actual_cut}")

        except Exception as e:
            log.error(f"Client {cid} error: {e}", exc_info=True)
        finally:
            try:
                self.conn.close()
            except Exception:
                pass
            self.done_event.set()  # signal this client is finished


# ═══════════════════════════════════════════════════════════════════════════════
#  Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_all(server_model, device, result_store, data_dir=DATA_DIR):
    """
    Evaluate on all test sets using the real client model weights from this round.
    Instantiates each client model, loads its weights, and runs the full
    client→server pipeline on the test set.
    """
    server_model.eval()
    results = {}
    dataset_of = {"resnet": "cifar10", "simplecnn": "mnist", "mobilenet": "svhn"}

    for cid, res in result_store.items():
        arch      = res["arch"]
        cut_layer = res["cut_layer"]
        dataset   = dataset_of.get(arch)
        if dataset is None or arch not in server_model.heads:
            continue

        client_model = get_client_model(arch, cut_layer).to(device)
        client_model.load_state_dict(res["backbone_weights"], strict=False)
        client_model.eval()

        loader  = get_test_loader(dataset, data_dir=data_dir)
        correct = total = 0
        with torch.no_grad():
            for x, y in loader:
                x, y    = x.to(device), y.to(device)
                smashed = client_model(x)
                logits  = server_model(smashed, arch)
                correct += (logits.argmax(1) == y).sum().item()
                total   += y.size(0)
        results[dataset] = round(correct / max(total, 1), 4)
        client_model.cpu()  # free GPU memory

    server_model.train()
    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  Main server loop
# ═══════════════════════════════════════════════════════════════════════════════

def run_server(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device} | Clients: {args.num_clients} "
             f"| Rounds: {args.rounds}")

    # Build server model
    server_model = MultiHeadServer().to(device)
    optimizer    = optim.Adam(server_model.parameters(), lr=args.lr)
    scheduler    = optim.lr_scheduler.CosineAnnealingLR(
                       optimizer, T_max=args.rounds, eta_min=1e-5)
    criterion    = nn.CrossEntropyLoss()

    # UCB registry — one UCB bandit per client
    ucb_registry = UCBRegistry()

    # Async aggregator — aggregates when at least ceil(N/2)+1 clients respond
    aggregator = AsyncAggregator(
        num_clients=args.num_clients,
        min_clients=max(1, args.num_clients // 2 + 1)
    )

    # Logging
    os.makedirs(LOG_DIR, exist_ok=True)
    round_logs = []

    # Setup socket
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind((args.host, args.port))
    srv_sock.listen(args.num_clients * 2)
    log.info(f"Listening on {args.host}:{args.port}")

    for rnd in range(1, args.rounds + 1):
        log.info(f"\n{'═'*55}")
        log.info(f"Round {rnd}/{args.rounds}")

        result_store = {}
        server_lock  = threading.Lock()
        done_events  = []
        handlers     = []

        # Accept all clients for this round
        for i in range(args.num_clients):
            conn, addr = srv_sock.accept()
            set_keepalive(conn)
            log.info(f"  Accepted client {i} from {addr}")
            done_ev = threading.Event()
            done_events.append(done_ev)

            h = ClientHandler(
                conn=conn, addr=addr, client_id=i,
                server_model=server_model,
                optimizer=optimizer, criterion=criterion,
                ucb_registry=ucb_registry,
                result_store=result_store,
                server_lock=server_lock,
                done_event=done_ev,
                device=device
            )
            handlers.append(h)

        # Start all client threads simultaneously
        for h in handlers:
            h.start()

        # Wait for all clients with timeout (straggler tolerance)
        timeout = args.round_timeout
        for ev in done_events:
            ev.wait(timeout=timeout)

        log.info(f"Round {rnd} | {len(result_store)}/{args.num_clients} "
                 f"clients completed")

        # ── Async aggregation ────────────────────────────────────────────────
        if result_store:
            for cid, res in result_store.items():
                aggregator.add_update(
                    client_id=cid,
                    backbone_weights=res["backbone_weights"],
                    num_samples=res["num_samples"],
                    client_round=rnd
                )

            if aggregator.ready():
                new_backbone, included = aggregator.aggregate()
                server_model.load_backbone_state(new_backbone)
                log.info(f"Aggregated backbone from clients: {included}")

            avg_loss = sum(r["avg_loss"] for r in result_store.values()) / len(result_store)
            avg_time = sum(r["round_time"] for r in result_store.values()) / len(result_store)

            acc = evaluate_all(server_model, device, result_store,
                               data_dir=getattr(args, "data_dir", DATA_DIR))

            log.info(f"Round {rnd} | avg_loss={avg_loss:.4f} avg_time={avg_time:.1f}s")
            acc_str = "  ".join(f"{ds}={v*100:.1f}%" for ds, v in acc.items())
            log.info(f"Round {rnd} accuracy: {acc_str}")
            log.info(f"UCB status: {ucb_registry.summary()}")

            round_logs.append({
                "round":    rnd,
                "avg_loss": round(avg_loss, 4),
                "avg_time": round(avg_time, 2),
                "clients":  len(result_store),
                "accuracy": acc,
                "ucb":      ucb_registry.summary()
            })

            # Save logs after every round so partial results are never lost
            os.makedirs(LOG_DIR, exist_ok=True)
            log_path = os.path.join(LOG_DIR, "round_logs.json")
            tmp_path = log_path + ".tmp"
            try:
                with open(tmp_path, "w") as f:
                    json.dump(round_logs, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, log_path)
            except Exception as e:
                log.error(f"Failed to save logs: {e}")

        # Decay LR each round (CosineAnnealingLR)
        scheduler.step()

        # ── Save checkpoint ──────────────────────────────────────────────────
        if rnd % SAVE_EVERY_N_ROUNDS == 0:
            ckpt = os.path.join(LOG_DIR, f"server_rnd{rnd}.pt")
            torch.save(server_model.state_dict(), ckpt)
            log.info(f"Checkpoint saved: {ckpt}")

    # ── Final save ────────────────────────────────────────────────────────────
    torch.save(server_model.state_dict(),
               os.path.join(LOG_DIR, "server_final.pt"))
    with open(os.path.join(LOG_DIR, "round_logs.json"), "w") as f:
        json.dump(round_logs, f, indent=2)

    log.info("Training complete. Logs saved to ./logs/")
    log.info(f"Final UCB summary:\n{ucb_registry.summary()}")
    srv_sock.close()


# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HA-SplitFed Server")
    parser.add_argument("--host",          default=SERVER_HOST)
    parser.add_argument("--port",          type=int, default=SERVER_PORT)
    parser.add_argument("--num_clients",   type=int, default=3)
    parser.add_argument("--rounds",        type=int, default=20)
    parser.add_argument("--lr",            type=float, default=0.001)
    parser.add_argument("--round_timeout", type=float, default=2000,
                        help="Max seconds to wait per round before aggregating stragglers")
    parser.add_argument("--data_dir",      default=DATA_DIR)
    args = parser.parse_args()
    run_server(args)
