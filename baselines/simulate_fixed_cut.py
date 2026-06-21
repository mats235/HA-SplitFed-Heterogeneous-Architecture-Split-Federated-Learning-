"""
simulate_fixed_cut.py — Baseline: HA-SplitFed with FIXED cut layer (no UCB)

This is the ablation baseline to compare against the UCB dynamic cut layer.
Every client always uses cut_layer=2 (fixed), regardless of performance.
Results saved to logs/fixed_cut_logs.json

Usage:
    python baselines/simulate_fixed_cut.py --rounds 20 --num_clients 3
"""

import sys
import os
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ── Override UCBRegistry BEFORE importing server ──────────────────────────────
import common.ucb_cut_layer as _ucb_mod
from common.config import MAX_CUT_LAYERS

class FixedCutRegistry:
    """Always returns the middle cut layer — no exploration or UCB logic."""
    _FIXED = {"resnet": 2, "mobilenet": 2, "simplecnn": 1}

    def register(self, client_id, arch):
        pass

    def select(self, client_id):
        # We store arch per client when registered; use a simple lookup
        return self._cuts.get(client_id, 2)

    def update(self, client_id, cut_layer, round_time, loss, accuracy=0.0):
        pass

    def summary(self):
        return [{"client_id": cid, "fixed_cut": cut}
                for cid, cut in self._cuts.items()]

    def __init__(self):
        self._cuts = {}
        self._arch = {}

    def register(self, client_id, arch):
        self._arch[client_id] = arch
        self._cuts[client_id] = self._FIXED.get(arch, 2)

    def select(self, client_id):
        return self._cuts.get(client_id, 2)

_ucb_mod.UCBRegistry = FixedCutRegistry

# ── Override log directory BEFORE importing server ────────────────────────────
import common.config as _cfg
_cfg.LOG_DIR = os.path.join(_PROJECT_ROOT, "logs", "fixed_cut")

# ── Now import server and client (they pick up the patched versions) ──────────
import argparse
import logging
import threading
import time
import types

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("baseline_fixed_cut")


def make_server_args(args):
    a = types.SimpleNamespace()
    a.host          = "127.0.0.1"
    a.port          = args.port
    a.num_clients   = args.num_clients
    a.rounds        = args.rounds
    a.lr            = args.lr
    a.round_timeout = args.round_timeout
    a.data_dir      = args.data_dir
    return a


def make_client_args(client_id, args):
    a = types.SimpleNamespace()
    a.client_id   = client_id
    a.server_host = "127.0.0.1"
    a.port        = args.port
    a.num_clients = args.num_clients
    a.rounds      = args.rounds
    a.lr          = args.lr
    a.batch_size  = args.batch_size
    a.local_steps = args.local_steps
    a.data_dir    = args.data_dir
    return a


def main():
    parser = argparse.ArgumentParser(description="HA-SplitFed Baseline — Fixed Cut Layer")
    parser.add_argument("--rounds",        type=int,   default=20)
    parser.add_argument("--num_clients",   type=int,   default=3)
    parser.add_argument("--batch_size",    type=int,   default=32)
    parser.add_argument("--lr",            type=float, default=0.0003)
    parser.add_argument("--local_steps",   type=int,   default=0)
    parser.add_argument("--port",          type=int,   default=9001)
    parser.add_argument("--round_timeout", type=float, default=300)
    parser.add_argument("--data_dir",      default="./data")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("BASELINE: Fixed Cut Layer (no UCB)")
    log.info(f"  Clients  : {args.num_clients}  |  Rounds: {args.rounds}")
    log.info(f"  Fixed cuts: resnet=2, mobilenet=2, simplecnn=1")
    log.info(f"  Logs → logs/fixed_cut/round_logs.json")
    log.info("=" * 60)

    from server.server import run_server
    server_thread = threading.Thread(
        target=run_server,
        args=(make_server_args(args),),
        daemon=False,
        name="Server-FixedCut"
    )
    server_thread.start()
    time.sleep(2.0)

    from client.client import run_client
    client_threads = []
    for cid in range(args.num_clients):
        t = threading.Thread(
            target=run_client,
            args=(make_client_args(cid, args),),
            name=f"Client-{cid}-FixedCut"
        )
        client_threads.append(t)

    for t in client_threads:
        t.start()
        time.sleep(0.3)

    for t in client_threads:
        t.join()

    server_thread.join(timeout=60)
    log.info("Fixed-cut baseline complete. Check logs/fixed_cut/ for results.")


if __name__ == "__main__":
    main()
