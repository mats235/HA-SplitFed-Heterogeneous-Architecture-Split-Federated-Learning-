"""
simulate_sync.py — Baseline: HA-SplitFed with SYNCHRONOUS aggregation (no async)

This is the ablation baseline to compare against async straggler-tolerant aggregation.
Server waits for ALL clients before aggregating (no straggler tolerance).
Results saved to logs/sync_logs.json

Usage:
    python baselines/simulate_sync.py --rounds 20 --num_clients 3
"""

import sys
import os
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ── Override AsyncAggregator to require ALL clients BEFORE importing server ───
import common.fedprox as _fedprox_mod

_OrigAggregator = _fedprox_mod.AsyncAggregator

class SyncAggregator(_OrigAggregator):
    """Synchronous aggregator — waits for every client before aggregating."""
    def __init__(self, num_clients, min_clients=None, max_staleness=3):
        super().__init__(
            num_clients=num_clients,
            min_clients=num_clients,   # override: require ALL clients
            max_staleness=max_staleness
        )

_fedprox_mod.AsyncAggregator = SyncAggregator

# ── Override log directory BEFORE importing server ────────────────────────────
import common.config as _cfg
_cfg.LOG_DIR = os.path.join(_PROJECT_ROOT, "logs", "sync")

# ── Now import server and client ──────────────────────────────────────────────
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
log = logging.getLogger("baseline_sync")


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
    parser = argparse.ArgumentParser(description="HA-SplitFed Baseline — Synchronous Aggregation")
    parser.add_argument("--rounds",        type=int,   default=20)
    parser.add_argument("--num_clients",   type=int,   default=3)
    parser.add_argument("--batch_size",    type=int,   default=32)
    parser.add_argument("--lr",            type=float, default=0.0003)
    parser.add_argument("--local_steps",   type=int,   default=0)
    parser.add_argument("--port",          type=int,   default=9002)
    parser.add_argument("--round_timeout", type=float, default=300)
    parser.add_argument("--data_dir",      default="./data")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("BASELINE: Synchronous Aggregation (no async/straggler tolerance)")
    log.info(f"  Clients  : {args.num_clients}  |  Rounds: {args.rounds}")
    log.info(f"  Aggregation: waits for ALL {args.num_clients} clients every round")
    log.info(f"  Logs → logs/sync/round_logs.json")
    log.info("=" * 60)

    from server.server import run_server
    server_thread = threading.Thread(
        target=run_server,
        args=(make_server_args(args),),
        daemon=False,
        name="Server-Sync"
    )
    server_thread.start()
    time.sleep(2.0)

    from client.client import run_client
    client_threads = []
    for cid in range(args.num_clients):
        t = threading.Thread(
            target=run_client,
            args=(make_client_args(cid, args),),
            name=f"Client-{cid}-Sync"
        )
        client_threads.append(t)

    for t in client_threads:
        t.start()
        time.sleep(0.3)

    for t in client_threads:
        t.join()

    server_thread.join(timeout=60)
    log.info("Sync baseline complete. Check logs/sync/ for results.")


if __name__ == "__main__":
    main()
