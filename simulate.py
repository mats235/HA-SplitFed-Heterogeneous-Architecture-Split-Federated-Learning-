"""
simulate.py — Single-machine simulation of HA-SplitFed
Run this on ONE machine to test everything before deploying to 2 laptops.
Launches server + all clients as threads.

Usage:
    python simulate.py --rounds 10 --num_clients 3
"""

import argparse
import logging
import os
import sys
import threading
import time
import types

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("simulate")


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
    a.local_steps = args.local_steps  # 0 = run all batches (simulation default)
    a.data_dir    = args.data_dir
    return a


def main():
    parser = argparse.ArgumentParser(description="HA-SplitFed Simulator")
    parser.add_argument("--rounds",        type=int,   default=50)
    parser.add_argument("--num_clients",   type=int,   default=3)
    parser.add_argument("--batch_size",    type=int,   default=32)
    parser.add_argument("--lr",            type=float, default=0.0003)
    parser.add_argument("--local_steps",   type=int,   default=0,
                        help="Max batches per round per client. 0 = all batches.")
    parser.add_argument("--port",          type=int,   default=9000)
    parser.add_argument("--round_timeout", type=float, default=300)
    parser.add_argument("--data_dir",      default="./data")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("HA-SplitFed Simulation")
    log.info(f"  Clients  : {args.num_clients}")
    log.info(f"  Rounds   : {args.rounds}")
    log.info(f"  Port     : {args.port}")
    log.info("  Client 0 : CIFAR-10  | ResNet-8    | fast")
    log.info("  Client 1 : MNIST     | SimpleCNN   | slow")
    log.info("  Client 2 : SVHN      | MobileNet   | medium")
    log.info("  UCB      : dynamic cut layer selection ON")
    log.info("  FedProx  : partial backbone aggregation ON")
    log.info("  Async    : straggler-tolerant aggregation ON")
    log.info("=" * 60)

    # ── Launch server ─────────────────────────────────────────────────────────
    from server.server import run_server
    server_thread = threading.Thread(
        target=run_server,
        args=(make_server_args(args),),
        daemon=False,   # non-daemon so Python waits for clean shutdown
        name="Server"
    )
    server_thread.start()
    time.sleep(2.0)  # wait for server to bind

    # ── Launch clients ────────────────────────────────────────────────────────
    from client.client import run_client
    client_threads = []
    for cid in range(args.num_clients):
        t = threading.Thread(
            target=run_client,
            args=(make_client_args(cid, args),),
            name=f"Client-{cid}"
        )
        client_threads.append(t)

    for t in client_threads:
        t.start()
        time.sleep(0.3)  # slight stagger so server handles them cleanly

    for t in client_threads:
        t.join()

    # Wait for server to finish writing final logs before Python exits
    server_thread.join(timeout=60)

    log.info("\nSimulation complete. Check ./logs/ for results.")


if __name__ == "__main__":
    main()
