"""
comm_utils.py — Socket communication for HA-SplitFed
Handles reliable send/recv of tensors, dicts, and model weights over TCP.
Works identically on Linux (server) and Windows (client).
"""

import io
import pickle
import socket
import struct

import torch


# ── TCP keep-alive (prevents routers/firewalls dropping long connections) ────

def set_keepalive(sock: socket.socket, idle: int = 60,
                  interval: int = 10, count: int = 6):
    """Enable TCP keep-alive so long training connections are not dropped."""
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    if hasattr(socket, 'TCP_KEEPIDLE'):    # Linux
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, idle)
    if hasattr(socket, 'TCP_KEEPINTVL'):   # Linux / newer Windows
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, interval)
    if hasattr(socket, 'TCP_KEEPCNT'):     # Linux
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, count)


# ── Primitive: length-prefixed byte frames ────────────────────────────────────

def send_bytes(sock: socket.socket, data: bytes):
    """Send bytes with a 4-byte big-endian length header."""
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_bytes(sock: socket.socket) -> bytes:
    """Receive a length-prefixed byte frame."""
    length = struct.unpack(">I", _recv_exact(sock, 4))[0]
    return _recv_exact(sock, length)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket connection closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


# ── Tensor send/recv ──────────────────────────────────────────────────────────

def send_tensor(sock: socket.socket, tensor: torch.Tensor):
    buf = io.BytesIO()
    torch.save(tensor.detach().cpu(), buf)
    send_bytes(sock, buf.getvalue())


def recv_tensor(sock: socket.socket) -> torch.Tensor:
    return torch.load(io.BytesIO(recv_bytes(sock)), weights_only=True, map_location='cpu')


# ── Dict send/recv (configs, signals, metadata) ───────────────────────────────

def send_dict(sock: socket.socket, d: dict):
    send_bytes(sock, pickle.dumps(d))


def recv_dict(sock: socket.socket) -> dict:
    return pickle.loads(recv_bytes(sock))


# ── Model weights send/recv ───────────────────────────────────────────────────

def send_weights(sock: socket.socket, state_dict: dict):
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    send_bytes(sock, buf.getvalue())


def recv_weights(sock: socket.socket) -> dict:
    return torch.load(io.BytesIO(recv_bytes(sock)), weights_only=True, map_location='cpu')
