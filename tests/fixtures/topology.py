"""Synthetic v4-64 device coordinates for fake CPU devices (group F, DESIGN §3.1).

Device d -> (x, y, z) = (d % 2, 2*(d // 16) + (d // 2) % 2, (d // 4) % 4), host = d // 4: each host is a 2x2 block in
(x, y%2) at fixed (y//2, z), as on YOUR_TPU_NAME (BRIEF, M1b).
"""
from __future__ import annotations


def synthetic_coords(d: int) -> tuple[int, int, int]:
    return (d % 2, 2 * (d // 16) + (d // 2) % 2, (d // 4) % 4)


def synthetic_host(d: int) -> int:
    return d // 4


def topology(n: int = 32) -> list[dict]:
    return [{"id": d, "coords": synthetic_coords(d), "host": synthetic_host(d)} for d in range(n)]
