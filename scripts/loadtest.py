"""Load test: concurrent requests against a running API.

    uvicorn ktc.api:app --port 8000 &
    python scripts/loadtest.py --url http://127.0.0.1:8000 --key desk-secret \
        --concurrency 1 4 8 16 --requests 200 --out results/loadtest.json

Per concurrency level it reports throughput, p50/p95/p99 latency and every non-200
status by code (503 = overload protection working, 5xx otherwise = a bug).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

import httpx

TICKETS = [
    "Drucker auf Station 3 druckt nicht", "PACS lädt keine Bilder", "Passwort abgelaufen, komme nicht ins KIS",
    "WLAN auf der ITS bricht ständig ab", "Monitor flackert", "VPN Verbindung im Homeoffice klappt nicht",
    "Neuer Mitarbeiter braucht Zugang zum Laborsystem", "Etiketten-Drucker in der Aufnahme defekt",
    "Gesamte ZNA ohne Netzwerk", "Scanner wird nicht erkannt",
]


async def one(client: httpx.AsyncClient, url: str, key: str, results: list) -> None:
    t = time.perf_counter()
    try:
        r = await client.post(f"{url}/v1/classify", json={"text": random.choice(TICKETS)},
                              headers={"X-API-Key": key})
        code = r.status_code
    except httpx.HTTPError as e:
        code = type(e).__name__
    results.append((code, (time.perf_counter() - t) * 1000))


async def level(url: str, key: str, concurrency: int, n: int) -> dict:
    results: list = []
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=30) as client:
        async def guarded():
            async with sem:
                await one(client, url, key, results)
        t = time.perf_counter()
        await asyncio.gather(*(guarded() for _ in range(n)))
        wall = time.perf_counter() - t
    ok = sorted(ms for c, ms in results if c == 200)
    q = (lambda p: round(ok[min(len(ok) - 1, int(p * len(ok)))], 1)) if ok else (lambda p: None)
    return {"concurrency": concurrency, "requests": n, "ok": len(ok),
            "throughput_rps": round(len(ok) / wall, 1),
            "p50_ms": q(.50), "p95_ms": q(.95), "p99_ms": q(.99),
            "mean_ms": round(statistics.mean(ok), 1) if ok else None,
            "status_counts": dict(Counter(str(c) for c, _ in results))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()
    random.seed(0)
    rows = [asyncio.run(level(a.url, a.key, c, a.requests)) for c in a.concurrency]
    for r in rows:
        print(json.dumps(r))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
