"""Envoie des dossiers réels du jeu de test à l'API (/predict ou /explain/text) et mesure la latence.

Usage :
  python scripts/demo_requests.py dossiers [--url http://localhost:8000]   # 2 dossiers réels → /explain/text
  python scripts/demo_requests.py latence [-n 300]                          # p50/p95/p99 de /predict
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import httpx
import numpy as np

from credit_xai.data import FEATURES, load_credit, split

sys.stdout.reconfigure(encoding="utf-8")


def test_applications() -> tuple[list[dict], np.ndarray]:
    X, y = load_credit()
    s = split(X[FEATURES], y)
    apps = [{k: (v if isinstance(v, str) else (float(v) if k == "credit_amount" else int(v))) for k, v in r.items()}
            for _, r in s.X_test.iterrows()]
    return apps, s.y_test.to_numpy()


def dossiers(url: str) -> None:
    apps, y = test_applications()
    # un mauvais payeur réel et un bon payeur réel du jeu de test (premiers de chaque classe)
    for label, i in (("défaut réel (bad)", int(np.argmax(y == 1))), ("bon payeur réel (good)", int(np.argmax(y == 0)))):
        t0 = time.perf_counter()
        r = httpx.post(f"{url}/explain/text", json=apps[i], timeout=120)
        r.raise_for_status()
        b = r.json()
        print(f"\n=== Dossier test #{i} — {label} — {(time.perf_counter() - t0) * 1000:.0f} ms")
        print("Entrée :", json.dumps(apps[i], ensure_ascii=False))
        print(f"Probabilité {b['probability']:.3f} | seuil {b['threshold']:.3f} | décision {b['decision']} "
              f"| base {b['base_value']:.3f} | v{b['model_version']} run {b['run_id'][:8]}")
        for f in b["top3"]:
            print(f"  {f['feature']:<22} = {f['value']!s:<32} {f['contribution']:+.3f}  {f['effect']}")
        print(f"Fidélité : {b.get('fidelity')}")
        print(f"Texte [{b['source']}{' / ' + b['llm_model'] if b['llm_model'] else ''}] : {b['text']}")


def latence(url: str, n: int) -> None:
    apps, _ = test_applications()
    with httpx.Client(base_url=url, timeout=10) as c:
        for a in apps[:10]:
            c.post("/predict", json=a)  # échauffement
        client_ms, server_ms = [], []
        for i in range(n):
            t0 = time.perf_counter()
            r = c.post("/predict", json=apps[i % len(apps)])
            client_ms.append((time.perf_counter() - t0) * 1000)
            server_ms.append(float(r.headers["X-Process-Time-ms"]))
    for name, v in (("client (aller-retour HTTP)", client_ms), ("serveur (X-Process-Time-ms)", server_ms)):
        p50, p95, p99 = np.percentile(v, [50, 95, 99])
        print(f"/predict n={n} {name:<28} p50 {p50:6.1f} ms | p95 {p95:6.1f} ms | p99 {p99:6.1f} ms "
              f"| max {max(v):6.1f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dossiers", "latence"])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=300)
    a = ap.parse_args()
    dossiers(a.url) if a.mode == "dossiers" else latence(a.url, a.n)
