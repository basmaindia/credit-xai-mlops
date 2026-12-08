"""Mesure du taux de fidélité du narrateur LLM, AVANT et APRÈS sa refonte, sur les dossiers du jeu de test.

AVANT : prompt d'origine (codes bruts « no checking », facteurs en une ligne, température 0,2) et contrôle
d'origine (mention + sens). APRÈS : prompt actuel (libellés métier, facteurs rédigés avec leur sens, exemple
few-shot, température 0) et contrôle actuel (mention + sens + absence de contradiction avec la valeur).
Le texte « avant » est aussi passé au contrôle actuel, pour séparer l'effet du prompt de celui du contrôle.
Même modèle Ollama pour les deux (llama3.2 par défaut).

Les prédictions viennent de l'API en processus (champion versionné, LLM désactivé) ; chaque génération est
mise en cache dans logs/narrator_eval/<variante>.jsonl (relance = reprise). Le résumé est écrit dans
rapport/figures/chiffres.json (clé narrator_eval).

Usage (Ollama démarré) : python scripts/eval_narrator.py [-n 50] [--ids 2 22]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app import create_app  # noqa: E402
from credit_xai.data import FEATURES, load_credit, split  # noqa: E402
from credit_xai.fidelity import check_fidelity  # noqa: E402
from credit_xai.narrator import OllamaNarrator, build_prompt  # noqa: E402
from credit_xai.schema import FEATURE_LABELS  # noqa: E402
from monitoring.common import champion_model_args  # noqa: E402
from monitoring.simulate import to_payload  # noqa: E402

CACHE = ROOT / "logs" / "narrator_eval"
CHIFFRES = ROOT / "rapport" / "figures" / "chiffres.json"


def _pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f} %".replace(".", ",")


def build_prompt_v1(pred: dict) -> str:
    """Prompt d'origine (commit 5bc3e6f), conservé à l'identique pour la mesure « avant »."""
    def value(v) -> str:
        return f"{v:g}" if isinstance(v, float) else str(v)

    factors = " ; ".join(
        f"{FEATURE_LABELS.get(f['feature'], f['feature'])} = {value(f['value'])} ({f['effect']})"
        for f in pred["top3"]
    )
    verdict = "refusée" if pred["decision"] == "refus" else "acceptée"
    return (
        "Tu expliques une décision de crédit à un client, en français, de façon claire et neutre.\n"
        f"Décision : demande {verdict}, risque de défaut estimé à {_pct(pred['probability'])} "
        f"(seuil de refus : {_pct(pred['threshold'], 1)}).\n"
        f"Les trois facteurs qui ont le plus pesé : {factors}.\n"
        "Consignes : UN seul paragraphe de 2 phrases au maximum, sans liste ni puces ; cite la décision puis ces "
        "trois facteurs uniquement, avec leur sens ; n'invente aucun autre facteur ni chiffre ; pas de conseil.\n"
        "Exemple de style : « Votre demande est acceptée, avec un risque de défaut estimé à 8 %. Votre épargne "
        "importante et la courte durée du crédit réduisent le risque, tandis que le montant élevé l'augmente. »\n"
        "Texte :"
    )


VARIANTS = {
    "avant": {"prompt": build_prompt_v1, "temperature": 0.2, "num_predict": 120},
    "apres": {"prompt": build_prompt, "temperature": 0.0, "num_predict": 200},
}


def predictions(ids: list[int]) -> list[dict]:
    X, y = load_credit()
    s = split(X[FEATURES], y)
    app = create_app(**champion_model_args(), log_path=str(CACHE / "predictions.jsonl"), llm_enabled=False)
    out = []
    with TestClient(app) as client:
        for i in ids:
            body = client.post("/predict", json=to_payload(s.X_test.iloc[i])).json()
            out.append({"id": i, "actual_default": bool(s.y_test.iloc[i]), "decision": body["decision"],
                        "probability": body["probability"], "threshold": body["threshold"], "top3": body["top3"]})
    return out


def run_variant(name: str, preds: list[dict], narrator: OllamaNarrator, model: str) -> list[dict]:
    cfg = VARIANTS[name]
    path = CACHE / f"{name}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["id"], r["model"], r.get("prompt_sha"))] = r
    rows = []
    for k, pred in enumerate(preds, 1):
        prompt = cfg["prompt"](pred)
        options = f"{cfg['temperature']}|{cfg['num_predict']}"
        sha = hashlib.sha256(f"{prompt}|{options}".encode()).hexdigest()[:12]  # prompt modifié → régénéré
        cached = done.get((pred["id"], model, sha))
        if cached:  # texte réutilisé, contrôles toujours recalculés avec le code actuel
            text, error, seconds = cached["text"], cached["error"], cached["seconds"]
        else:
            t = time.perf_counter()
            try:
                text = narrator._generate(prompt, model, temperature=cfg["temperature"],
                                          num_predict=cfg["num_predict"])
                error = None
            except Exception as exc:  # timeout, Ollama arrêté… : compté comme échec
                text, error = "", type(exc).__name__
            seconds = round(time.perf_counter() - t, 1)
        usable = 20 <= len(text) <= 1000
        original = check_fidelity(text, pred["top3"], check_values=False)
        strict = check_fidelity(text, pred["top3"])
        row = {"id": pred["id"], "model": model, "prompt_sha": sha, "seconds": seconds, "text": text,
               "error": error, "usable": usable, "decision": pred["decision"],
               "effects": [f["effect"] for f in pred["top3"]],
               "ok_original_check": usable and original.ok, "ok_strict_check": usable and strict.ok,
               "fidelity": strict.as_dict()}
        rows.append(row)
        if cached:
            continue
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {name} {k:>3}/{len(preds)} dossier #{pred['id']:<3} {seconds:5.1f} s  "
              f"contrôle d'origine {'ok' if row['ok_original_check'] else '--'}  "
              f"contrôle actuel {'ok' if row['ok_strict_check'] else '--'}", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    failures = Counter()
    for r in rows:
        if not r["usable"]:
            failures["inutilisable"] += 1
        for kind in ("missing", "wrong_direction", "contradictions"):
            failures[kind] += bool(r["fidelity"][kind])
    # cas difficile : au moins un facteur dont le sens va contre la décision
    hard = [r for r in rows if any((e == "diminue le risque") == (r["decision"] == "refus") for e in r["effects"])]
    return {
        "n": n,
        "rate_original_check": round(sum(r["ok_original_check"] for r in rows) / n, 3),
        "rate_strict_check": round(sum(r["ok_strict_check"] for r in rows) / n, 3),
        "n_hard": len(hard),
        "rate_strict_check_hard": round(sum(r["ok_strict_check"] for r in hard) / len(hard), 3) if hard else None,
        "failures_strict_check": dict(failures),
        "seconds_median": sorted(r["seconds"] for r in rows)[n // 2],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", type=int, default=50, help="nombre de dossiers du test (les n premiers)")
    ap.add_argument("--ids", type=int, nargs="*", help="dossiers précis (essai rapide : chiffres.json inchangé)")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    narrator = OllamaNarrator(enabled=True, timeout=args.timeout)
    models = narrator.available_models()
    if models is None:
        sys.exit("Ollama injoignable : démarrez-le (ollama serve) puis relancez.")
    model = narrator.choose_model(models)
    ids = args.ids if args.ids else list(range(args.n))
    preds = predictions(ids)
    print(f"{len(preds)} dossiers, modèle {model}")
    results = {name: run_variant(name, preds, narrator, model) for name in VARIANTS}
    for name, rows in results.items():
        print(name, json.dumps(summarize(rows), ensure_ascii=False))
    if args.ids:
        for name, rows in results.items():
            for r in rows:
                print(f"\n[{name}] #{r['id']} {r['fidelity']}\n{r['text']}")
        return
    examples = {i: {name: {"ok": next(r for r in rows if r["id"] == i)["ok_strict_check"],
                           "text": next(r for r in rows if r["id"] == i)["text"]}
                    for name, rows in results.items()}
                for i in (0, 2, 22) if i in ids}
    summary = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model,
        "dossiers": f"jeu de test, positions 0 à {args.n - 1}",
        "avant": {**summarize(results["avant"]), **{k: v for k, v in VARIANTS["avant"].items() if k != "prompt"}},
        "apres": {**summarize(results["apres"]), **{k: v for k, v in VARIANTS["apres"].items() if k != "prompt"}},
        "examples": examples,
    }
    nums = json.loads(CHIFFRES.read_text(encoding="utf-8")) if CHIFFRES.exists() else {}
    nums["narrator_eval"] = summary
    CHIFFRES.write_text(json.dumps(nums, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"→ {CHIFFRES.relative_to(ROOT)} (narrator_eval)")


if __name__ == "__main__":
    main()
