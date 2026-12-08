"""Mesure du taux de fidélité du narrateur LLM, par version, sur les dossiers du jeu de test.

Versions (même modèle Ollama, llama3.2 par défaut) :
- v1 « avant » : prompt d'origine (codes bruts « no checking », facteurs en une ligne, température 0,2) ;
- v2 : libellés métier, facteurs rédigés avec leur sens, exemple few-shot, température 0, texte libre ;
- v3 (actuelle) : génération structurée — phrase de décision écrite par le code, UNE phrase par facteur en JSON,
  chaque phrase contrôlée isolément (toute phrase ou clause ajoutée est rejetée).
v1 et v2 sont figées ici à l'identique (mêmes prompts, mêmes options, dont les séquences d'arrêt) pour que les
mesures restent comparables et que le cache reste valable.

Deux ensembles de dossiers, rapportés séparément :
- « réglage » : positions 0 à 49 du test, qui ont servi à mettre au point les prompts et le contrôle ;
- « non vus » : positions 50 à 199, jamais regardées pendant la mise au point (mesure hors échantillon) ;
  seule la v3 (servie) y est mesurée.

Chaque texte reçoit le contrôle d'origine (mention + sens) et le contrôle renforcé (+ non-contradiction avec la
valeur ; + structure pour v3). Prédictions : API en processus (champion versionné, LLM désactivé). Générations en
cache dans logs/narrator_eval/<version>.jsonl (relance = reprise ; contrôles toujours recalculés). Résumé dans
rapport/figures/chiffres.json (clé narrator_eval).

Usage (Ollama démarré) : python scripts/eval_narrator.py [--sets reglage non_vus] [--ids 2 22 --variants v3]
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
from credit_xai.narrator import RESPONSE_SCHEMA, OllamaNarrator, build_prompt, compose, factor_phrase  # noqa: E402
from credit_xai.schema import FEATURE_LABELS  # noqa: E402
from monitoring.common import champion_model_args  # noqa: E402
from monitoring.simulate import to_payload  # noqa: E402

CACHE = ROOT / "logs" / "narrator_eval"
CHIFFRES = ROOT / "rapport" / "figures" / "chiffres.json"
SETS = {"reglage": range(0, 50), "non_vus": range(50, 200)}
STOP_V1_V2 = ["\n\n", "\n-", " : - ", "Note :", "Note:", "Remarque"]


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


def _case_v2(decision: str, probability: str, threshold: str, factors: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"- {phrase} : {effect.upper().replace(' LE RISQUE', '')} le risque"
                      for phrase, effect in factors)
    return f"Décision : demande {decision}, risque de défaut estimé à {probability} (seuil de refus : {threshold}).\n" \
           f"Facteurs, du plus important au moins important :\n{lines}\n"


FEW_SHOT_V2 = (
    _case_v2("refusée", "41 %", "16,7 %", [("durée du crédit de 36 mois", "augmente le risque"),
                                            ("pas d'épargne connue", "augmente le risque"),
                                            ("propriétaire de son logement", "diminue le risque")])
    + "Texte : Votre demande est refusée, car le risque de défaut est estimé à 41 %, au-dessus du seuil de 16,7 %. "
    "La durée du crédit de 36 mois augmente le risque et l'absence d'épargne connue augmente aussi le risque, "
    "tandis que le fait d'être propriétaire de votre logement diminue le risque.\n"
)


def build_prompt_v2(pred: dict) -> str:
    """Prompt v2 (commit 9343f5b, texte libre), conservé à l'identique."""
    verdict = "refusée" if pred["decision"] == "refus" else "acceptée"
    case = _case_v2(verdict, _pct(pred["probability"]), _pct(pred["threshold"], 1),
                    [(factor_phrase(f), f["effect"]) for f in pred["top3"]])
    return (
        "Tu expliques une décision de crédit à un client, en français, de façon claire et neutre.\n"
        "Consignes :\n"
        "1. Commence par « Votre demande est acceptée » ou « Votre demande est refusée », puis le risque estimé.\n"
        "2. Reprends TOUS les facteurs fournis, dans l'ordre, sans en oublier ni en ajouter aucun.\n"
        "3. Pour chaque facteur, écris explicitement « augmente le risque » ou « diminue le risque », exactement "
        "comme indiqué ; n'inverse jamais un sens.\n"
        "4. Un facteur peut DIMINUER le risque même si la demande est refusée (et l'AUGMENTER même si elle est "
        "acceptée) : dis-le tel quel. Utilise « tandis que » seulement avant un facteur de sens opposé au "
        "précédent.\n"
        "5. Reprends la description de chaque facteur telle quelle, négations comprises (« pas de compte "
        "courant » signifie que le client n'a pas de compte : ne parle ni de son compte ni de son solde) ; "
        "n'invente aucun chiffre ni commentaire ; pas de conseil ; un seul paragraphe de 2 ou 3 phrases, "
        "sans liste.\n\n"
        f"Exemple\n{FEW_SHOT_V2}\n"
        f"À toi\n{case}Texte :"
    )


VARIANTS = {  # cache : nom de fichier historique (avant.jsonl, apres.jsonl = v2)
    "avant": {"prompt": build_prompt_v1, "temperature": 0.2, "num_predict": 120, "stop": STOP_V1_V2,
              "structured": False, "cache": "avant"},
    "v2": {"prompt": build_prompt_v2, "temperature": 0.0, "num_predict": 200, "stop": STOP_V1_V2,
           "structured": False, "cache": "apres"},
    "v3": {"prompt": build_prompt, "temperature": 0.0, "num_predict": 250, "stop": None,
           "structured": True, "cache": "v3"},
}
PLAN = {"reglage": ["avant", "v2", "v3"], "non_vus": ["v3"]}  # non vus : v3 seule (v1 et v2 non re-mesurées)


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


def run_variant(name: str, preds: list[dict], narrator: OllamaNarrator, model: str,
                cache_only: bool = False) -> list[dict]:
    cfg = VARIANTS[name]
    path = CACHE / f"{cfg['cache']}.jsonl"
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
        if cache_only and not cached:  # évaluation interrompue : seuls les dossiers déjà générés comptent
            continue
        if cached:  # génération réutilisée, contrôles toujours recalculés avec le code actuel
            raw, error, seconds = cached.get("raw", cached["text"]), cached["error"], cached["seconds"]
        else:
            t = time.perf_counter()
            try:
                raw = narrator._generate(prompt, model, temperature=cfg["temperature"],
                                         num_predict=cfg["num_predict"], stop=cfg["stop"],
                                         fmt=RESPONSE_SCHEMA if cfg["structured"] else None)
                error = None
            except Exception as exc:  # timeout, Ollama arrêté… : compté comme échec
                raw, error = "", type(exc).__name__
            seconds = round(time.perf_counter() - t, 1)
        if cfg["structured"]:
            text, strict = compose(pred, raw)
            usable = bool(raw)
        else:
            text = raw
            strict = check_fidelity(text, pred["top3"])
            usable = 20 <= len(text) <= 1000
        original = check_fidelity(text, pred["top3"], check_values=False)
        row = {"id": pred["id"], "model": model, "prompt_sha": sha, "seconds": seconds, "raw": raw, "text": text,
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
              f"contrôle renforcé {'ok' if row['ok_strict_check'] else '--'}", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    failures = Counter()
    for r in rows:
        if not r["usable"]:
            failures["inutilisable"] += 1
        for kind in ("missing", "wrong_direction", "contradictions", "structure"):
            failures[kind] += bool(r["fidelity"].get(kind))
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
    ap.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS))
    ap.add_argument("--ids", type=int, nargs="*", help="dossiers précis (essai rapide : chiffres.json inchangé)")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--cache-only", action="store_true",
                    help="aucune génération : résume les dossiers déjà en cache (évaluation interrompue)")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    narrator = OllamaNarrator(enabled=True, timeout=args.timeout)
    models = narrator.available_models()
    if models is None:
        sys.exit("Ollama injoignable : démarrez-le (ollama serve) puis relancez.")
    model = narrator.choose_model(models)

    if args.ids:  # essai rapide (sur des dossiers de réglage uniquement, pour ne pas regarder les non vus)
        assert all(i in SETS["reglage"] for i in args.ids), "essais réservés aux dossiers de réglage (0 à 49)"
        preds = predictions(args.ids)
        for name in args.variants:
            rows = run_variant(name, preds, narrator, model)
            print(name, json.dumps(summarize(rows), ensure_ascii=False))
            for r in rows:
                print(f"\n[{name}] #{r['id']} {r['fidelity']}\n{r['text']}")
        return

    all_ids = sorted({i for s in args.sets for i in SETS[s]})
    preds = {p["id"]: p for p in predictions(all_ids)}
    print(f"{len(preds)} dossiers, modèle {model}")
    summary = {"date": datetime.now(UTC).isoformat(timespec="seconds"), "model": model,
               "sets": {s: f"jeu de test, positions {SETS[s].start} à {SETS[s].stop - 1}" for s in args.sets},
               "variants": {k: {o: v[o] for o in ("temperature", "num_predict", "structured")}
                            for k, v in VARIANTS.items()}}
    rows_by = {}
    for s in args.sets:  # réglage d'abord, puis non vus
        for name in PLAN[s]:
            if name in args.variants:
                rows = run_variant(name, [preds[i] for i in SETS[s]], narrator, model, args.cache_only)
                rows_by[(s, name)] = rows
                summary.setdefault(s, {})[name] = summarize(rows)
                print(s, name, json.dumps(summary[s][name], ensure_ascii=False), flush=True)
    summary["examples"] = {i: {name: {"ok": r["ok_strict_check"], "text": r["text"]}
                               for (s, name), rows in rows_by.items() for r in rows if r["id"] == i}
                           for i in (0, 2, 22)}
    nums = json.loads(CHIFFRES.read_text(encoding="utf-8")) if CHIFFRES.exists() else {}
    nums["narrator_eval"] = summary
    CHIFFRES.write_text(json.dumps(nums, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"→ {CHIFFRES.relative_to(ROOT)} (narrator_eval)")


if __name__ == "__main__":
    main()
