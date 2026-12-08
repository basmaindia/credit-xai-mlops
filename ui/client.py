"""Client de l'API et fonctions pures de l'interface de démo (testables sans Streamlit).

L'interface ne réimplémente rien du modèle : les variables, leurs modalités et leurs bornes viennent du schéma
OpenAPI de l'API (`/openapi.json`), la prédiction, les SHAP et le texte viennent de `/predict` / `/explain/text`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

EXAMPLES_PATH = Path(__file__).with_name("examples.json")
INCREASE = "augmente le risque"
RISK_UP_COLOR = "#c62828"    # rouge : le facteur augmente le risque de défaut
RISK_DOWN_COLOR = "#2e7d32"  # vert : le facteur le diminue


@dataclass(frozen=True)
class FieldSpec:
    name: str
    title: str
    kind: str  # "category" | "int" | "float"
    options: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    help: str | None = None


def fields_from_openapi(openapi: dict, schema_name: str = "CreditApplication") -> list[FieldSpec]:
    """Champs du formulaire, dans l'ordre du schéma de l'API (modalités = `enum`, bornes = min/max)."""
    schema = openapi["components"]["schemas"][schema_name]
    out = []
    for name, prop in schema["properties"].items():
        if "enum" in prop:
            kind = "category"
        else:
            kind = "int" if prop.get("type") == "integer" else "float"
        minimum = prop.get("minimum", prop.get("exclusiveMinimum"))
        out.append(FieldSpec(name=name, title=prop.get("title", name), kind=kind, options=tuple(prop.get("enum", ())),
                             minimum=minimum, maximum=prop.get("maximum"), help=prop.get("description")))
    return out


def load_examples(path: Path = EXAMPLES_PATH) -> list[dict]:
    """Dossiers d'exemple du jeu de test : [{id, label, application}]."""
    return json.loads(path.read_text(encoding="utf-8"))["examples"]


def factor_rows(top3: list[dict]) -> list[dict]:
    """Lignes du graphique des facteurs : libellé = variable et valeur saisie, couleur selon le sens."""
    rows = []
    for rank, f in enumerate(top3, start=1):
        value = f["value"] if isinstance(f["value"], str) else f"{f['value']:g}"
        up = f["effect"] == INCREASE
        rows.append({
            "rang": rank,
            "facteur": f"{f['label']} = {value}",
            "contribution": float(f["contribution"]),
            "sens": f["effect"],
            "couleur": RISK_UP_COLOR if up else RISK_DOWN_COLOR,
            "texte": f"{f['contribution']:+.2f}",
        })
    return rows


@dataclass(frozen=True)
class Outcome:
    """Décision du modèle confrontée à l'issue réelle d'un dossier du jeu de test (positif = défaut)."""
    code: str     # "VP" | "FP" | "VN" | "FN"
    label: str    # « vrai positif »…
    actual: str   # « défaut réel » | « bon payeur réel »
    correct: bool
    meaning: str  # conséquence métier, avec la matrice de coût du German Credit


_OUTCOMES = {
    (True, True): ("VP", "vrai positif", "défaut détecté : crédit refusé à un mauvais payeur."),
    (True, False): ("FP", "faux positif", "crédit refusé à un bon payeur (coût 1 : client perdu)."),
    (False, False): ("VN", "vrai négatif", "crédit accordé à un bon payeur."),
    (False, True): ("FN", "faux négatif", "crédit accordé à un futur défaillant (coût 5 : l'erreur la plus chère)."),
}


def outcome(decision: str, actual_default: bool) -> Outcome:
    """Classe la décision de l'API (`refus` = prédiction positive) selon l'issue réelle du dossier."""
    if decision not in ("refus", "accord"):
        raise ValueError(f"Décision inconnue : {decision}")
    code, label, meaning = _OUTCOMES[(decision == "refus", bool(actual_default))]
    return Outcome(code=code, label=label, actual="défaut réel" if actual_default else "bon payeur réel",
                   correct=code in ("VP", "VN"), meaning=meaning)


def same_application(values: dict, application: dict) -> bool:
    """Le formulaire soumis est-il exactement le dossier d'exemple (sinon son issue réelle ne s'applique plus) ?"""
    if values.keys() != application.keys():
        return False
    for k, v in application.items():
        if isinstance(v, str) or isinstance(values[k], str):
            if values[k] != v:
                return False
        elif abs(float(values[k]) - float(v)) > 1e-9:
            return False
    return True


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 90.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str) -> dict:
        r = httpx.get(f"{self.base_url}{path}", timeout=10)
        r.raise_for_status()
        return r.json()

    def openapi(self) -> dict:
        return self._get("/openapi.json")

    def health(self) -> dict:
        return self._get("/health")

    def predict(self, application: dict, with_text: bool) -> dict:
        """`/explain/text` (prédiction + texte du narrateur) ou `/predict` (prédiction seule)."""
        r = httpx.post(f"{self.base_url}/{'explain/text' if with_text else 'predict'}", json=application,
                       timeout=self.timeout)
        if r.status_code == 422:
            raise ValueError(f"Dossier refusé par l'API (422) : {r.json().get('detail')}")
        r.raise_for_status()
        return r.json()
