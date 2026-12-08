"""Interface de démo Streamlit : un dossier de crédit → probabilité de défaut, décision, top-3 SHAP, explication.

Consomme l'API existante (aucune logique de modèle ici) : formulaire construit depuis /openapi.json, prédiction et
explications via /explain/text (ou /predict si le texte n'est pas demandé).

Lancement (l'API doit tourner, par ex. `uvicorn app:app --port 8000`) :
    streamlit run ui/streamlit_app.py
Variable d'environnement : CREDIT_API_URL (défaut http://127.0.0.1:8000).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:  # `streamlit run` n'ajoute que ui/ au chemin
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ui.client import (  # noqa: E402
    RISK_DOWN_COLOR,
    RISK_UP_COLOR,
    ApiClient,
    FieldSpec,
    factor_rows,
    fields_from_openapi,
    load_examples,
    outcome,
    same_application,
)

DEFAULT_API_URL = os.getenv("CREDIT_API_URL", "http://127.0.0.1:8000")
# couleur du badge : juste → vert ; faux positif (client perdu, coût 1) → orange ; faux négatif (coût 5) → rouge
OUTCOME_COLORS = {"VP": "green", "VN": "green", "FP": "orange", "FN": "red"}

st.set_page_config(page_title="Risque de défaut — démo XAI", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def api_schema(base_url: str) -> list[FieldSpec]:
    return fields_from_openapi(ApiClient(base_url).openapi())


def field_widget(spec: FieldSpec, value, key: str):
    if spec.kind == "category":
        index = spec.options.index(value) if value in spec.options else 0
        return st.selectbox(spec.title, spec.options, index=index, key=key, help=spec.help)
    if spec.kind == "int":
        return st.number_input(spec.title, min_value=int(spec.minimum), max_value=int(spec.maximum),
                               value=int(value), step=1, key=key, help=spec.help)
    return st.number_input(spec.title, min_value=0.0, max_value=float(spec.maximum), value=float(value),
                           step=100.0, key=key, help=spec.help)


def factor_chart(top3: list[dict]) -> alt.Chart:
    data = pd.DataFrame(factor_rows(top3))
    color = alt.Color("sens:N", title=None,
                      scale=alt.Scale(domain=["augmente le risque", "diminue le risque"],
                                      range=[RISK_UP_COLOR, RISK_DOWN_COLOR]),
                      legend=alt.Legend(orient="bottom"))
    y = alt.Y("facteur:N", sort=list(data.sort_values("rang")["facteur"]), title=None,  # rang 1 en haut
              axis=alt.Axis(labelLimit=320, labelFontSize=13))
    # marge de 20 % de chaque côté utilisé : les valeurs écrites au bout des barres ne mordent pas sur les libellés
    lo, hi = min(0.0, data["contribution"].min()), max(0.0, data["contribution"].max())
    pad = 0.2 * (hi - lo)
    x_domain = [lo - pad if lo < 0 else 0.0, hi + pad if hi > 0 else 0.0]
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=26).encode(
        x=alt.X("contribution:Q", title="Contribution SHAP (log-odds de défaut)",
                scale=alt.Scale(domain=x_domain, nice=False)),
        y=y, color=color,
        tooltip=[alt.Tooltip("facteur:N"), alt.Tooltip("contribution:Q", format="+.3f"), alt.Tooltip("sens:N")],
    )
    labels = alt.Chart(data).mark_text(dx=6, align="left", fontSize=12, color="#9e9e9e").encode(
        x=alt.X("contribution:Q"), y=y, text="texte:N"
    ).transform_filter("datum.contribution >= 0")
    labels_neg = alt.Chart(data).mark_text(dx=-6, align="right", fontSize=12, color="#9e9e9e").encode(
        x=alt.X("contribution:Q"), y=y, text="texte:N"
    ).transform_filter("datum.contribution < 0")
    rule = alt.Chart(data).mark_rule(color="#888").encode(x=alt.datum(0))
    return (bars + labels + labels_neg + rule).properties(height=alt.Step(48))  # 48 px par facteur


# --------------------------------------------------------------------------- barre latérale : API et exemples
with st.sidebar:
    st.header("API")
    base_url = st.text_input("URL de l'API", DEFAULT_API_URL)
    client = ApiClient(base_url)
    try:
        health = client.health()
        fields = api_schema(base_url)
    except Exception as e:  # API absente : on l'explique plutôt que d'afficher une trace
        st.error(f"API injoignable sur {base_url} ({type(e).__name__}).")
        st.code("uvicorn app:app --port 8000", language="bash")
        st.stop()
    st.success(f"Modèle {health['model_version']} · seuil {health['threshold']:.3f}")
    ollama = health.get("ollama", {})
    llm_state = "disponible" if ollama.get("available") else "indisponible (texte de secours)"
    if not ollama.get("enabled", True):
        llm_state = "désactivé (texte de secours)"
    st.caption(f"Narrateur LLM : {llm_state}")

    st.header("Dossier")
    examples = load_examples()
    choice = st.selectbox("Pré-remplir avec", range(len(examples)), format_func=lambda i: examples[i]["label"])
    example = examples[choice]
    with_text = st.toggle("Explication en langage naturel", value=True,
                          help="Appelle /explain/text (LLM si disponible, sinon texte de secours) au lieu de /predict")

# --------------------------------------------------------------------------- formulaire
st.title("Risque de défaut de crédit — prédiction expliquée")
st.caption("XGBoost + SHAP servis par l'API FastAPI. Les attributs sensibles (situation familiale, travailleur "
           "étranger) ne sont ni demandés ni utilisés.")

with st.form("dossier"):
    values = {}
    columns = st.columns(3)
    for i, spec in enumerate(fields):
        with columns[i % 3]:
            key = f"{example['id']}-{spec.name}"  # clé par exemple : changer d'exemple réinitialise le formulaire
            values[spec.name] = field_widget(spec, example["application"][spec.name], key=key)
    submitted = st.form_submit_button("Évaluer le dossier", type="primary")

if not submitted:
    st.info("Choisissez un dossier d'exemple ou modifiez les champs, puis cliquez sur « Évaluer le dossier ».")
    st.stop()

try:
    with st.spinner("Prédiction et explication en cours…"):
        result = client.predict(values, with_text=with_text)
except Exception as e:
    st.error(f"Échec de l'appel à l'API : {e}")
    st.stop()

# --------------------------------------------------------------------------- résultat
refused = result["decision"] == "refus"
c1, c2, c3 = st.columns(3)
c1.metric("Probabilité de défaut", f"{result['probability']:.1%}")
c2.metric("Seuil de décision", f"{result['threshold']:.3f}",
          help="Seuil de coût du German Credit : refuser à tort coûte 1, accorder à un mauvais payeur coûte 5 "
               "→ 1 / (1 + 5) ≈ 0,167.")
with c3:
    st.metric("Décision", "Refusé" if refused else "Accordé")
    # Issue réelle : connue seulement pour un dossier d'exemple soumis tel quel (champ modifié → nouveau dossier).
    if same_application(values, example["application"]):
        o = outcome(result["decision"], example["actual_default"])
        icon = ":material/check_circle:" if o.correct else ":material/error:"
        st.markdown(f":{OUTCOME_COLORS[o.code]}-badge[{icon} {o.label.capitalize()}] Issue réelle : **{o.actual}**",
                    help=f"Dossier #{example['id']} du jeu de test ({o.code}, positif = défaut) : {o.meaning}")
    else:
        o = None
        st.markdown("Issue réelle : inconnue (dossier modifié)",
                    help="Un champ a été modifié : ce n'est plus un dossier du jeu de test.")
if o is not None:
    st.caption(f"Dossier test #{example['id']} — {o.label} ({o.code}, positif = défaut) : {o.meaning}")
if refused:
    st.error(f"Crédit refusé : {result['probability']:.1%} ≥ seuil {result['threshold']:.1%}.")
else:
    st.success(f"Crédit accordé : {result['probability']:.1%} < seuil {result['threshold']:.1%}.")

st.subheader("Les 3 facteurs qui pèsent le plus (SHAP)")
st.altair_chart(factor_chart(result["top3"]), use_container_width=True)
st.caption(f"Valeur de base {result['base_value']:+.3f} log-odds ; base + somme des 18 contributions = log-odds de "
           f"la probabilité. Modèle v{result['model_version']}, run {result['run_id'][:8]}.")

if "text" in result:
    st.subheader("Explication en langage naturel")
    st.info(result["text"])
    source = {"llm": "LLM", "fallback": "texte de secours (LLM indisponible)",
              "fallback_fidelity": "texte de secours (texte du LLM rejeté par le contrôle de fidélité)"}
    detail = f" · modèle {result['llm_model']}" if result.get("llm_model") else ""
    st.caption(f"Source : `{result['source']}` — {source.get(result['source'], result['source'])}{detail}")
