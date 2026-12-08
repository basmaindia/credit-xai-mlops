# Prédiction explicable du risque de défaut de crédit

[![CI](https://github.com/basmaindia/credit-xai-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/basmaindia/credit-xai-mlops/actions/workflows/ci.yml)

Mini-projet du module **MLOps et Cloud computing** (ENSAM Rabat, filière INDIA). Ce système de prédiction du
risque de défaut (German Credit) couvre les trois piliers de l'XAI :

- **Explicabilité globale** : importance SHAP moyenne, consignée dans MLflow à chaque version.
- **Explicabilité locale** : l'API renvoie la probabilité, la décision **et** le top-3 des facteurs SHAP.
- **Surveillance de la dérive des explications** : PSI sur les entrées **et** sur les valeurs SHAP, avec un
  plancher de bruit bootstrap.

En ouverture XAI + GenAI, un LLM local (Ollama) reformule le top-3 en une phrase. Sa fidélité est contrôlée et
un texte de secours déterministe prend le relais si besoin.

**Stack** : XGBoost · SHAP `TreeExplainer` · MLflow 3 (tracking, registre, `mlflow.shap`) · FastAPI · Evidently +
PSI maison · GitHub Actions · Docker.

---

## Démarrage en 3 commandes

**Sans Docker** (Python 3.11, dans un environnement virtuel) :

```bash
pip install -r requirements.txt
python train.py                      # entraîne, consigne modèle + explainer + SHAP dans MLflow, alias champion
uvicorn app:app --port 8000          # API → http://127.0.0.1:8000/docs
```

**Avec Docker** (l'image entraîne et exporte le modèle pendant sa construction, sans base MLflow externe) :

```bash
git clone https://github.com/basmaindia/credit-xai-mlops.git && cd credit-xai-mlops
docker build -t credit-xai-api .
docker run -p 8000:8000 credit-xai-api
```

Autres commandes utiles :

| Objectif | Commande |
|---|---|
| Interface MLflow | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Tests | `pip install -r requirements-dev.txt` puis `pytest` et `ruff check .` |
| Validation des explications (champion versionné) | `python scripts/validate_explanations.py` |
| Invariants du dernier entraînement | `python scripts/check_training.py` |
| Monitoring (3 scénarios, champion versionné) | `python -m monitoring.simulate`, puis `python -m monitoring.evidently_report`, puis `python -m monitoring.psi_report` (ajouter `--registry` pour le champion du registre MLflow) |
| API sur le champion versionné, sans `train.py` | `$env:MODEL_URI="models/champion/model"; $env:MODEL_REGISTRY_INFO="models/champion/registry_info.json"; uvicorn app:app --port 8000` |
| Démo LLM (Windows, Ollama) | `powershell -File scripts/demo_llm.ps1` |

### Interface de démo (Streamlit)

Une petite interface, [`ui/streamlit_app.py`](ui/streamlit_app.py), consomme l'API sans dupliquer la logique du
modèle :

- le formulaire des 18 variables est construit depuis `/openapi.json` (modalités et bornes du schéma de l'API) ;
- la prédiction, les SHAP et le texte viennent de `/explain/text`.

Elle affiche :

- la probabilité de défaut, le seuil (0,167) et la décision accordé / refusé ;
- les 3 facteurs SHAP en barres, en rouge s'ils augmentent le risque et en vert s'ils le diminuent ;
- l'explication en langage naturel et sa source (`llm`, `fallback` ou `fallback_fidelity`).
- pour un dossier d'exemple soumis tel quel, son issue réelle à côté de la décision, avec un badge :
  vrai positif, faux positif, vrai négatif ou faux négatif (positif = défaut). Dès qu'un champ est
  modifié, l'issue réelle est affichée comme inconnue.

Le formulaire est pré-rempli avec des dossiers du jeu de test, choisis pour couvrir les quatre cas avec le
champion v4 :

| Dossier | Issue réelle | Décision | Cas |
|---|---|---|---|
| #0 | bon payeur | refus (47,8 %) | faux positif |
| #1 | bon payeur | accord (5,3 %) | vrai négatif |
| #2 | défaut | refus (66,8 %) | vrai positif |
| #4 | défaut | refus (34,7 %) | vrai positif |
| #22 | défaut | accord (4,2 %) | faux négatif, l'erreur la plus coûteuse (coût 5) |
Streamlit a son propre fichier de dépendances et n'entre pas dans l'image Docker de l'API.

```bash
pip install -r requirements-ui.txt
uvicorn app:app --port 8000                # l'API doit tourner (autre terminal)
streamlit run ui/streamlit_app.py          # → http://localhost:8501
```

L'URL de l'API se règle avec `CREDIT_API_URL` (défaut `http://127.0.0.1:8000`) ou dans la barre latérale.

### Reproductibilité : un champion versionné

Le modèle XGBoost entraîné par `train.py` n'est **pas identique sous Windows et sous Linux**, avec pourtant les
mêmes données, la même graine et les mêmes versions. Les tirages `subsample` / `colsample` passent par la
bibliothèque standard C++, dont l'implémentation diffère d'un système à l'autre. Les performances restent proches,
mais les explications changent : sur le modèle Linux, l'ordre des importances SHAP n'est pas le même.

Le champion v4 est donc **figé dans [`models/champion/`](models/champion/)**, soit environ 1,3 Mo produits par
`scripts/export_model.py`. Le dossier contient :

- le pyfunc (pipeline et `TreeExplainer`) ;
- `registry_info.json` (version, run, tags, métriques) ;
- les références du train pour le monitoring.

Les tests de monitoring, la validation des explications, le monitoring et la démo utilisent ce modèle : leurs
résultats sont identiques sur toutes les plateformes. L'entraînement reste exécuté en CI, mais on n'en vérifie que
des invariants.

---

## Architecture

```mermaid
flowchart LR
    D[(German Credit<br/>OpenML)] --> T[train.py<br/>XGBoost + CV 5 plis<br/>seuil de coût]
    T --> S[SHAP TreeExplainer<br/>additivité vérifiée]
    S --> R[(MLflow<br/>tracking + registre)]
    T --> R
    R -->|"pyfunc credit-risk@champion<br/>(pipeline + explainer liés)"| A[FastAPI<br/>/predict · /explain/text · /health]
    A -->|JSONL : entrées + SHAP| L[(logs/)]
    L --> M[monitoring/<br/>PSI entrées + PSI SHAP<br/>plancher bootstrap · Evidently]
    R -->|référence du train| M
    M -->|run credit-risk-monitoring<br/>tags sur la version| R
    A -.->|top-3 uniquement| O[Ollama local<br/>+ contrôle de fidélité]
```

**Un seul artefact de service.** Le modèle enregistré `credit-risk` est un pyfunc MLflow. Il embarque le
pipeline (encodeur ordinal + XGBoost) **et** son `TreeExplainer`, tous deux liés par construction. Son `predict`
renvoie la probabilité, la décision, les SHAP et le top-3. Au démarrage, l'API refuse de se lancer si l'un de ces
contrôles échoue :

- le type de l'explainer ;
- l'additivité sur une prédiction de préchauffage ;
- les variables ;
- la cohérence `run_id` / version / seuil avec le registre.

Pourquoi ne pas utiliser `mlflow.shap.load_explainer` ? shap 0.50 et 0.51 ne relisent plus un `TreeExplainer`
sauvegardé (`Unsupported encoder type found: None`), et shap ≤ 0.49 est incompatible avec XGBoost 3. L'explainer
est donc sérialisé avec cloudpickle dans le pyfunc. `mlflow.shap.log_explainer` est conservé pour la
traçabilité, et un test `xfail(strict=True)` documente le bug : il signalera sa correction.

---

## API

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/predict` | Probabilité de défaut, décision au seuil de coût, top-3 SHAP, SHAP complets, version du modèle |
| `POST` | `/explain/text` | Idem + phrase en français (LLM contrôlé ou texte de secours) |
| `GET` | `/health` | Version servie, seuil, résultat des contrôles modèle / explainer, état d'Ollama et taux de fidélité |

Chaque réponse porte l'en-tête `X-Process-Time-ms`, et chaque prédiction est journalisée (entrées et SHAP) pour le
monitoring. Le schéma est strict : les 18 variables sont typées, avec des modalités fermées et des bornes
numériques. Les attributs sensibles (`personal_status`, `foreign_worker`) sont refusés avec une erreur `422`.

![Swagger](docs/swagger.png)

### `POST /predict`

```json
{
  "checking_status": "<0", "duration": 6, "credit_history": "critical/other existing credit",
  "purpose": "radio/tv", "credit_amount": 1169, "savings_status": "no known savings", "employment": ">=7",
  "installment_commitment": 4, "other_parties": "none", "residence_since": 4,
  "property_magnitude": "real estate", "age": 67, "other_payment_plans": "none", "housing": "own",
  "existing_credits": 2, "job": "skilled", "num_dependents": 1, "own_telephone": "yes"
}
```

Réponse (les `shap_values` sont tronquées ici) :

```json
{
  "prediction_id": "51f6e36d259f4ebb95fe332a06177582",
  "probability": 0.0071,
  "decision": "accord",
  "threshold": 0.1667,
  "base_value": -0.8497,
  "top3": [
    {"feature": "duration", "label": "durée du crédit (mois)", "value": 6.0,
     "contribution": -1.7954, "effect": "diminue le risque"},
    {"feature": "savings_status", "label": "épargne", "value": "no known savings",
     "contribution": -0.7092, "effect": "diminue le risque"},
    {"feature": "credit_history", "label": "historique de crédit", "value": "critical/other existing credit",
     "contribution": -0.6777, "effect": "diminue le risque"}
  ],
  "shap_values": {"checking_status": 0.5990, "duration": -1.7954, "credit_amount": -0.4692, "...": "..."},
  "model_version": "4",
  "run_id": "d1ac1a0c2e8c4f3394448af890eb75b5"
}
```

Les contributions sont en log-odds, et `base_value + Σ shap_values = logit(probability)`. L'additivité se vérifie
donc directement sur la réponse.

### `POST /explain/text`

Le corps est le même que pour `/predict`, et la réponse reprend les mêmes champs, plus les suivants :

```json
{
  "text": "Demande acceptée : probabilité de défaut estimée à 1 % pour un seuil de 16,7 %. Principaux facteurs : durée du crédit (mois) « 6 » diminue le risque ; épargne « no known savings » diminue le risque ; historique de crédit « critical/other existing credit » diminue le risque.",
  "source": "fallback",
  "llm_model": null,
  "fidelity": null
}
```

Le champ `source` prend l'une de trois valeurs :

- `llm` : la phrase de décision (probabilité, seuil, décision) est écrite par le code ; le LLM ne rédige qu'une
  phrase par facteur, en JSON imposé (3 clés, aucune autre). Chaque phrase passe le contrôle de fidélité : son
  facteur cité avec le bon sens, sans contredire sa valeur (pas de « solde » pour un client sans compte courant),
  une seule phrase, rien après « … le risque ». Sur 104 dossiers du test jamais utilisés pour le réglage,
  88 % des textes le passent.
- `fallback` : LLM désactivé, absent, en erreur ou trop lent (`LLM_TIMEOUT_S`).
- `fallback_fidelity` : texte du LLM rejeté par le contrôle de fidélité.

Le LLM ne reçoit que la décision, la probabilité, le seuil et le top-3, sans contributions chiffrées.

### `GET /health`

```json
{
  "status": "ok",
  "model_uri": "models:/credit-risk@champion",
  "model_version": "4",
  "run_id": "d1ac1a0c2e8c4f3394448af890eb75b5",
  "threshold": 0.1667,
  "model_explainer_match": true,
  "checks": {
    "explainer_is_tree_explainer": true, "warmup_additivity": true, "shap_features_match_model_inputs": true,
    "registry_run_id_match": true, "registry_version_tag_match": true, "registry_threshold_tag_match": true
  },
  "ollama": {"enabled": true, "available": false, "timeout_s": 8.0, "fidelity_rate": null, "stats": {"...": "..."}}
}
```

Variables d'environnement :

| Variable | Rôle |
|---|---|
| `MODEL_URI` | Modèle servi. Par défaut `models:/credit-risk@champion`. Dans l'image, c'est le dossier du modèle exporté, accompagné de `MODEL_REGISTRY_INFO`. |
| `MLFLOW_TRACKING_URI` | Base MLflow utilisée. |
| `PREDICTION_LOG` | Fichier de journalisation des prédictions. |
| `LLM_ENABLED` | `0` dans l'image et en CI. |
| `LLM_TIMEOUT_S` | Délai maximal du LLM. |
| `OLLAMA_URL` | Adresse du serveur Ollama. |
| `OLLAMA_MODEL` | Modèle Ollama à utiliser. |

---

## Résultats clés

Les chiffres ci-dessous concernent le modèle `credit-risk` v4 (champion) : jeu de test de 200 dossiers jamais vus,
et validation croisée stratifiée en 5 plis sur les 800 autres.

| Métrique | Valeur |
|---|---|
| AUC CV 5 plis (référence de promotion) | **0,783 ± 0,031** |
| AUC test | 0,791 |
| Brier test (référence : prévalence) | 0,165 (0,210) |
| ECE test | 0,082 |
| Seuil de décision | **0,167**. C'est le seuil théorique du coût FN = 5 × FP, confirmé sur les 800 prédictions hors pli : l'optimum hors pli (0,16) n'économise que 0,5 %. |
| Coût test au seuil (contre 0,5) | 109 (149) |
| Latence `/predict` (CPU local, n = 300) | p50 ≈ 105 ms, p95 ≈ 130 ms |

**Pas de `scale_pos_weight`.** Le déséquilibre (70/30) est traité par le seuil de coût, ce qui garde des
probabilités calibrées dans l'API. Une courbe de fiabilité est consignée dans MLflow.

**Conception responsable.** `personal_status` (sexe et situation familiale) et `foreign_worker` sont retirés du
modèle. Les deux variantes ont été comparées en validation croisée sur les mêmes plis :

| Variante | AUC CV | Brier CV |
|---|---|---|
| Sans attributs sensibles (retenue) | 0,7831 | 0,1675 |
| Avec attributs sensibles | 0,7836 | 0,1702 |

Le retrait ne coûte rien de mesurable. Limite : des variables comme `age`, `job` ou `housing` peuvent encore
servir de proxys à ces attributs.

### Explicabilité globale

Variables les plus importantes (|SHAP| moyen, en log-odds) :

1. `checking_status` : 0,72
2. `duration` : 0,53
3. `credit_amount` : 0,44
4. `credit_history` : 0,36
5. `savings_status` : 0,31

![SHAP summary](docs/shap_summary.png)

### Surveillance de la dérive des explications

Trois lots de 200 dossiers, construits à partir du jeu de test, sont envoyés à l'API. Ils sont ensuite comparés à
la référence du train consignée avec le champion :

| Scénario | PSI entrée max | PSI SHAP max | Spearman des importances | Statut entrées / SHAP |
|---|---|---|---|---|
| `normal` (test tel quel) | 0,087 | 0,081 | 0,998 | stable / stable |
| `drift_important` (`duration` + 12 mois) | 4,96 | 4,00 | 0,992 | dérive / dérive |
| `drift_unimportant` (70 % des dossiers à ≥ 3 crédits) | 0,91 | 0,071 | 0,996 | dérive / **stable** |

Les seuils d'alerte reposent sur trois mécanismes.

- **Alerte au-dessus du plancher de bruit.** La règle est `PSI > max(0,25 ; p95)`, appliquée séparément aux
  entrées et aux SHAP. Le p95 est celui du PSI maximal sur 500 lots de même taille tirés de la référence, sans
  dérive. Pour n = 200, le p95 vaut 0,185 sur les entrées et 0,103 sur les SHAP, donc le seuil reste 0,25. Pour
  de petits lots, il monte automatiquement.
- **PSI SHAP « matériel ».** Les classes SHAP font au moins 0,1 log-odds de large. Sans cette largeur minimale,
  le PSI SHAP brut de `existing_credits` atteint 0,37 sur le scénario `drift_unimportant`. Ce serait une fausse
  alerte : ses contributions restent minuscules. Evidently, qui utilise le PSI brut, la signale d'ailleurs.
- **Dérive propagée par les interactions des arbres.** Décaler seulement `duration` fait aussi dériver les SHAP
  de `savings_status` (0,45), `installment_commitment` et `checking_status` (0,30), alors que leurs entrées
  n'ont pas changé.

![Heatmap PSI](monitoring/reports/psi_heatmap.png)

Chaque exécution de `psi_report` produit un run MLflow `monitoring-v<version>` dans l'expérience
`credit-risk-monitoring`. Ce run contient les métriques par scénario et par variable, les planchers, les seuils
et les rapports. Les tags `last_monitoring_*` sont posés sur la version surveillée. Le dépôt contient aussi un
exemple de rapport Evidently, qui couvre les entrées et les colonnes `shap_*` :
[`monitoring/reports/example_evidently_drift_important.html`](monitoring/reports/example_evidently_drift_important.html).

---

## Ce que chaque version consigne dans MLflow

| Catégorie | Contenu |
|---|---|
| **Modèle** | Le pyfunc `credit_risk` (pipeline + `TreeExplainer` + `config.json`), enregistré dans le registre `credit-risk` avec l'alias `champion`. Tags de version : seuil, `run_id`, versions des bibliothèques, décision de promotion. |
| **Explications** | `shap_summary.png`, `shap_importance.csv`, métriques `shap_mean_abs_<variable>`, waterfalls locales. Pour la traçabilité : `mlflow.shap.log_explainer` et le pipeline sklearn. |
| **Monitoring** | Références `shap_reference.parquet` et `inputs_reference.parquet` (train). |
| **Évaluation** | Plis de CV, prédictions hors pli, courbe coût / seuil, courbe de fiabilité, comparaison des attributs sensibles. |

La promotion tient compte des explications. Elle est **bloquée** si l'additivité SHAP échoue. Sinon, l'AUC CV du
candidat doit être au moins celle du champion moins 0,01. La corrélation de Spearman entre les importances SHAP
du candidat et du champion est consignée, avec une alerte si elle passe sous 0,8.

---

## Tests et intégration continue

`pytest` regroupe 85 tests, plus 1 `xfail` qui documente le bug SHAP.

| Domaine | Ce qui est testé |
|---|---|
| SHAP | Additivité (tolérance 1e-4) ; égalité des SHAP après rechargement du pyfunc depuis le registre. |
| API | Top-3 trié et stable ; schéma de l'API et refus des attributs sensibles. |
| Gouvernance | Règles de seuil et de promotion. |
| Dérive | PSI ≈ 0 sans dérive et > 0,25 avec dérive ; plancher de bruit ; les 3 scénarios sur le champion versionné. |
| LLM | Contrôle de fidélité (le LLM est simulé). |
| Rapports | Génération d'un rapport Evidently. |
| Export | Service du modèle exporté sans `mlflow.db`. |
| Entraînement | Invariants du modèle réentraîné : AUC CV ≥ 0,75, additivité, correspondance modèle / explainer, promotion. |
| Interface | Formulaire issu du schéma de l'API, dossiers d'exemple valides ; parcours complet de l'app Streamlit (`AppTest`) contre une API réelle. |

Le workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) enchaîne deux jobs.

1. **test** (Python 3.11 avec cache pip), dans cet ordre :
   - `ruff` ;
   - `train.py`, puis `scripts/check_training.py`, qui vérifie les invariants du modèle réentraîné ;
   - `pytest` sans Ollama ; les échecs sont publiés en annotations ;
   - `scripts/validate_explanations.py` sur le champion versionné (additivité, correspondance modèle / explainer,
     top-3, PSI des 3 scénarios) ;
   - la simulation de monitoring, avec les rapports Evidently et PSI.

   Les rapports sont publiés en artefacts, et le résumé apparaît dans la page du run.
2. **docker** : `docker build` multi-étapes, démarrage du conteneur sans volume ni `mlflow.db`, puis appels à
   `/health`, `/predict` et `/explain/text`, et vérification du `422` sur un attribut sensible.

L'image est construite en deux étapes :

- **build** : installe les dépendances d'entraînement, lance `train.py`, puis `scripts/export_model.py`, qui fige
  le pyfunc champion et un `registry_info.json`.
- **api** : `python:3.11-slim` avec `mlflow-skinny`, `xgboost-cpu` et FastAPI. Elle contient seulement `app.py`,
  `credit_xai/` et le modèle exporté (environ 1 Mo). Elle tourne sous un utilisateur non-root, avec un
  `HEALTHCHECK` et le LLM désactivé par défaut.

---

## Structure du dépôt

```
train.py                  entraînement, SHAP, MLflow, registre, promotion
app.py                    API FastAPI (factory create_app)
credit_xai/               config, données, pipeline, SHAP, pyfunc, gouvernance, dérive (PSI, plancher),
                          service, schéma, narrateur LLM + contrôle de fidélité
models/champion/          champion v4 figé : pyfunc (modèle + explainer), registry_info.json, références
monitoring/               simulate.py, psi_report.py, evidently_report.py, reports/
ui/                       interface de démo Streamlit (client de l'API, dossiers d'exemple)
scripts/                  validate_explanations.py, check_training.py, export_model.py, demo_requests.py,
                          demo_llm.ps1, capture_screens.py, report_figures.py, eval_narrator.py, checks/
tests/                    tests pytest (SHAP, API, gouvernance, dérive, fidélité, export, entraînement, UI)
docs/                     captures d'écran
rapport/                  rapport final (main.tex, main.pdf), figures et captures générées par script
Dockerfile, .dockerignore, requirements*.txt, pyproject.toml, .github/workflows/ci.yml
```

## Rapport

Le rapport final, [`rapport/main.pdf`](rapport/main.pdf), fait 10 pages. Ses figures et captures sont
reproductibles à partir du champion versionné. Les dépendances sont dans `requirements-report.txt`, puis il faut
lancer `python -m playwright install chromium`.

- `python scripts/report_figures.py` produit `architecture`, `calibration`, `shap_global`, `shap_local` et
  `psi_scenarios`. Il écrit aussi `chiffres.json`, qui recalcule tous les chiffres cités.
- `python scripts/capture_screens.py` lance l'API, Streamlit et l'UI MLflow, puis enregistre les captures
  `screen_*.png` et arrête les serveurs. Ollama doit tourner pour le texte LLM.
- `python scripts/eval_narrator.py` mesure la fidélité du narrateur LLM (v1, v2, v3) sur les 50 dossiers de
  réglage du test, et celle de la v3 sur les dossiers non vus (positions 50 à 199). Ollama doit tourner ;
  `--cache-only` résume une évaluation interrompue ; le résultat va dans `chiffres.json`.
- `tectonic rapport/main.tex` compile le rapport ; pdfLaTeX convient aussi.

## Limites connues

- **Evidently 0.7.23 et pandas 3.** Evidently importe une fonction interne supprimée de pandas 3. Une cale,
  `monitoring/_pandas_compat.py`, est appliquée avant son import, et un test CI génère un rapport pour s'assurer
  qu'elle fonctionne.
- **Seuils fixes et petits lots.** Pour des lots de 200 dossiers, les seuils fixes sont proches du bruit
  d'échantillonnage. C'est ce qui justifie le plancher bootstrap.
- **LLM sur CPU.** llama3.2 3B prend 26 à 30 s par explication et a été fidèle sur un des deux dossiers de la
  démo. Le texte de secours garantit toujours une réponse exacte.
