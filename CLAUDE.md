# credit-xai-mlops — Prédiction explicable du risque de défaut de crédit

Mini-projet du module **MLOps et Cloud computing** (Pr. El Qadi, ENSAM Rabat, filière INDIA, S5 2026/2027).
Sujet complet : `Mini-projet Prédiction explicable du risque de défaut de crédit.pdf`.

## Sujet en bref

Système de prédiction du risque de défaut sur données tabulaires qui couvre les **trois piliers de l'XAI** :
explicabilité **globale**, explicabilité **locale**, **surveillance de la dérive des explications**, plus une
ouverture **XAI + GenAI**.

- Chaque version de modèle consigne automatiquement ses explications lors de l'enregistrement MLflow.
- L'API renvoie la prédiction **et** les principaux facteurs contributifs (top-3 SHAP).
- On surveille si la distribution des explications (valeurs SHAP) dérive en production.

Chaîne : Données → Entraînement + SHAP → MLflow Tracking/Registry → FastAPI → Monitoring des explications.

Stack imposée/suggérée : XGBoost (ou LightGBM), SHAP TreeExplainer, MLflow (`mlflow.shap`), FastAPI,
Evidently / PSI personnalisé.

## Grille d'évaluation

| Dimension | Poids | Points observés |
|---|---|---|
| Complétude des fonctionnalités XAI | 25 % | SHAP global + local fonctionnels, API qui renvoie les explications |
| **Intégration MLOps** | **35 %** | Log des SHAP dans MLflow, explainer consigné avec le modèle, monitoring de dérive |
| Qualité du code et du dépôt | 20 % | Structure claire, tests, workflow CI |
| Rapport et démonstration | 20 % | Interprétation des explications, justification des choix de conception |

→ Priorité : l'intégration MLOps (explainer + artefacts SHAP dans MLflow, dérive SHAP) pèse le plus.

## Livrables attendus

Dépôt GitHub (code, notebooks, `requirements.txt`, `Dockerfile`) · `train.py` · `app.py` · `monitoring/`
(PSI + exemple de rapport Evidently) · `tests/` · `.github/workflows/ci.yml` (lint + tests + validation des
explications) · **Rapport** (top features globales, exemple d'explication locale, résultats de dérive) ·
**README** (démarrage en 3 commandes, description de l'API, captures d'écran).

## Contraintes d'environnement

- Windows, Python 3.11 (`C:\Users\PC\AppData\Local\Programs\Python\Python311`), venv `.venv`.
- **Pas de Docker en local** (disque limité) : le `Dockerfile` est écrit mais construit seulement en CI.
- MLflow avec backend **SQLite** (`sqlite:///mlflow.db`), artefacts en local ; aucun serveur obligatoire
  (`mlflow ui --backend-store-uri sqlite:///mlflow.db` pour visualiser).
- Données : German Credit via `sklearn.datasets.fetch_openml("credit-g", as_frame=True)`, cache dans `data/`.
- Ignorés par git : `.venv/`, `mlruns/`, `mlartifacts/`, `*.db`, `data/`.

## Plan de travail

1. **train.py** — XGBoost + SHAP TreeExplainer ; log MLflow du modèle **et** de l'explainer
   (`mlflow.shap.log_explainer`), du summary plot, de l'importance SHAP moyenne (|SHAP| moyen par variable),
   d'une **distribution SHAP de référence** pour le monitoring ; enregistrement au registre + alias `champion`.
2. **app.py** — FastAPI : `/predict` → probabilité de défaut, décision, top-3 SHAP ; `/health` ;
   journalisation de chaque prédiction et de ses SHAP.
3. **monitoring/** — PSI sur les valeurs SHAP (et sur les entrées), simulation d'un lot normal et d'un lot
   avec dérive, rapport Evidently HTML.
4. **tests/** — additivité SHAP (base + somme = marge du modèle), top-3 trié et stable, PSI ≈ 0 sans dérive
   et > 0,25 avec dérive, schéma de l'API.
5. **.github/workflows/ci.yml** — ruff + pytest + validation des explications.
6. **Dockerfile**, **requirements.txt**, **README** (démarrage en 3 commandes).
7. **Bonus XAI + GenAI** — `/explain/text` : un LLM reformule le top-3 SHAP en phrase claire, avec un texte
   de secours sans LLM (gabarit déterministe) si le LLM est indisponible.
8. Rapport + captures d'écran.

## Structure du dépôt

```
train.py, app.py            # points d'entrée exigés par le sujet
credit_xai/                 # code partagé : config, data, features, explain, drift, narrator
monitoring/                 # simulate.py, psi_report.py, evidently_report.py, reports/
tests/                      # test_shap.py, test_drift.py, test_api.py
notebooks/, report/         # EDA/SHAP, rapport + captures
.github/workflows/ci.yml, Dockerfile, requirements*.txt, pyproject.toml (ruff + pytest)
```

## Décisions (validées)

### Données, modèle, seuil
- Cible : probabilité de défaut = P(`bad`). Split stratifié 60/20/20 train / validation / test, graine 42.
- **Validation croisée stratifiée 5 plis** sur train + validation (800 lignes, test réservé) : AUC et Brier
  moyenne ± écart-type = **métriques de référence** (`cv_auc_mean` sert à la promotion).
- **Attributs sensibles exclus du modèle** : `personal_status` (sexe/situation familiale) et `foreign_worker`
  → 18 variables (voir « Conception responsable »).
- Encodage : `OrdinalEncoder` (inconnues → -1), **une colonne par variable d'origine** → 18 valeurs SHAP
  lisibles, top-3 et PSI par variable directs. Pipeline sklearn `encodeur + XGBClassifier`.
- **Pas de `scale_pos_weight`** (fausserait les probabilités renvoyées par l'API). Le déséquilibre (70/30) est
  géré par le **seuil de décision** issu de la matrice de coût du German Credit (FN = 5 × FP) :
  seuil théorique 1/(1+5) ≈ 0,167, **confirmé sur les 800 prédictions hors pli de la CV** (validation
  seule = 200 lignes, trop bruitée). Règle (`governance.select_threshold`) : garder 0,167 si coût OOF au
  théorique ≤ 1,05 × coût OOF optimal, sinon prendre l'optimum OOF. Logués : courbe coût/seuil (OOF +
  validation), les deux seuils, coûts, excès, règle appliquée (param `threshold_rule`, tag de version).
  Résultat v4 : optimum OOF 0,16 (coût 425) vs théorique 0,167 (coût 427, +0,5 %) → **0,167 conservé**
  (coût OOF à 0,5 : 698).
- **Calibration** vérifiée et loguée : Brier score + courbe de fiabilité (artefact PNG), avec AUC, coût.

### SHAP et MLflow
- MLflow 3.x figé (repli 2.22.x si `mlflow.shap` pose problème), backend `sqlite:///mlflow.db`, sans serveur.
- SHAP calculé avec `TreeExplainer` (pas `mlflow.shap.log_explanation`, basé sur KernelExplainer).
- Additivité : `expected_value + Σ shap = predict(output_margin=True)` (log-odds), tolérance 1e-4.
- **Source de vérité = UN SEUL modèle pyfunc enregistré `credit-risk`** (models-from-code,
  `credit_xai/serving_model.py`) qui embarque le pipeline (encodeur + XGBoost) **et** le TreeExplainer
  (cloudpickle) + `config.json` (seuil, colonnes). Son `predict` renvoie probabilité, décision au seuil,
  valeurs SHAP, valeur de base et top-3. Modèle et explainer sont **liés par construction** ;
  l'API charge un seul URI : `models:/credit-risk@champion`.
- Dans le même run, pour visibilité/traçabilité (non chargés par l'API) : pipeline sklearn
  (`mlflow.sklearn.log_model`, `skops_trusted_types=[types xgboost]`, MLflow 3.18 sérialise via skops)
  et `mlflow.shap.log_explainer`.
- Logué aussi : `shap_summary.png`, `shap_importance.csv` + métriques `shap_mean_abs_<feature>`,
  `shap_reference.parquet` (SHAP du train) et entrées de référence pour le monitoring.
- Registre `credit-risk`, alias `champion`, tags de version (`model_version`, `run_id`, seuil, versions libs).
- Test CI **obligatoire** : recharger le pyfunc depuis le registre, vérifier additivité et égalité des
  SHAP avec l'explainer d'origine.

### Conception responsable (à citer dans le rapport)
- `personal_status` et `foreign_worker` sont retirés du modèle (risque de discrimination directe ; l'API ne
  les demande pas). Ils restent chargés uniquement pour mesurer l'effet de leur retrait.
- Comparaison CV 5 plis, mêmes plis (v3, run `4d40ae7e…`), artefact `responsible_ai/sensitive_features_comparison.json` :

  | Variante | AUC CV | Brier CV |
  |---|---|---|
  | Sans attributs sensibles (retenue) | 0,7831 ± 0,0307 | 0,1675 ± 0,0162 |
  | Avec attributs sensibles | 0,7836 ± 0,0281 | 0,1702 ± 0,0173 |
  | Écart (sans − avec) | −0,0004 | −0,0026 (meilleur) |

  → aucun coût de performance mesurable (écart ≪ écart-type). Limite à discuter : le retrait n'élimine pas
  les proxys éventuels (`age`, `job`, `housing`…) ; une analyse d'équité par groupe serait un prolongement.

### Promotion « explainability-aware » (`credit_xai/governance.py`)
- **Bloquée** si l'additivité SHAP échoue (version quand même enregistrée, tag `promotion`).
- AUC CV moyenne candidat ≥ champion − **0,01** (marge de non-infériorité ; repli sur `test_auc` si le
  champion n'a pas de CV, cas de v2 → v3).
- **Spearman** entre importances mean|SHAP| candidat / champion (variables communes) logué
  (`shap_rank_spearman_vs_champion`) ; < 0,8 → alerte non bloquante. v3 vs v2 : 0,990.
- Décision écrite en tag de version `promotion` et en tag du run `promotion_decision`.

### ⚠ Bug SHAP documenté (à citer dans le rapport)
- shap **0.50.0 et 0.51.0** : `TreeExplainer.save()` puis `shap.Explainer.load()` échoue avec
  `ValueError: Unsupported encoder type found: None` (même sans MLflow) → `mlflow.shap.load_explainer`
  est inutilisable. shap ≤ 0.49 est incompatible avec XGBoost 3.x
  (`ValueError: could not convert string to float: '[5.05E-1]'` à la création du TreeExplainer).
- cloudpickle fonctionne → explainer embarqué dans le pyfunc. `log_explainer` gardé pour visibilité,
  test `xfail(strict=True)` qui documente le bug (il échouera, donc alertera, quand SHAP sera corrigé).
- Preuves du diagnostic : `scripts/checks/` (smoke_mlflow_shap.py, shap_roundtrip.py, pyfunc_explainer.py).

### API
- `app.py` (factory `create_app`) + `credit_xai/service.py` + `credit_xai/schema.py`. Lancement :
  `uvicorn app:app --port 8000` (config `.claude/launch.json` : `credit-api`).
- Chargement **unique** au démarrage du pyfunc `models:/credit-risk@champion`, préchauffage par une
  prédiction factice, puis **contrôles** : explainer = TreeExplainer, additivité sur le préchauffage,
  variables SHAP = entrées du modèle, `run_id` / tag `model_version` / tag `threshold` du registre cohérents.
  Démarrage **refusé** si un contrôle échoue.
- Schéma Pydantic des 18 variables, modalités en `Literal`, bornes numériques, `extra="forbid"` (envoyer
  `personal_status`/`foreign_worker` → 422).
- `POST /predict` → probabilité, décision, seuil, top-3 (variable, libellé, valeur saisie, contribution,
  sens), valeur de base, **SHAP complets** (additivité vérifiable sur la réponse), version, run_id.
- `POST /explain/text` → idem + `text`, `source` (`llm`/`fallback`), `llm_model`.
- `GET /health` → statut, version, run_id, seuil, `model_explainer_match` + détail des contrôles, Ollama.
- En-tête `X-Process-Time-ms`. Journalisation JSONL `logs/predictions.jsonl` (horodatage, id, endpoint,
  version, run_id, entrées, proba, décision, seuil, base, SHAP complets, latence).
- Latence `/predict` mesurée (`scripts/demo_requests.py latence`, n=300, CPU local) : p50 ≈ 105 ms,
  **p95 ≈ 130 ms**, p99 ≈ 170 ms.
- MLflow 3.18 : `ModelVersion.version` est un **int**.

### Reproductibilité : champion versionné (à citer dans le rapport)
- ⚠ **Le modèle XGBoost entraîné n'est pas identique sous Windows et sous Linux**, à données, graine et versions
  identiques (données OpenML vérifiées égales octet pour octet). Cause probable : les tirages `subsample` /
  `colsample_bytree` passent par la bibliothèque standard C++ (distributions de `<random>` dont l'implémentation
  diffère entre MSVC et libstdc++). Constaté en CI (Linux) : AUC proche, mais importances SHAP réordonnées
  (`other_parties` dernière au lieu de `existing_credits`) et, sur le scénario `drift_unimportant`, une vraie
  dérive des SHAP de `existing_credits` (PSI δ 0,44) que le modèle Windows n'a pas. Un même pipeline peut donc
  produire, selon la machine, des modèles aux explications différentes : argument pour versionner l'artefact
  servi plutôt que de le reconstruire.
- **Décision** : le champion v4 (run `d1ac1a0c…`) est **figé et versionné** dans `models/champion/` (~1,3 Mo) :
  `model/` (pyfunc : pipeline + TreeExplainer cloudpickle + config, avec sa copie du code `credit_xai`),
  `registry_info.json` (version, run_id, model_id, tags figés hors `last_monitoring_*`, métriques cv_/test_),
  `monitoring/` (références entrées + SHAP du train). Produit par `python scripts/export_model.py` (défaut
  `--dst models/champion`) ; `config.CHAMPION_DIR`.
- ⚠ **MLflow 3.18, portabilité des modèles « models-from-code »** : `MLmodel` contient le chemin ABSOLU du code
  (`model_code_path: C:\Users\...\serving_model.py`), rechargé via `os.path.basename` → sous Linux (pas de coupe
  sur `\`) le modèle exporté sous Windows est introuvable (constaté en CI). `export_model.make_portable` ne garde
  que le nom du fichier (copié à la racine du modèle) ; test `test_versioned_champion_is_portable`.
- Utilisent CE modèle (identique partout) : tests de monitoring (`tests/test_drift.py`), `validate_explanations.py`,
  `monitoring/simulate|psi_report|evidently_report` (option `--registry` pour le registre MLflow), la démo
  (`scripts/demo_llm.ps1`, config `credit-api` de `.claude/launch.json` ; `credit-api-registry` sert le registre).
  `create_app(..., registry_info=)` / `MODEL_URI` + `MODEL_REGISTRY_INFO`.
- Le run de monitoring est logué dans le suivi MLflow courant ; métriques sur le LoggedModel et tags
  `last_monitoring_*` sur la version **seulement si** ce suivi contient bien ce modèle (même `model_id`, même
  `run_id`) — pas dans un registre de test ou de CI.
- **L'entraînement en CI reste**, mais ne vérifie que des invariants (`scripts/check_training.py`, + test
  `test_training_invariants`) : AUC CV moyenne ≥ 0,75, additivité (métrique du run + test + préchauffage),
  SHAP embarqués = TreeExplainer recréé et 6 contrôles de démarrage, promotion tracée (alias + tag).
  Plus de critère affaibli ni de choix dynamique de variable (essayés puis retirés).
- Le sujet PDF n'est plus versionné (`*.pdf` ignoré) ; il reste présent dans l'historique git antérieur.

### Monitoring (`credit_xai/drift.py`, `monitoring/`)
- Référence = entrées + SHAP du **train** consignés dans le run du champion (`monitoring/*.parquet`) ; lus par
  défaut dans le champion versionné `models/champion/monitoring/`, ou depuis MLflow via l'alias `champion`
  (`--registry`).
- PSI : déciles de la référence (bornes dédoublonnées), epsilon 1e-6 ; catégorielles → fréquences par modalité.
  Seuils : < 0,1 stable · 0,1–0,25 modéré · > 0,25 dérive significative.
- PSI sur les **entrées** et sur les **valeurs SHAP** par variable + **Spearman** des importances mean|SHAP|
  (< 0,8 → explications au moins « modéré »). Statuts entrées / explications / global (le pire des deux).
- ⚠ **PSI SHAP « matériel » (décision de conception, à citer dans le rapport)** : le PSI ignore l'échelle. Une
  variable peu importante (SHAP ≈ ±0,03 log-odds) dont l'entrée dérive voit ses SHAP changer de décile → PSI
  SHAP brut 0,37 pour `existing_credits`, fausse alerte. Pour les SHAP, les bornes plus proches que
  **δ = 0,1 log-odds** (≈ 2 points de probabilité) sont regroupées (amas denses supprimés, groupes étendus
  sous-échantillonnés) : seuls les changements de contribution significatifs comptent. Le PSI SHAP brut est
  aussi calculé et logué (`psi_shap_raw`).
- `monitoring/simulate.py` : 3 lots de 200 dossiers (jeu de test, graine 42) envoyés à `/predict` (API en
  processus via TestClient), **un journal par scénario** `logs/monitoring/<scénario>.jsonl` :
  1. `normal` : test tel quel ;
  2. `drift_important` : `duration` + 12 mois (2ᵉ variable par importance) ;
  3. `drift_unimportant` : 70 % des dossiers à ≥ 3 crédits (`existing_credits`, dernière par importance).
  Ces scénarios s'appliquent au **champion versionné** `models/champion/` (voir « Reproductibilité »).
- `monitoring/psi_report.py` : CSV par scénario, `summary.json`, `psi_heatmap.png` (entrées vs SHAP, bleu
  séquentiel en 3 classes aux seuils), `importance_shift.png` ; run MLflow `monitoring-v<version>` dans
  l'expérience **`credit-risk-monitoring`** (tags `monitored_model_version`/`monitored_run_id`, métriques par
  scénario et par variable, rapport en artefact, métriques résumées rattachées au LoggedModel via `model_id`) ;
  tags `last_monitoring_run`/`last_monitoring_status` sur la version surveillée.
- `monitoring/evidently_report.py` : HTML Evidently (DataDriftPreset, méthode PSI, seuil 0,25) sur entrées +
  colonnes `shap_*`, un par scénario (~5,5 Mo chacun ; exemple versionné
  `monitoring/reports/example_evidently_drift_important.html`). Colonnes en dérive : normal 0/36,
  drift_important 5/36, drift_unimportant 2/36 (Evidently utilise le PSI brut → il signale aussi
  `shap_existing_credits`, la fausse alerte que notre PSI SHAP à largeur minimale écarte).
- ⚠ Evidently 0.7.23 (dernière version) est incompatible avec pandas 3 (import de
  `pandas.core.dtypes.common.infer_dtype_from_object`, supprimée) → cale `monitoring/_pandas_compat.py`
  appliquée avant l'import (paresseux) d'evidently ; alternative écartée : pandas 2.3 pour tout le projet.
- ⚠ MLflow 3.18 : `ModelVersion.model_id` vide → LoggedModel retrouvé via `search_logged_models`
  (`experiment_ids` obligatoire) pour y rattacher les métriques de monitoring.
- Ordre d'exécution : `python -m monitoring.simulate` → `python -m monitoring.evidently_report` →
  `python -m monitoring.psi_report` (logue aussi les HTML Evidently dans le run MLflow).
- Résultats (v4, 08/12/2026) :

  | Scénario | PSI entrée max | PSI SHAP max (δ) | PSI SHAP brut max | Spearman | Statut entrées / SHAP / global |
  |---|---|---|---|---|---|
  | normal | 0,087 (purpose) | 0,081 (duration) | 0,086 | 0,998 | stable / stable / stable |
  | drift_important | 4,96 (duration) | 4,00 (duration) | 4,01 | 0,992 | dérive / dérive / dérive |
  | drift_unimportant | 0,91 (existing_credits) | 0,071 (duration) | 0,368 | 0,996 | dérive / stable / dérive |

  Observation : décaler seulement `duration` fait aussi dériver les SHAP de `savings_status` (0,45),
  `installment_commitment` (0,33) et `checking_status` (0,30) — entrées inchangées — via les interactions des
  arbres.
- **Plancher de bruit (bootstrap)** : `drift.noise_floor` tire 500 lots de la taille du lot courant (avec remise)
  dans la référence, calcule le PSI max (entrées ; SHAP à largeur δ) et prend le p95. **Alerte seulement si
  PSI > max(0,25 ; p95)**, séparément pour entrées et SHAP. Calculé une fois par taille de lot dans
  `psi_report.analyse` ; logué dans MLflow (`<scénario>_noise_floor_input_p95`, `..._shap_p95`,
  `..._alert_threshold_input/shap`, params `noise_bootstraps`, `alert_rule`), dans `summary.json` et affiché
  dans la heatmap (couleur = statut au seuil propre à chaque colonne, plancher dans le titre).
  Pour n = 200 (v4) : p95 entrées 0,185, p95 SHAP 0,103 → seuils inchangés à 0,25, statuts des 3 scénarios
  inchangés. Pour de petits lots (n ≈ 30) le seuil monte au-dessus de 0,25 (testé).

### Bonus XAI + GenAI
- `/explain/text` : **Ollama local** (`credit_xai/narrator.py`) ; `OLLAMA_MODEL` s'il est installé, sinon un
  `llama3.2*` installé, sinon le premier installé, sinon `llama3.2`. Détection mise en cache 30 s.
- Le LLM ne reçoit que décision, probabilité, seuil et top-3, **sans** contributions chiffrées (il recopiait les
  log-odds). Refonte v2 (08/12/2026) : valeurs en **libellés métier** (`credit_xai/phrasing.py`, toutes les
  modalités : « no checking » → « pas de compte courant », « <0 » → « compte courant débiteur ») ; facteurs déjà
  rédigés avec leur sens (`- pas de compte courant : DIMINUE le risque`), à reprendre tous, dans l'ordre ; rappel
  qu'un facteur peut diminuer le risque d'un refus + exemple few-shot de ce cas ; **température 0**, seed 42,
  arrêt au 1er paragraphe en v2 (prompts v1/v2 figés dans `scripts/eval_narrator.py`).
  Le texte de secours emploie les mêmes libellés.
- Texte de secours déterministe si Ollama désactivé (`LLM_ENABLED=0`), absent, en erreur, trop lent
  (**`LLM_TIMEOUT_S`**, défaut 8 s pour la CI/prod, 60 s pour la démo) ou réponse vide/trop longue
  → `source="fallback"`. **La CI n'utilise que le secours** (LLM simulé dans les tests).
- **Contrôle de fidélité** (`credit_xai/fidelity.py`) après génération : les 3 variables du top-3 doivent être
  citées (libellé, synonyme prévu ou valeur catégorielle) avec le bon sens (1er verbe de sens après la mention
  dans la phrase, sinon le plus proche avant ; texte normalisé sans accents). Sinon texte de secours et
  `source="fallback_fidelity"`. Compteurs + **taux de fidélité** dans `/health` (`ollama.stats`,
  `ollama.fidelity_rate`) ; détail par requête dans le log (`narration.fidelity`).
  Depuis la v2, aussi **non-contradiction** avec la valeur (`phrasing.CONTRADICTIONS` : « solde » interdit sans
  compte courant… ; `phrasing.REQUIRED` : négation exigée pour une absence). `check_values=False` = contrôle d'origine.
- **v3, génération structurée (08/12/2026, version servie)** : la phrase de décision (probabilité, seuil, décision)
  est écrite par le code (`narrator.decision_sentence`, arrondi qui respecte l'ordre vs le seuil) ; le LLM ne rédige
  qu'UNE phrase par facteur, en JSON (`format` = `RESPONSE_SCHEMA` d'Ollama : `facteur_1..3`, aucune autre clé,
  pas de `stop`). `narrator.compose` contrôle chaque phrase seule (`fidelity.check_factor_sentence` : mention, sens,
  non-contradiction, 1 phrase, ≤ 30 mots, 1 seul verbe de sens, fin par « … le risque ») + contrôle global ;
  JSON invalide, clé/phrase/clause en trop → `fallback_fidelity` (champ `structure` du résultat). Ajout du #2 en v2
  (« tandis que votre situation financière générale n'a pas été évaluée en détail ») désormais impossible.
- **Mesure** `scripts/eval_narrator.py` (llama3.2, cache `logs/narrator_eval/`, résumé → `chiffres.json` clé
  `narrator_eval`). **Réglage** = positions 0–49 du test (ont servi à régler prompts/contrôle) : contrôle renforcé
  v1 28 % → v2 86 % → v3 84 % (v3 : 0 rejet de structure ; 2 oublis / 6 sens / 2 valeurs). **Non vus** = positions
  50–199, v3 seule, évaluation arrêtée à 22:30 (délai de rendu) → 104 dossiers (`--cache-only` pour résumer) :
  contrôle renforcé **88 %**. Limite résiduelle : sens inversés sur facteurs contre-intuitifs (historique
  « critique » qui diminue le risque → le LLM écrit « augmente ») ; v3 ≈ 37 s médian (2× v2).
- `scripts/demo_llm.ps1` : démarre Ollama, chauffe le modèle (`keep_alive` 30 min), lance l'API avec
  `LLM_TIMEOUT_S=60`. Fichier en UTF-8 **avec BOM** (Windows PowerShell 5.1).
- ⚠ Windows : utiliser `127.0.0.1` et non `localhost` pour Ollama (localhost tente IPv6 `::1` d'abord, ~2,3 s
  perdues par appel → sondes en timeout).
- Constat démo (CPU local, llama3.2 3B ≈ 9 tokens/s, 08/12/2026) : 26–30 s par explication ; 2 dossiers réels →
  1 texte fidèle (`llm`), 1 texte qui oublie le montant (`fallback_fidelity`) → taux de fidélité 0,5.

### Interface de démo Streamlit (`ui/`)
- `ui/streamlit_app.py` **consomme l'API, sans logique de modèle** : formulaire des 18 variables construit depuis
  `/openapi.json` (`ui/client.fields_from_openapi` : `enum` → liste déroulante, bornes min/max), appel à
  `/explain/text` (ou `/predict` si le texte est désactivé). URL : `CREDIT_API_URL` (défaut `http://127.0.0.1:8000`).
- Affiche probabilité, seuil, décision Accordé/Refusé, top-3 SHAP en barres altair (rouge `#c62828` = augmente
  le risque, vert `#2e7d32` = le diminue, rang 1 en haut), texte du narrateur + source.
- Exemples pré-remplis `ui/examples.json` (champ `actual_default` = issue réelle) : #0 FP (47,8 %), #1 VN, #2 VP,
  #4 VP, #22 FN (4,2 %) → les 4 cases de la matrice de confusion (test `test_examples_cover_the_four_confusion_cells`).
- Issue réelle + badge VP/FP/VN/FN (positif = défaut ; vert = juste, orange = FP, rouge = FN) sous la décision,
  **seulement si le formulaire soumis est exactement l'exemple** (`ui.client.same_application`), sinon « inconnue ».
  Logique pure dans `ui.client.outcome`. Pas de 4ᵉ métrique : tronquée (« Bon p… ») à largeur moyenne.
- `requirements-ui.txt` (streamlit 1.68, httpx) **hors image Docker** ; inclus dans `requirements-dev.txt` pour la CI.
- Lancement : `streamlit run ui/streamlit_app.py` (config `credit-ui` de `.claude/launch.json`, port 8501).
- Test `tests/test_ui.py` : champs = schéma de l'API, exemples = lignes du test, couleurs, parcours complet
  `streamlit.testing.v1.AppTest` contre une vraie API uvicorn (thread, port libre, LLM désactivé).
- ⚠ Graphique altair en couches : sans `height=alt.Step(...)`, les barres s'écrasent sur une seule ligne dans
  Streamlit ; l'ordre de l'axe y est donné par une liste explicite (le tri par champ ne tient pas entre couches).

### CI / Docker
- `.github/workflows/ci.yml`, job **test** (Python 3.11, cache pip, cache `data/`, `LLM_ENABLED=0`) : ruff →
  `train.py` → `scripts/check_training.py` (invariants) → pytest (échecs publiés en annotations, lisibles sans
  connexion) → `scripts/validate_explanations.py` sur le champion versionné (contrôles de démarrage, additivité test 1e-4, SHAP
  embarqués = TreeExplainer recréé, top-3 trié/cohérent/stable, statuts attendus des 3 scénarios avec plancher ;
  sortie ≠ 0 si échec, tableau dans `$GITHUB_STEP_SUMMARY`) → simulate + evidently_report + psi_report → artefacts.
  Job **docker** (needs test) : buildx (cache gha), conteneur sans volume, `/health`, `/predict`, `/explain/text`,
  422 sur attribut sensible, taille d'image dans le résumé.
- **Dockerfile multi-étapes** : étape `build` (requirements sans evidently) → `train.py` → `scripts/export_model.py`
  (télécharge `models:/credit-risk/<version>` dans `model_store/model` + `registry_info.json` : version, run_id,
  tags). Étape `api` : `requirements-api.txt` (**mlflow-skinny**, **xgboost-cpu**, mêmes versions ; ni matplotlib,
  ni SQLAlchemy, ni evidently), `app.py` + `credit_xai/` + modèle exporté (~1,2 Mo), utilisateur non-root,
  HEALTHCHECK, `LLM_ENABLED=0`, `NUMBA_CACHE_DIR=/tmp/numba`. **L'image démarre sans mlflow.db**.
- Service sans registre : `MODEL_URI` = dossier exporté + `MODEL_REGISTRY_INFO` → mêmes 6 contrôles qu'avec le
  registre (testé : aucune base créée). matplotlib importé à la demande dans `explain.py`.
- venv API seule (requirements-api) testé localement sous Windows : 634 Mo, 6 contrôles OK ; MLflow avertit
  (sans effet) que pyarrow/matplotlib/skops du modèle manquent.
- README : démarrage en 3 commandes avec/sans Docker, diagramme mermaid, exemples JSON, captures `docs/`
  (Swagger par Edge headless, SHAP summary tiré des artefacts MLflow, heatmap PSI).

### Rapport (`rapport/`)
- `rapport/main.tex` (préambule et page de garde = `rapport_template.tex`, à garder identiques), compilé par
  **Tectonic** (`C:\Users\PC\tools\tectonic\tectonic.exe main.tex` depuis `rapport/`) → `main.pdf` **versionné**
  (exception `!rapport/main.pdf` à `*.pdf`) ; 10 pages max, garde et sommaire compris (actuellement 10).
- Figures : `scripts/report_figures.py` (champion versionné, marine #1F4E79 / sarcelle #137C78, 200 dpi) →
  5 PNG + `chiffres.json` (source de tous les chiffres du rapport). Captures : `scripts/capture_screens.py`
  (Playwright Chromium, 1440×900, échelle 2 ; API + Streamlit + `mlflow ui`, `--only` pour en refaire une) →
  `screen_*.png` + `captures.json` (tentatives LLM). Dépendances : `requirements-report.txt` (hors CI/Docker).
- Avec le narrateur v1, le #2 était rejeté à chaque essai (2/6 fidèles en capture). Avec la v2 puis la v3 : #2, #0, #22 en
  `llm` du premier coup (3/3), textes identiques à ceux de `eval_narrator.py` (température 0).
- ⚠ Git Bash : les heredocs vers python cassent les `\` / `\n` des littéraux → passer par un fichier ou l'outil Edit.
