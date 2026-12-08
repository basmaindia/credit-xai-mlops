"""Captures d'écran du rapport (rapport/figures/screen_*.png), reproductibles.

Lance l'API (champion versionné, LLM_TIMEOUT_S=60, Ollama doit tourner), l'interface Streamlit et l'UI MLflow
(`sqlite:///mlflow.db`) sur des ports libres, pilote Chromium headless (Playwright, 1440 px de large, rendu x2),
attend la fin de chaque rendu (texte du LLM compris), recadre sur la zone utile puis arrête tous les serveurs.

Captures :
  screen_ui_tp.png        dossier #2 (vrai positif) : décision, badge, barres SHAP, texte du LLM
  screen_ui_fp.png        dossier #0 (faux positif)
  screen_ui_fn.png        dossier #22 (faux négatif)
  screen_swagger.png      réponse 200 de POST /predict dans Swagger
  screen_mlflow_model.png version du modèle au registre : alias champion et tags
  screen_mlflow_run.png   run d'entraînement : métriques SHAP + artefact shap_summary.png

La largeur de la fenêtre reste 1440 px ; sa hauteur est agrandie quand la zone utile dépasse 900 px (Streamlit et
MLflow font défiler leur contenu dans des conteneurs : une capture « pleine page » ne le montrerait pas). La colonne
principale de Streamlit est limitée à 880 px et le wrapper Swagger à 1000 px, pour que deux captures côte à côte
restent lisibles dans le rapport. Pour le texte du LLM (température 0,2), jusqu'à 3 essais par dossier jusqu'à
obtenir `source = llm` ; toutes les tentatives et les compteurs de fidélité de /health sont écrits dans
rapport/figures/captures.json.

Usage : python scripts/capture_screens.py   (prérequis : pip install -r requirements-report.txt,
        python -m playwright install chromium, Ollama démarré avec llama3.2)
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from PIL import Image
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rapport" / "figures"
LOG_DIR = ROOT / "logs" / "capture"
CHAMPION = ROOT / "models" / "champion"
RUN_ID = json.loads((CHAMPION / "registry_info.json").read_text(encoding="utf-8"))["run_id"]
MODEL_NAME, MODEL_VERSION = "credit-risk", json.loads(
    (CHAMPION / "registry_info.json").read_text(encoding="utf-8"))["version"]
WIDTH, HEIGHT, SCALE = 1440, 900, 2
UI_CASES = [("screen_ui_tp.png", 2), ("screen_ui_fp.png", 0), ("screen_ui_fn.png", 22)]
LLM_ATTEMPTS = 3
PY = sys.executable


# --------------------------------------------------------------------------- serveurs
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Servers:
    def __init__(self) -> None:
        self.procs: list[tuple[str, subprocess.Popen]] = []
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def start(self, name: str, args: list[str], env: dict | None = None) -> None:
        log = open(LOG_DIR / f"{name}.log", "w", encoding="utf-8")  # noqa: SIM115 (fermé avec le processus)
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        p = subprocess.Popen(args, cwd=ROOT, env={**os.environ, **(env or {})}, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=flags, start_new_session=os.name != "nt")
        self.procs.append((name, p))

    def stop(self) -> None:
        for name, p in reversed(self.procs):
            if p.poll() is not None:
                continue
            if os.name == "nt":  # uvicorn / streamlit / mlflow lancent des processus enfants : arbre entier
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=30)
            print(f"  arrêté : {name}")


def wait_http(url: str, timeout: float = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} ne répond pas après {timeout} s")


def warm_ollama(health: dict) -> None:
    """Charge le modèle en mémoire (keep_alive 30 min) : la première explication ne paie pas le chargement."""
    ollama = health.get("ollama", {})
    if not ollama.get("available"):
        raise RuntimeError(f"Ollama indisponible pour l'API : {ollama}")
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    httpx.post(f"{url}/api/generate", json={"model": ollama["model"], "prompt": "Bonjour", "keep_alive": "30m",
                                            "stream": False, "options": {"num_predict": 1}}, timeout=180)


# --------------------------------------------------------------------------- outils de capture
def fit_height(page: Page, needed_bottom: float) -> None:
    """Agrandit la fenêtre (largeur inchangée) pour que la zone utile soit visible sans défilement."""
    h = int(max(HEIGHT, needed_bottom + 40))
    if h != page.viewport_size["height"]:
        page.set_viewport_size({"width": WIDTH, "height": h})
        page.wait_for_timeout(800)


def unclip_scroll_containers(page: Page, root_selector: str = "body") -> None:
    """Retire les hauteurs maximales des conteneurs défilants (tableaux MLflow) pour tout afficher."""
    page.evaluate("""sel => {
        const root = document.querySelector(sel) || document.body;
        for (const el of root.querySelectorAll('*')) {
            const s = getComputedStyle(el);
            if (/(auto|scroll)/.test(s.overflowY) && el.scrollHeight > el.clientHeight + 4 && s.maxHeight !== 'none') {
                el.style.maxHeight = 'none';
                el.style.height = 'auto';
            }
        }
    }""", root_selector)
    page.wait_for_timeout(500)


def page_bottom(page: Page) -> float:
    """Bas du contenu, conteneurs défilants compris (Streamlit et MLflow défilent dans un conteneur)."""
    return page.evaluate("""() => {
        let m = document.documentElement.scrollHeight;
        for (const el of document.querySelectorAll('*')) {
            const s = getComputedStyle(el);
            if (/(auto|scroll)/.test(s.overflowY) && el.scrollHeight > el.clientHeight + 4) {
                m = Math.max(m, el.getBoundingClientRect().top + el.scrollHeight);
            }
        }
        return m;
    }""")


def shot(page: Page, path: Path, x0: float, y0: float, x1: float, y1: float) -> Path:
    x0, y0 = max(0, x0), max(0, y0)
    x1 = min(page.viewport_size["width"], x1)
    page.screenshot(path=str(path), clip={"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
    return path


def box(locator) -> dict:
    locator.wait_for(state="visible", timeout=60_000)
    b = locator.bounding_box()
    if b is None:
        raise RuntimeError(f"Élément sans boîte : {locator}")
    return b


# --------------------------------------------------------------------------- interface Streamlit
UI_CSS = """
[data-testid="stMainBlockContainer"], .block-container { max-width: 880px !important; padding-top: 2.5rem !important; }
"""


def capture_ui(page: Page, base: str, dossier: int, label: str, path: Path) -> list[dict]:
    attempts = []
    for attempt in range(1, LLM_ATTEMPTS + 1):
        page.set_viewport_size({"width": WIDTH, "height": HEIGHT})
        page.goto(base)
        page.get_by_role("button", name="Évaluer le dossier").wait_for(timeout=120_000)
        page.add_style_tag(content=UI_CSS)
        select = page.get_by_role("combobox", name="Pré-remplir avec")  # valeur affichée = attribut value
        select.click()
        page.get_by_role("option", name=label).click()
        deadline = time.time() + 30  # la sélection relance le script et recrée le widget : on relit le localisateur
        while select.input_value() != label:
            if time.time() > deadline:
                raise TimeoutError(f"Dossier non sélectionné : {label}")
            page.wait_for_timeout(250)
        page.wait_for_timeout(2000)  # nouvelle exécution du script : formulaire pré-rempli avec le dossier
        page.set_viewport_size({"width": WIDTH, "height": 2600})  # tout le résultat dans la fenêtre
        t0 = time.time()
        page.get_by_role("button", name="Évaluer le dossier").click()
        source_caption = page.locator('[data-testid="stCaptionContainer"]').filter(has_text="Source :")
        source_caption.wait_for(timeout=240_000)  # le texte du LLM est arrivé (ou son repli)
        page.locator('[data-testid="stVegaLiteChart"] canvas, [data-testid="stVegaLiteChart"] svg').first.wait_for()
        page.wait_for_timeout(1500)  # fin du rendu vega
        caption = source_caption.inner_text()
        source = caption.split("Source :")[1].split("—")[0].strip().strip("`")
        attempts.append({"dossier": dossier, "attempt": attempt, "source": source,
                         "seconds": round(time.time() - t0, 1)})
        print(f"  dossier #{dossier}, essai {attempt} : source = {source} ({attempts[-1]['seconds']} s)")
        if source == "llm" or attempt == LLM_ATTEMPTS:
            break
    main = box(page.locator('[data-testid="stMainBlockContainer"]'))
    top = box(page.locator('[data-testid="stMetric"]').first)["y"] - 14
    bottom = box(source_caption)
    shot(page, path, main["x"] + 8, top, main["x"] + main["width"] - 8, bottom["y"] + bottom["height"] + 14)
    return attempts


# --------------------------------------------------------------------------- Swagger
SWAGGER_CSS = ".swagger-ui .wrapper { max-width: 1000px !important; }"


def capture_swagger(page: Page, api: str, path: Path) -> None:
    page.set_viewport_size({"width": WIDTH, "height": HEIGHT})
    page.goto(f"{api}/docs")
    page.add_style_tag(content=SWAGGER_CSS)
    block = page.locator(".opblock-post").filter(has=page.locator('.opblock-summary-path[data-path="/predict"]'))
    block.locator(".opblock-summary").click()
    block.get_by_role("button", name="Try it out").click()
    block.get_by_role("button", name="Execute").click()
    status = block.locator(".live-responses-table tbody .response-col_status").first
    status.wait_for(timeout=60_000)
    if status.inner_text().strip() != "200":
        raise RuntimeError(f"/predict a répondu {status.inner_text()} dans Swagger")
    page.set_viewport_size({"width": WIDTH, "height": 3000})
    page.wait_for_timeout(800)
    live = box(block.locator(".live-responses-table"))
    request_url = box(block.get_by_text("Request URL", exact=True))
    b = box(block)
    shot(page, path, b["x"], request_url["y"] - 10, b["x"] + b["width"], live["y"] + live["height"] + 8)


# --------------------------------------------------------------------------- MLflow
def mlflow_main_x(page: Page) -> tuple[float, float]:
    """Bornes horizontales du panneau principal (à gauche du panneau « MLflow Assistant » s'il est ouvert)."""
    left = 200  # barre de navigation de MLflow 3.18 : 0 → 198 px
    assistant = page.get_by_text("MLflow Assistant").first  # panneau latéral ouvert par défaut dans MLflow 3.18
    right = (box(assistant)["x"] - 40) if assistant.count() else WIDTH - 8
    return left, right


def capture_mlflow_model(page: Page, ml: str, path: Path) -> None:
    page.set_viewport_size({"width": WIDTH, "height": HEIGHT})
    page.goto(f"{ml}/#/models/{MODEL_NAME}/versions/{MODEL_VERSION}")
    page.get_by_text("excluded_features", exact=True).wait_for(timeout=90_000)  # tags de la version chargés
    page.get_by_text("champion").first.wait_for()
    page.wait_for_timeout(1500)
    unclip_scroll_containers(page)
    add = page.get_by_role("button", name="Add", exact=True)
    fit_height(page, page_bottom(page))
    unclip_scroll_containers(page)
    x0, x1 = mlflow_main_x(page)
    bottom = box(add)
    shot(page, path, x0, 14, x1, bottom["y"] + bottom["height"] + 16)


def capture_mlflow_run(page: Page, ml: str, path: Path) -> None:
    run_url = f"{ml}/#/experiments/1/runs/{RUN_ID}"
    # 1) vue d'ensemble : en-tête du run + métriques SHAP (filtre « shap »)
    page.set_viewport_size({"width": WIDTH, "height": HEIGHT})
    page.goto(run_url)
    search = page.get_by_placeholder("Search metrics")
    search.wait_for(timeout=60_000)
    search.fill("shap")
    page.wait_for_timeout(1500)
    unclip_scroll_containers(page)
    fit_height(page, page_bottom(page))
    unclip_scroll_containers(page)
    x0, x1 = mlflow_main_x(page)
    header = box(page.get_by_text("About this run", exact=True))
    metrics = box(page.get_by_text("Metrics (", exact=False).first)
    params = box(page.get_by_text("Parameters (", exact=False).first)
    tmp_head = shot(page, LOG_DIR / "run_header.png", x0, 14, x1, header["y"] - 6)
    tmp_metrics = shot(page, LOG_DIR / "run_metrics.png", x0, metrics["y"] - 8, x1, params["y"] - 14)
    # 2) artefacts : arborescence + shap/shap_summary.png
    page.set_viewport_size({"width": WIDTH, "height": HEIGHT})
    page.goto(f"{run_url}/artifacts/shap/shap_summary.png")
    page.get_by_text("shap_summary.png", exact=False).first.wait_for(timeout=60_000)
    page.wait_for_function("""() => [...document.images].some(i => i.complete && i.naturalWidth > 600)""",
                           timeout=60_000)
    page.wait_for_timeout(1000)
    img_bottom = page.evaluate("""() => Math.max(...[...document.images].filter(i => i.naturalWidth > 600)
                                   .map(i => i.getBoundingClientRect().bottom))""")
    fit_height(page, img_bottom)
    x0, x1 = mlflow_main_x(page)
    tabs = box(page.get_by_text("Artifacts", exact=True).first)
    tmp_art = shot(page, LOG_DIR / "run_artifacts.png", x0, tabs["y"] + tabs["height"] + 10, x1, img_bottom + 12)
    stack_vertically([tmp_head, tmp_metrics, tmp_art], path)


def stack_vertically(parts: list[Path], path: Path, gap: int = 2 * SCALE) -> None:
    images = [Image.open(p).convert("RGB") for p in parts]
    w = max(i.width for i in images)
    out = Image.new("RGB", (w, sum(i.height for i in images) + gap * (len(images) - 1)), (222, 226, 230))
    y = 0
    for im in images:
        out.paste(im, (0, y))
        y += im.height + gap
    out.save(path, optimize=True)


# --------------------------------------------------------------------------- orchestration
def main(only: set[str] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    def wanted(name: str) -> bool:
        return not only or name in only

    examples = {e["id"]: e["label"] for e in json.loads((ROOT / "ui" / "examples.json").read_text("utf-8"))["examples"]}
    api_port, ui_port, ml_port = free_port(), free_port(), free_port()
    api, ui, ml = (f"http://127.0.0.1:{p}" for p in (api_port, ui_port, ml_port))
    servers = Servers()
    report: dict = {"date": datetime.now(UTC).isoformat(), "attempts": [], "files": []}
    try:
        print("Démarrage des serveurs…")
        servers.start("api", [PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(api_port)], {
            "MODEL_URI": str(CHAMPION / "model"), "MODEL_REGISTRY_INFO": str(CHAMPION / "registry_info.json"),
            "LLM_TIMEOUT_S": "60", "LLM_ENABLED": "1", "PREDICTION_LOG": str(LOG_DIR / "predictions.jsonl")})
        servers.start("ui", [PY, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(ui_port),
                             "--server.address", "127.0.0.1", "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], {"CREDIT_API_URL": api})
        servers.start("mlflow", [PY, "-m", "mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db",
                                 "--host", "127.0.0.1", "--port", str(ml_port)])
        wait_http(f"{api}/health")
        wait_http(f"{ui}/_stcore/health")
        wait_http(f"{ml}/health")
        warm_ollama(httpx.get(f"{api}/health", timeout=30).json())
        print(f"API {api} · interface {ui} · MLflow {ml}")

        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=SCALE,
                                      locale="fr-FR")
            page = ctx.new_page()
            try:
                for name, dossier in [c for c in UI_CASES if wanted(c[0])]:
                    print(f"{name} (dossier #{dossier})")
                    report["attempts"] += capture_ui(page, ui, dossier, examples[dossier], OUT / name)
                    report["files"].append(name)
                # MLflow dans son propre contexte (locale par défaut : interface MLflow en anglais)
                ml_page = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT},
                                              device_scale_factor=SCALE).new_page()
                for name, fn, url, pg in [("screen_swagger.png", capture_swagger, api, page),
                                          ("screen_mlflow_model.png", capture_mlflow_model, ml, ml_page),
                                          ("screen_mlflow_run.png", capture_mlflow_run, ml, ml_page)]:
                    if not wanted(name):
                        continue
                    print(name)
                    page = pg  # pour la capture d'erreur
                    fn(pg, url, OUT / name)
                    report["files"].append(name)
            except Exception:
                page.screenshot(path=str(LOG_DIR / "error.png"))  # état de la page au moment de l'échec
                print(f"  échec : capture de la page dans {LOG_DIR / 'error.png'}")
                raise
            finally:
                browser.close()
        report["ollama"] = httpx.get(f"{api}/health", timeout=30).json().get("ollama")
    finally:
        print("Arrêt des serveurs…")
        servers.stop()
    if only:  # capture partielle : le journal complet des captures n'est pas écrasé
        return
    (OUT / "captures.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in report["files"]:
        with Image.open(OUT / name) as im:
            print(f"  {name} : {im.width} x {im.height} px")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="noms de fichiers à (re)produire, par ex. screen_swagger.png")
    main(set(ap.parse_args().only or []))
