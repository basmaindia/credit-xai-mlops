# Démo XAI + GenAI : démarre Ollama, préchauffe llama3.2, lance l'API avec un timeout LLM de 60 s.
# Fichier enregistré en UTF-8 avec BOM (requis par Windows PowerShell 5.1 pour les accents).
# Usage (depuis la racine du dépôt) : powershell -ExecutionPolicy Bypass -File scripts\demo_llm.ps1
# Puis : POST http://localhost:8000/explain/text (ou http://localhost:8000/docs)

param(
    [string]$Model = "llama3.2",
    [int]$TimeoutS = 60,
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
# 127.0.0.1 et non localhost : sous Windows, localhost tente d'abord IPv6 (::1) et coûte ~2 s par appel
$ollamaUrl = "http://127.0.0.1:11434"

function Test-Ollama {
    try { Invoke-RestMethod "$ollamaUrl/api/tags" -TimeoutSec 5 | Out-Null; return $true } catch { return $false }
}

# 1. Ollama
if (-not (Test-Ollama)) {
    $exe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
    if (-not $exe) { $exe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe" }
    if (-not (Test-Path $exe)) { throw "Ollama introuvable : installez-le (https://ollama.com) ou ajoutez-le au PATH." }
    Write-Host "Démarrage d'Ollama ($exe)..."
    Start-Process -FilePath $exe -ArgumentList "serve" -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(90)
    while (-not (Test-Ollama)) {
        if ((Get-Date) -gt $deadline) { throw "Ollama ne répond pas sur $ollamaUrl après 90 s (premier démarrage parfois lent)." }
        Start-Sleep -Milliseconds 500
    }
}
$models = (Invoke-RestMethod "$ollamaUrl/api/tags").models.name
Write-Host "Ollama prêt. Modèles installés : $($models -join ', ')"
if (-not ($models | Where-Object { $_ -like "$Model*" })) {
    throw "Modèle '$Model' absent. Installez-le : ollama pull $Model"
}

# 2. Appel de chauffe (charge le modèle en mémoire et l'y garde 30 min)
Write-Host "Chauffe de $Model..."
$sw = [Diagnostics.Stopwatch]::StartNew()
$body = @{ model = $Model; prompt = "Réponds OK."; stream = $false; keep_alive = "30m"; options = @{ num_predict = 5 } } |
    ConvertTo-Json -Depth 3
Invoke-RestMethod "$ollamaUrl/api/generate" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 300 | Out-Null
Write-Host ("Modèle chargé en {0:N1} s." -f $sw.Elapsed.TotalSeconds)

# 3. API avec timeout LLM long (CPU : une explication prend 20 à 30 s)
$env:LLM_TIMEOUT_S = "$TimeoutS"
$env:LLM_ENABLED = "1"
$env:OLLAMA_MODEL = ($models | Where-Object { $_ -like "$Model*" } | Select-Object -First 1)
# Champion versionné du dépôt (identique sur toutes les plateformes), sans base MLflow
$env:MODEL_URI = Join-Path $root "models\champion\model"
$env:MODEL_REGISTRY_INFO = Join-Path $root "models\champion\registry_info.json"
Write-Host "Lancement de l'API sur http://localhost:$Port (LLM_TIMEOUT_S=$TimeoutS, OLLAMA_MODEL=$env:OLLAMA_MODEL)..."
Set-Location $root
& (Join-Path $root ".venv\Scripts\python.exe") -m uvicorn app:app --port $Port
