# One-time setup. Keeps everything (venv, pip cache, temp files, Ollama models) on the D: drive.
#   powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
$root  = $PSScriptRoot
$cache = Join-Path (Split-Path $root -Parent) ".cache"
New-Item -ItemType Directory -Force "$cache\pip", "$cache\tmp", "$cache\ollama-models" | Out-Null

# Persist for future shells (user scope) so Ollama and pip never fall back to C:
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "$cache\ollama-models", "User")
[Environment]::SetEnvironmentVariable("PIP_CACHE_DIR", "$cache\pip", "User")
$env:OLLAMA_MODELS = "$cache\ollama-models"
$env:PIP_CACHE_DIR = "$cache\pip"
$env:TMP = "$cache\tmp"; $env:TEMP = "$cache\tmp"

if (-not (Test-Path "$root\.venv")) { python -m venv "$root\.venv" }
& "$root\.venv\Scripts\python.exe" -m pip install -r "$root\requirements.txt"
if (-not (Test-Path "$root\.env")) { Copy-Item "$root\.env.example" "$root\.env" }

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    ollama pull qwen2.5:7b-instruct
    ollama pull nomic-embed-text
} else {
    Write-Host "Ollama not found. Install it from https://ollama.com/download (choose a D: install folder)," -ForegroundColor Yellow
    Write-Host "then restart the shell and run:  ollama pull qwen2.5:7b-instruct ; ollama pull nomic-embed-text" -ForegroundColor Yellow
}
Write-Host "Done. Start the assistant with:  .venv\Scripts\python -m assistant" -ForegroundColor Green
