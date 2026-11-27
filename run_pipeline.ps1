<#
.SYNOPSIS
  YardVision KPI - skrip 1-klik untuk Windows (PowerShell).
.EXAMPLE
  .\run_pipeline.ps1                      # setup venv + sample-check + tests + dashboard
  .\run_pipeline.ps1 -Task sample-check
  .\run_pipeline.ps1 -Task infer -Source data\inspection_media
  .\run_pipeline.ps1 -Task forecast -ForecastSource kaggle
  .\run_pipeline.ps1 -Task dashboard
#>
param(
    [ValidateSet("all", "setup", "sample-check", "test", "download", "audit", "infer", "kpi", "forecast", "dashboard")]
    [string]$Task = "all",
    [string]$Source = "",
    [ValidateSet("detections", "kaggle")]
    [string]$ForecastSource = "detections",
    [string]$Python = "py -3.11"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
$env:YOLO_AUTOINSTALL = "false"
$VenvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

function Invoke-Step([string]$Name, [scriptblock]$Block) {
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "Langkah '$Name' gagal (exit $LASTEXITCODE)" }
}

function Ensure-Venv {
    if (-not (Test-Path $VenvPy)) {
        Invoke-Step "Membuat virtualenv .venv" { Invoke-Expression "$Python -m venv .venv" }
    }
    Invoke-Step "Install dependensi" {
        & $VenvPy -m pip install --upgrade pip
        & $VenvPy -m pip install -r requirements.txt
    }
    if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host "File .env dibuat dari template - isi kredensial bila perlu." -ForegroundColor Yellow }
}

try {
    switch ($Task) {
        "setup"        { Ensure-Venv }
        "sample-check" { Invoke-Step "Sample check (data SINTETIS)" { & $VenvPy -m src.pipeline --sample-check } }
        "test"         { Invoke-Step "Pytest" { & $VenvPy -m pytest } }
        "download"     { Invoke-Step "Download dataset" { & $VenvPy -m src.data.download_opensource --vision --timeseries --inspect } }
        "audit"        { Invoke-Step "Audit dataset" { & $VenvPy -m src.data.audit_dataset --data data\raw\container_damage\data.yaml } }
        "infer"        {
            if (-not $Source) { throw "Gunakan -Source <file/folder gambar atau video>" }
            Invoke-Step "Inferensi ONNX" { & $VenvPy -m src.vision.infer --source $Source --out outputs\inference }
        }
        "kpi"          { Invoke-Step "KPI engine" { & $VenvPy -m src.pipeline --stages kpi } }
        "forecast"     { Invoke-Step "Forecasting" { & $VenvPy -m src.pipeline --stages forecast --forecast-source $ForecastSource } }
        "dashboard"    { & $VenvPy -m streamlit run app\dashboard.py }
        "all" {
            Ensure-Venv
            Invoke-Step "Sample check (data SINTETIS)" { & $VenvPy -m src.pipeline --sample-check }
            Invoke-Step "Pytest" { & $VenvPy -m pytest }
            & $VenvPy -m streamlit run app\dashboard.py
        }
    }
} catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    exit 1
}
