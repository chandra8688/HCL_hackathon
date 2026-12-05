# Startup script for Intelligent Cold Chain Logistics Monitoring System (Windows PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "1. Initializing database and importing historical datasets (idempotent)..."
python -m database.import_data

Write-Host "2. Starting FastAPI backend on http://127.0.0.1:8000 ..."
$backend = Start-Process -FilePath "python" -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port 8000" -PassThru

Start-Sleep -Seconds 3
Write-Host "3. Starting Streamlit dashboard on http://127.0.0.1:8501 ..."
try {
    python -m streamlit run frontend/app.py --server.port 8501 --server.headless true
}
finally {
    if ($backend -and !$backend.HasExited) {
        Stop-Process -Id $backend.Id -Force
    }
}
