# Lens ve Cam Kiri Temizleme uygulamasını başlatır (internet gerekmez).
# Sunucu zaten çalışıyorsa yalnızca tarayıcıyı açar. Küçültülmüş "sunucu" penceresi kapatılınca uygulama durur.
$python = "C:\Users\MONSTER\gp\Scripts\python.exe"
$sunucu = Join-Path $PSScriptRoot "sunucu.py"
$adres  = "http://127.0.0.1:8765"

function Test-Sunucu {
    try { Invoke-WebRequest -Uri $adres -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

if (-not (Test-Sunucu)) {
    $env:PYTHONIOENCODING = "utf-8"
    Start-Process -FilePath $python -ArgumentList "`"$sunucu`"" -WorkingDirectory $PSScriptRoot -WindowStyle Minimized
    for ($i = 0; $i -lt 60 -and -not (Test-Sunucu); $i++) { Start-Sleep -Milliseconds 500 }
}
Start-Process $adres
