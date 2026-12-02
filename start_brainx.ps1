Set-Location -LiteralPath $PSScriptRoot
$python = if (Test-Path '.\venv\Scripts\python.exe') { '.\venv\Scripts\python.exe' } else { 'python' }
& $python launcher.py
exit $LASTEXITCODE