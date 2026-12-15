# ===================== CONFIG (edit these) ==================================
# Base folders
$TempDir   = 'C:\...'
$DevRoot   = 'C:\...\JBGtranscription'

# Base Python interpreter
$BasePython = 'C:\...\python.exe'

# Virtual environment
$VenvName  = 'transcriber_venv'
$VenvDir   = Join-Path $TempDir $VenvName
$VenvRequirements = '.\requirements.txt' 

# Executables inside the venv (once created)
$Py        = Join-Path $VenvDir 'Scripts\python.exe'

# Local web service
$App        = 'main:app'
$Port       = 8080
#
# ===================== END CONFIG (do not edit) =============================
#
# Stop on PowerShell errors; native commands also need an exit-code check
# (including in Windows PowerShell 5.1).
$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param(
        [Parameter(Mandatory)][string]$Exe,
        [Parameter(Mandatory)][string[]]$Arguments
    )
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe failed with exit code $LASTEXITCODE."
    }
}

# Helper: run in a directory and always restore the original location.
function Invoke-InDir {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][scriptblock]$ScriptBlock
    )
    Push-Location $Path
    try   { & $ScriptBlock }
    finally { Pop-Location }
}

# Fail early if the local toolchain or configuration is incomplete.
Get-Command git.exe, node.exe -ErrorAction Stop | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $DevRoot 'main.py') -PathType Leaf)) {
    throw "Invalid repository directory: $DevRoot"
}

New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
if (-not (Test-Path -LiteralPath $Py -PathType Leaf)) {
    Write-Host "Creating venv: $VenvDir" -ForegroundColor Yellow
    Invoke-Checked $BasePython @('-m', 'venv', $VenvDir)
}

# Use the configured venv's Python explicitly, without activating/deactivating
# a shell environment or depending on the Python executable on PATH.
Invoke-InDir -Path $DevRoot -ScriptBlock {
    Write-Host "Updating repository..." -ForegroundColor Cyan
    Invoke-Checked git.exe @('pull', '--ff-only')

    Write-Host "Installing dependencies..." -ForegroundColor Cyan
    Invoke-Checked $Py @('-m', 'pip', 'install', '--upgrade', 'pip')
    Invoke-Checked $Py @('-m', 'pip', 'install', '-r', $VenvRequirements)

    Write-Host "Running JavaScript tests..." -ForegroundColor Cyan
    Invoke-Checked node.exe @('--test', 'tests/test_processing_overlay.js')

    Write-Host "Running Python tests..." -ForegroundColor Cyan
    Invoke-Checked $Py @('-m', 'unittest', 'discover', '-s', 'tests', '-t', '.')

    Write-Host "All tests passed. Starting Uvicorn..." -ForegroundColor Green
    Invoke-Checked $Py @('-m', 'uvicorn', $App, '--reload', '--host', '127.0.0.1', '--port', "$Port", '--log-level', 'debug')
}
