param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CommandArgs
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root '.venv313\Scripts\python.exe'

if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found: $Python`nPlease check README section 1 first."
    exit 1
}

try { chcp 65001 > $null } catch {}
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

Push-Location $Root
try {
    & $Python -m lab.cli @CommandArgs
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
