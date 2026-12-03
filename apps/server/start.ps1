param(
    [ValidateSet('local', 'pg')]
    [string]$Mode = 'local'
)

$ErrorActionPreference = 'Stop'
$env:HF_HOME = 'D:\files\huggingface'

Push-Location $PSScriptRoot
try {
    $entryPoint = if ($Mode -eq 'pg') { 'dev_pg.py' } else { 'dev_local.py' }
    & uv run --frozen python $entryPoint
    if ($LASTEXITCODE -ne 0) {
        throw "Server exited with code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
