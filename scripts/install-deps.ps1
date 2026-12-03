[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('pytorch-cuda', 'onnx', 'onnx-openvino', 'onnx-cuda')]
    [string]$Backend,

    [switch]$Dev
)

$ErrorActionPreference = 'Stop'

if (-not (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue)) {
    Write-Error 'uv was not found on PATH. Install uv: https://docs.astral.sh/uv/getting-started/installation/'
    exit 1
}

$projectDirectory = Join-Path (Split-Path $PSScriptRoot -Parent) 'apps\server'
if (-not (Test-Path (Join-Path $projectDirectory 'pyproject.toml') -PathType Leaf)) {
    Write-Error "Project manifest not found in $projectDirectory"
    exit 1
}

$syncArguments = @('sync', '--frozen', '--extra', $Backend)
if ($Dev) {
    $syncArguments += @('--extra', 'dev')
}

Push-Location $projectDirectory
try {
    Write-Host "Installing server dependencies for backend: $Backend"
    & uv @syncArguments
    $installExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $installExitCode
