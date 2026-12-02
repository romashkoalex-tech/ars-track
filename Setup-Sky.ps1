param([string] $Archive)

$ErrorActionPreference = 'Stop'
$skyRuntime = Join-Path $PSScriptRoot '.runtime'
$skyUv = Join-Path $skyRuntime 'uv\uv.exe'
$skyPython = Join-Path $skyRuntime 'venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $skyUv -PathType Leaf) -or
    -not (Test-Path -LiteralPath $skyPython -PathType Leaf)) {
    throw 'Run Setup.ps1 first or extract the complete portable AR:S_Track archive.'
}

$skyArgs = @('-B', '-X', 'utf8', '-m', 'camtrack.sky_setup', '--uv', $skyUv)
if ($Archive) {
    $skyArgs += @('--archive', (Resolve-Path -LiteralPath $Archive).Path)
}
& $skyUv pip install --link-mode copy --python $skyPython 'onnxruntime==1.22.1'
if ($LASTEXITCODE -ne 0) { throw "ONNX Runtime installation failed with code $LASTEXITCODE." }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $skyPython @skyArgs
    if ($LASTEXITCODE -ne 0) { throw "PP-LiteSeg model installation failed with code $LASTEXITCODE." }
} finally {
    Pop-Location
}
