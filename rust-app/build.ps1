$ErrorActionPreference = 'Stop'

$arsCargo = (Get-Command cargo -ErrorAction SilentlyContinue).Source
if (-not $arsCargo) {
    throw 'Rust toolchain unavailable. Put cargo on PATH.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    if ($args.Count -eq 0) {
        & $arsCargo build --release --locked --bin ars-track-rgb-png
    } else {
        & $arsCargo @args
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
