@echo off
setlocal
set "SPLATS_PROJECT_ROOT=%~dp0"
set "SPLATS_LAUNCHER=%SPLATS_PROJECT_ROOT%.runtime\app\pythonw.exe"
if not exist "%SPLATS_LAUNCHER%" set "SPLATS_LAUNCHER=%SPLATS_PROJECT_ROOT%.runtime\venv\Scripts\pythonw.exe"
if not exist "%SPLATS_LAUNCHER%" (
    echo AR:S_Track runtime is missing.
    echo Extract the complete Windows archive, or run Setup.ps1 for a source checkout.
    pause
    exit /b 1
)
start "" /D "%SPLATS_PROJECT_ROOT%." "%SPLATS_LAUNCHER%" -X utf8 -m camtrack %*
