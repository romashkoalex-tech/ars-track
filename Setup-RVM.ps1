param([switch] $Cuda)

$ErrorActionPreference = 'Stop'

$rvmRuntime = Join-Path $PSScriptRoot '.runtime'
$rvmUv = Join-Path $rvmRuntime 'uv\uv.exe'
if (-not (Test-Path -LiteralPath $rvmUv -PathType Leaf)) {
    throw 'Run Setup.ps1 first or extract the complete portable AR:S_Track archive.'
}

function Invoke-RvmTool {
    param([string] $Executable, [string[]] $Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable exited with code $LASTEXITCODE." }
}

$rvmPythonVersion = '3.12.9'
$rvmPythonDir = Join-Path $rvmRuntime 'python'
$rvmBase = Join-Path $rvmPythonDir "cpython-$rvmPythonVersion-windows-x86_64-none\python.exe"
if (-not (Test-Path -LiteralPath $rvmBase -PathType Leaf)) {
    Invoke-RvmTool $rvmUv @('python', 'install', '--no-bin', '--install-dir', $rvmPythonDir, $rvmPythonVersion)
}
$rvmEnvironment = Join-Path $rvmRuntime 'rvm-venv'
$rvmPython = Join-Path $rvmEnvironment 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $rvmPython -PathType Leaf)) {
    Invoke-RvmTool $rvmUv @('venv', '--allow-existing', '--python', $rvmBase, $rvmEnvironment)
}
Invoke-RvmTool $rvmUv @('pip', 'install', '--link-mode', 'copy', '--python', $rvmPython,
    'numpy==1.26.4', 'opencv-python-headless==4.11.0.86', 'onnxruntime==1.22.1')

# Published MobileNetV3 FP32 model from the authors' v1.0.0 release.
$rvmAsset = 'rvm_mobilenetv3_fp32.onnx'
$rvmAssetSize = 14975696L
$rvmAssetHash = '88D4531297118F595BF2FD60F6F566AEC2E559393802D1F436C380F0CBBD2828'
$rvmModels = Join-Path $rvmRuntime 'models'
New-Item -ItemType Directory -Path $rvmModels -Force | Out-Null
$rvmWeights = Join-Path $rvmModels $rvmAsset

function Test-RvmAsset {
    param([string] $Path)
    return ((Test-Path -LiteralPath $Path -PathType Leaf) -and
        (Get-Item -LiteralPath $Path).Length -eq $rvmAssetSize -and
        (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $rvmAssetHash)
}

if (-not (Test-RvmAsset $rvmWeights)) {
    $rvmPending = "$rvmWeights.$([Guid]::NewGuid().ToString('N')).download"
    try {
        Write-Host 'Downloading official Robust Video Matting MobileNetV3 model.'
        Invoke-RvmTool 'curl.exe' @('-fsSL', '--retry', '3', '--max-time', '120', '--output', $rvmPending,
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/$rvmAsset")
        if (-not (Test-RvmAsset $rvmPending)) {
            throw 'SHA-256 or size mismatch for the official RVM model.'
        }
        Invoke-RvmTool $rvmPython @('-c', 'import os, sys; os.replace(sys.argv[1], sys.argv[2])',
            $rvmPending, $rvmWeights)
    } finally {
        if (Test-Path -LiteralPath $rvmPending -PathType Leaf) { Remove-Item -LiteralPath $rvmPending }
    }
}

$rvmTest = @'
import sys
import cv2
import numpy as np
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 2
session = ort.InferenceSession(sys.argv[1], sess_options=options, providers=['CPUExecutionProvider'])
inputs = {
    'src': np.zeros((1, 3, 48, 64), dtype=np.float32),
    'downsample_ratio': np.ones(1, dtype=np.float32),
}
inputs.update({f'r{i}i': np.zeros((1, 1, 1, 1), dtype=np.float32) for i in range(1, 5)})
alpha = session.run(['pha'], inputs)[0]
if alpha.shape != (1, 1, 48, 64) or not np.isfinite(alpha).all():
    raise RuntimeError('RVM CPU check produced an unexpected alpha result.')
print('Robust Video Matting MobileNetV3 CPU runtime ready.')
'@
Invoke-RvmTool $rvmPython @('-X', 'utf8', '-c', $rvmTest, $rvmWeights)

if ($Cuda) {
    $rvmGpuEnvironment = Join-Path $rvmRuntime 'rvm-gpu-venv'
    $rvmGpuPython = Join-Path $rvmGpuEnvironment 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $rvmGpuPython -PathType Leaf)) {
        Invoke-RvmTool $rvmUv @('venv', '--allow-existing', '--python', $rvmBase, $rvmGpuEnvironment)
    }
    Invoke-RvmTool $rvmUv @('pip', 'install', '--link-mode', 'copy', '--python', $rvmGpuPython,
        'numpy==1.26.4', 'opencv-python-headless==4.11.0.86', 'onnxruntime-gpu==1.22.0')
    $rvmCudaTest = @'
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, sys.argv[1])
from camtrack.rvm_worker import _CUDA, _Sequence

model = Path(sys.argv[2])
sequence = _Sequence(model, np.ones(1, dtype=np.float32), _CUDA)
alpha = sequence.alpha(np.zeros((1, 3, 48, 64), dtype=np.float32), model)
if alpha.shape != (1, 1, 48, 64) or not np.isfinite(alpha).all():
    raise RuntimeError('RVM CUDA check produced an unexpected alpha result.')
print('Robust Video Matting MobileNetV3 CUDA runtime ready.')
'@
    try {
        Invoke-RvmTool $rvmGpuPython @('-X', 'utf8', '-c', $rvmCudaTest, $PSScriptRoot, $rvmWeights)
    } catch {
        Write-Host 'Installing CUDA 12 and cuDNN 9 runtime libraries for RVM.'
        Invoke-RvmTool $rvmUv @('pip', 'install', '--link-mode', 'copy', '--python', $rvmGpuPython,
            'onnxruntime-gpu[cuda,cudnn]==1.22.0', 'nvidia-cublas-cu12==12.8.4.1', 'nvidia-cudnn-cu12==9.10.2.21')
        Invoke-RvmTool $rvmGpuPython @('-X', 'utf8', '-c', $rvmCudaTest, $PSScriptRoot, $rvmWeights)
    }
}
