param(
    [string] $Checkpoint,
    [switch] $Download
)

$ErrorActionPreference = 'Stop'
$samRuntime = Join-Path $PSScriptRoot '.runtime'
$samUv = Join-Path $samRuntime 'uv\uv.exe'
if (-not (Test-Path -LiteralPath $samUv -PathType Leaf)) {
    throw 'Run Setup.ps1 first or extract the complete portable AR:S_Track archive.'
}
if ($Checkpoint -and $Download) { throw 'Use either -Checkpoint or -Download.' }

$samCheckpointName = 'sam3.1_multiplex.pt'
$samCheckpointSize = 3502755717L
$samCheckpointHash = '0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6'
if ($Checkpoint) {
    $checkpointFile = Get-Item -LiteralPath $Checkpoint
    if ($checkpointFile.PSIsContainer -or $checkpointFile.Length -ne $samCheckpointSize -or
        (Get-FileHash -LiteralPath $checkpointFile.FullName -Algorithm SHA256).Hash -ne $samCheckpointHash) {
        throw 'Expected the original Meta SAM 3.1 checkpoint with the official SHA-256.'
    }
}

function Invoke-Sam31Tool {
    param([string] $Executable, [string[]] $Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable exited with code $LASTEXITCODE." }
}

$samPythonVersion = '3.12.9'
$samPythonDir = Join-Path $samRuntime 'python'
$samBase = Join-Path $samPythonDir "cpython-$samPythonVersion-windows-x86_64-none\python.exe"
if (-not (Test-Path -LiteralPath $samBase -PathType Leaf)) {
    Invoke-Sam31Tool $samUv @('python', 'install', '--no-bin', '--install-dir', $samPythonDir, $samPythonVersion)
}
$samEnvironment = Join-Path $samRuntime 'sam31-venv'
$samPython = Join-Path $samEnvironment 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $samPython -PathType Leaf)) {
    Invoke-Sam31Tool $samUv @('venv', '--allow-existing', '--python', $samBase, $samEnvironment)
}
Invoke-Sam31Tool $samUv @(
    'pip', 'install', '--link-mode', 'copy', '--python', $samPython,
    '--index', 'https://download.pytorch.org/whl/cu128',
    'torch==2.10.0+cu128', 'torchvision==0.25.0+cu128', 'numpy==1.26.4'
)

# SAM 3 imports pkg_resources and its inference paths need the additional
# packages below. Triton 3.6 pairs with PyTorch 2.10 and supplies Windows kernels.
Invoke-Sam31Tool $samUv @(
    'pip', 'install', '--link-mode', 'copy', '--python', $samPython,
    'numpy==1.26.4', 'opencv-python-headless==4.11.0.86', 'triton-windows==3.6.0.post26',
    'setuptools==80.9.0', 'wheel==0.45.1', 'timm==1.0.26', 'tqdm==4.67.1',
    'ftfy==6.1.1', 'regex==2026.11.25', 'iopath==0.1.10', 'huggingface_hub==0.36.0',
    'einops==0.8.2', 'scipy==1.15.3', 'scikit-image==0.25.2',
    'psutil==7.2.2', 'pycocotools==2.0.11', 'PyMatting==1.1.16'
)

$samRevision = '31cb7e624e4fe95301b1be1d4e809111593d2e45'
$samSourceHash = 'B5D93FA6F000AB42B1768E8C0F00074004165FABD55DFD9947347FA36FFD0A2F'
$samDownloads = Join-Path $samRuntime 'downloads'
New-Item -ItemType Directory -Path $samDownloads -Force | Out-Null
$samSource = Join-Path $samDownloads "sam3-$samRevision.zip"
if (-not (Test-Path -LiteralPath $samSource -PathType Leaf) -or
    (Get-FileHash -LiteralPath $samSource -Algorithm SHA256).Hash -ne $samSourceHash) {
    $pendingSource = "$samSource.$([Guid]::NewGuid().ToString('N')).download"
    try {
        Invoke-Sam31Tool 'curl.exe' @('-fsSL', '--retry', '3', '--output', $pendingSource,
            "https://codeload.github.com/facebookresearch/sam3/zip/$samRevision")
        if ((Get-FileHash -LiteralPath $pendingSource -Algorithm SHA256).Hash -ne $samSourceHash) {
            throw 'SHA-256 mismatch for the pinned Meta SAM 3.1 source archive.'
        }
        Move-Item -LiteralPath $pendingSource -Destination $samSource -Force
    } finally {
        if (Test-Path -LiteralPath $pendingSource -PathType Leaf) { Remove-Item -LiteralPath $pendingSource }
    }
}
Invoke-Sam31Tool $samUv @('pip', 'install', '--link-mode', 'copy', '--python', $samPython,
    '--no-build-isolation', '--no-deps', $samSource)

$samTest = @'
import cv2
import torch
from pymatting import estimate_alpha_cf
from sam3.model.edt import edt_triton
from sam3.model_builder import build_sam3_multiplex_video_predictor

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit('SAM 3.1 requires an NVIDIA GPU with native BF16 support and a CUDA-compatible driver.')
sample = torch.ones((1, 8, 8), dtype=torch.bool, device='cuda')
sample[:, 0, :] = False
if edt_triton(sample)[0, 3, 4].item() != 3.0:
    raise RuntimeError('The CUDA/Triton test produced an unexpected result.')
print('SAM 3.1 CUDA runtime ready')
'@
Invoke-Sam31Tool $samPython @('-X', 'utf8', '-c', $samTest)

$samModels = Join-Path $samRuntime 'models'
New-Item -ItemType Directory -Path $samModels -Force | Out-Null
$samWeights = Join-Path $samModels $samCheckpointName
if ($Checkpoint -and $checkpointFile.FullName -ne $samWeights) {
    $pendingWeights = "$samWeights.$([Guid]::NewGuid().ToString('N')).download"
    try {
        Copy-Item -LiteralPath $checkpointFile.FullName -Destination $pendingWeights
        if ((Get-FileHash -LiteralPath $pendingWeights -Algorithm SHA256).Hash -ne $samCheckpointHash) {
            throw 'The selected checkpoint changed while it was being copied.'
        }
        Invoke-Sam31Tool $samPython @('-c', 'import os, sys; os.replace(sys.argv[1], sys.argv[2])',
            $pendingWeights, $samWeights)
    } finally {
        if (Test-Path -LiteralPath $pendingWeights -PathType Leaf) { Remove-Item -LiteralPath $pendingWeights }
    }
}
if ($Download -and (-not (Test-Path -LiteralPath $samWeights -PathType Leaf) -or
    (Get-Item -LiteralPath $samWeights).Length -ne $samCheckpointSize -or
    (Get-FileHash -LiteralPath $samWeights -Algorithm SHA256).Hash -ne $samCheckpointHash)) {
    $samDownload = @'
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from huggingface_hub import get_token, hf_hub_url

target = Path(sys.argv[1])
expected_size = int(sys.argv[2])
expected_hash = sys.argv[3]
access_help = (
    'Request access at https://huggingface.co/facebook/sam3.1 and sign in using '
    '.runtime/sam31-venv/Scripts/hf.exe auth login before retrying -Download.'
)
token = get_token()
if not token:
    raise SystemExit(access_help)

url = hf_hub_url('facebook/sam3.1', target.name, revision='daa63191845a41281374e725f4c9e51c7a824460')
pending = target.with_name('.' + target.name + '.' + uuid4().hex + '.download')
block_size = 128 * 1024 ** 2

def download_block(output, start, stop):
    expected_range = f'bytes {start}-{stop}/{expected_size}'
    for attempt in range(4):
        request = Request(url, headers={'Range': f'bytes={start}-{stop}'})
        # urllib uses Windows certificate roots. Keep the Hugging Face token
        # on the initial request, since the official CDN redirect is signed.
        request.add_unredirected_header('Authorization', 'Bearer ' + token)
        output.seek(start)
        output.truncate()
        try:
            with urlopen(request, timeout=45) as source:
                if source.status != 206 or source.headers.get('Content-Range') != expected_range:
                    raise ValueError('Unexpected byte range')
                received = 0
                while chunk := source.read(1024 ** 2):
                    received += len(chunk)
                    if received > stop - start + 1:
                        raise ValueError('Oversized byte range')
                    output.write(chunk)
                if received != stop - start + 1:
                    raise ValueError('Incomplete byte range')
            return
        except (URLError, HTTPException, TimeoutError, ValueError) as exc:
            if isinstance(exc, HTTPError) and exc.code in (401, 403):
                raise SystemExit(access_help) from None
            if attempt == 3:
                raise SystemExit('Could not download the SAM 3.1 checkpoint over HTTPS. Retry or use -Checkpoint.') from None
            time.sleep(1 + attempt)

print('Downloading official SAM 3.1 checkpoint (3503 MB)', flush=True)
try:
    with pending.open('xb') as output:
        for start in range(0, expected_size, block_size):
            stop = min(start + block_size, expected_size) - 1
            download_block(output, start, stop)
            print(f'{(stop + 1) // 1024 ** 2} / {expected_size // 1024 ** 2} MiB', flush=True)
    with pending.open('rb') as checkpoint:
        if file_digest(checkpoint, 'sha256').hexdigest() != expected_hash:
            raise RuntimeError('SHA-256 mismatch for the downloaded SAM 3.1 checkpoint.')
    pending.replace(target)
finally:
    pending.unlink(missing_ok=True)
'@
    Invoke-Sam31Tool $samPython @('-X', 'utf8', '-c', $samDownload, $samWeights, $samCheckpointSize.ToString(),
        $samCheckpointHash)
}

if ($env:ARS_TRACK_SAM31_WEIGHTS) {
    $weightCheck = $env:ARS_TRACK_SAM31_WEIGHTS
} else {
    $weightCheck = $samWeights
}
if ((Test-Path -LiteralPath $weightCheck -PathType Leaf) -and
    (Get-Item -LiteralPath $weightCheck).Length -eq $samCheckpointSize) {
    Write-Host 'SAM 3.1 checkpoint ready.'
} else {
    Write-Host 'The SAM 3.1 checkpoint requires access at https://huggingface.co/facebook/sam3.1.'
    Write-Host 'Use -Checkpoint with the approved local file or -Download after authenticating.'
}
