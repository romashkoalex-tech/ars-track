param([switch] $Depth, [switch] $Matte)

$ErrorActionPreference = 'Stop'
$passRuntime = Join-Path $PSScriptRoot '.runtime'
$passUv = Join-Path $passRuntime 'uv\uv.exe'
if (-not (Test-Path -LiteralPath $passUv -PathType Leaf)) {
    throw 'Run Setup.ps1 first or extract the complete portable AR:S_Track archive.'
}
if (-not $Depth -and -not $Matte) { $Depth = $Matte = $true }

function Invoke-PassTool {
    param([string] $Executable, [string[]] $ToolArguments)
    & $Executable @ToolArguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable exited with code $LASTEXITCODE." }
}

function New-PassEnvironment {
    param([string] $Name, [string] $Version)
    $base = Join-Path $passRuntime 'python'
    $interpreter = Join-Path $base "cpython-$Version-windows-x86_64-none\python.exe"
    if (-not (Test-Path -LiteralPath $interpreter -PathType Leaf)) {
        Invoke-PassTool $passUv @('python', 'install', '--no-bin', '--install-dir', $base, $Version) | Out-Host
    }
    $folder = Join-Path $passRuntime $Name
    Invoke-PassTool $passUv @('venv', '--allow-existing', '--python', $interpreter, $folder) | Out-Host
    return (Join-Path $folder 'Scripts\python.exe')
}

function Get-PassAsset {
    param([string] $Folder, [string] $Name, [string] $Url, [string] $Sha256)
    $directory = Join-Path $passRuntime $Folder
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $path = Join-Path $directory $Name
    if ((Test-Path -LiteralPath $path -PathType Leaf) -and
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -eq $Sha256) {
        return $path
    }
    $temporary = "$path.$([Guid]::NewGuid().ToString('N')).download"
    try {
        Write-Host "Downloading $Name"
        Invoke-PassTool 'curl.exe' @('-fL', '--retry', '3', '--silent', '--show-error', '--output', $temporary, $Url)
        if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash -ne $Sha256) {
            throw "SHA-256 mismatch for $Name."
        }
        Move-Item -LiteralPath $temporary -Destination $path -Force
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
    return $path
}

$python = New-PassEnvironment 'passes-venv' '3.12.9'
Invoke-PassTool $passUv @(
    'pip', 'install', '--link-mode', 'copy', '--python', $python,
    '--index', 'https://download.pytorch.org/whl/cu128', '--index-strategy', 'unsafe-best-match',
    'torch==2.8.0+cu128', 'torchvision==0.23.0+cu128', 'numpy==2.2.6',
    'opencv-python-headless==4.13.0.92', 'tqdm==4.67.1'
)

if ($Depth) {
    Invoke-PassTool $passUv @(
        'pip', 'install', '--link-mode', 'copy', '--python', $python,
        'easydict==1.13', 'einops==0.8.2'
    )
    $source = Get-PassAsset 'downloads' 'video-depth-anything-4f5ae23172ba60fd7bc11ef671cca678842c7072.zip' `
        'https://codeload.github.com/DepthAnything/Video-Depth-Anything/zip/4f5ae23172ba60fd7bc11ef671cca678842c7072' `
        '012dc88e5feb7e51f5794f9b8013f4c786aa3d61c60b8e0c3c5a45e1e0feb7c5'
    $null = Get-PassAsset 'models' 'video_depth_anything_vits.pth' `
        'https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth' `
        '13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609'
    $installVideoDepth = @'
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import sys

root = Path(sys.argv[2])
with ZipFile(sys.argv[1]) as archive:
    for member in archive.namelist():
        path = PurePosixPath(member)
        if path.is_absolute() or ".." in path.parts or ":" in member or "\\" in member:
            raise ValueError(f"Unexpected archive path {member}")
        parts = path.parts[1:]
        if parts == ("LICENSE",) or (parts and parts[0] in ("video_depth_anything", "utils") and path.suffix == ".py"):
            destination = root.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(member))
sys.path.insert(0, str(root))
from video_depth_anything.video_depth import VideoDepthAnything
print("Video Depth Anything ready")
'@
    Invoke-PassTool $python @('-X', 'utf8', '-c', $installVideoDepth, $source, (Join-Path $passRuntime 'video-depth'))
}

if ($Matte) {
    Invoke-PassTool $passUv @(
        'pip', 'install', '--link-mode', 'copy', '--python', $python,
        'numpy==2.2.6', 'PyMatting==1.1.16', 'setuptools', 'wheel',
        'hydra-core==1.3.2', 'iopath==0.1.10'
    )
    $previous = $env:SAM2_BUILD_CUDA
    try {
        $env:SAM2_BUILD_CUDA = '0'
        Invoke-PassTool $passUv @(
            'pip', 'install', '--link-mode', 'copy', '--python', $python, '--no-build-isolation', '--no-deps',
            'https://github.com/facebookresearch/sam2/archive/2b90b9f5ceec907a1c18123530e92e794ad901a4.zip'
        )
    } finally {
        $env:SAM2_BUILD_CUDA = $previous
    }
    $null = Get-PassAsset 'models' 'sam2.1_hiera_tiny.pt' `
        'https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/de431c4043854a71d8101e17995dfe596bf101a5/sam2.1_hiera_tiny.pt' `
        '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
    Invoke-PassTool $python @('-c', 'import torch, cv2; from sam2.build_sam import build_sam2_video_predictor; from pymatting import estimate_alpha_cf; print("SAM 2.1 ready")')
}
