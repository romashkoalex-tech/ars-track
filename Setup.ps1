param([switch] $WithoutSplats, [switch] $WithoutGsplat, [string] $GsplatBlackwellWheel)

$ErrorActionPreference = 'Stop'
$trackerRuntime = Join-Path $PSScriptRoot '.runtime'
$trackerDownloads = Join-Path $trackerRuntime 'downloads'
New-Item -ItemType Directory -Path $trackerRuntime,$trackerDownloads -Force | Out-Null

function Invoke-TrackerTool {
    param([string] $Executable, [string[]] $ToolArguments)
    & $Executable @ToolArguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with code $LASTEXITCODE."
    }
}

function Get-TrackerDownload {
    param([string] $Name, [string] $Url, [string] $Sha256)
    $destination = Join-Path $trackerDownloads $Name
    if ((Test-Path -LiteralPath $destination) -and (
        (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -eq $Sha256
    )) {
        return $destination
    }
    $temporary = "$destination.$([Guid]::NewGuid().ToString('N')).download"
    try {
        Write-Host "Downloading $Name"
        Invoke-TrackerTool 'curl.exe' @(
            '-fL', '--retry', '3', '--retry-delay', '2', '--silent', '--show-error',
            '--output', $temporary, $Url
        )
        if ((Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash -ne $Sha256) {
            throw "SHA-256 mismatch for $Name."
        }
        Move-Item -LiteralPath $temporary -Destination $destination -Force
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
    return $destination
}

function Install-TrackerArchive {
    param(
        [string] $Name, [string] $Url, [string] $Sha256, [string] $Folder, [string] $Marker,
        [switch] $StripRoot
    )
    $destination = Join-Path $trackerRuntime $Folder
    if (Test-Path -LiteralPath (Join-Path $destination $Marker) -PathType Leaf) { return }
    $archive = Get-TrackerDownload $Name $Url $Sha256
    New-Item -ItemType Directory -Path $destination -Force | Out-Null
    $extractArguments = @('-xf', $archive, '-C', $destination)
    if ($StripRoot) { $extractArguments += @('--strip-components', '1') }
    Invoke-TrackerTool 'tar.exe' $extractArguments
    if (-not (Test-Path -LiteralPath (Join-Path $destination $Marker) -PathType Leaf)) {
        throw "The $Name package did not contain $Marker."
    }
}

Install-TrackerArchive 'uv-0.13.9-win64.zip' `
    'https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-pc-windows-msvc.zip' `
    'edd61f7f5728a56cc62455386661860bdfc7bab65872f39b0c25bdcc1d8e1beb' 'uv' 'uv.exe'
Install-TrackerArchive 'colmap-4.2.1-windows-cuda.zip' `
    'https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip' `
    'e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881' 'colmap' 'bin\colmap.exe'
Install-TrackerArchive 'ffmpeg-8.1.3-win64-lgpl-shared.zip' `
    'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-11-24-12-41/ffmpeg-n8.1.3-41-ga8029b6528-win64-lgpl-shared-8.1.zip' `
    'dbed3e64d68de76472bf2cd0b0f3250384fb96bac14b635a708e998f6e1d6996' 'ffmpeg' 'bin\ffmpeg.exe' -StripRoot

$trackerUv = Join-Path $trackerRuntime 'uv\uv.exe'
$trackerPythonDir = Join-Path $trackerRuntime 'python'
New-Item -ItemType Directory -Path $trackerPythonDir -Force | Out-Null

function Get-TrackerPython {
    Get-ChildItem -LiteralPath $trackerPythonDir -Directory -Filter 'cpython-3.12.*' |
        Sort-Object LastWriteTime -Descending |
        ForEach-Object { Join-Path $_.FullName 'python.exe' } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1
}

$trackerPython = Get-TrackerPython
if (-not $trackerPython) {
    Invoke-TrackerTool $trackerUv @('python', 'install', '--install-dir', $trackerPythonDir, '3.12')
    $trackerPython = Get-TrackerPython
    if (-not $trackerPython) { throw 'Python was not found in the local runtime.' }
}

function New-TrackerEnvironment {
    param([string] $Name, [string] $BasePython = $trackerPython)
    $destination = [IO.Path]::GetFullPath((Join-Path $trackerRuntime $Name))
    $runtimePrefix = [IO.Path]::GetFullPath($trackerRuntime) + [IO.Path]::DirectorySeparatorChar
    if (-not $destination.StartsWith($runtimePrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The virtual environment must be located in the local runtime directory.'
    }
    $python = Join-Path $destination 'Scripts\python.exe'
    if ((Test-Path -LiteralPath $python -PathType Leaf) -and (
        (& $python -c 'import sys; print(sys.base_prefix)' 2>$null) -eq (Split-Path -Parent $BasePython)
    )) {
        return $python
    }
    if ((Test-Path -LiteralPath $destination) -and (
        (Get-Item -LiteralPath $destination -Force).Attributes -band [IO.FileAttributes]::ReparsePoint
    )) {
        throw 'The virtual environment path is a symbolic link or junction.'
    }
    Invoke-TrackerTool $trackerUv @('venv', '--clear', '--python', $BasePython, $destination) | Out-Host
    return $python
}

$trackerAppPython = New-TrackerEnvironment 'venv'
Invoke-TrackerTool $trackerUv @(
    'pip', 'install', '--link-mode', 'copy', '--python', $trackerAppPython,
    '-r', (Join-Path $PSScriptRoot 'requirements.txt')
)
Invoke-TrackerTool $trackerAppPython @('-c', 'import cv2, numpy, PySide6, OpenEXR, numba, plyfile')

if (-not $WithoutSplats) {
    Install-TrackerArchive 'brush-app-v0.3.0.zip' `
        'https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-pc-windows-msvc.zip' `
        'b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6' 'brush' 'brush_app.exe'
    Invoke-TrackerTool (Join-Path $trackerRuntime 'brush\brush_app.exe') @('--version')
    Install-TrackerArchive 'spirula-2026.11.27-windows-vulkan-x86_64.zip' `
        'https://github.com/harry7557558/spirula-studio/releases/download/v2026.11.27/spirula-2026.11.27-windows-vulkan-x86_64.zip' `
        '0b728d3dcb50a1f1569dd2b64d5de18ffcf3905932908d52a4b723cdd5b54236' 'spirula' 'spirula.exe'
    Invoke-TrackerTool (Join-Path $trackerRuntime 'spirula\spirula.exe') @('--lang', 'en', '--help') | Out-Null

    if (-not $WithoutGsplat) {
        # The upstream Windows gsplat wheel uses CPython 3.10 and PyTorch 2.4/CUDA 12.4.
        $gsplatBase = 'python\cpython-3.10.22-windows-x86_64-none'
        Install-TrackerArchive 'cpython-3.10.22+20261003-x86_64-pc-windows-msvc-install_only_stripped.tar.gz' `
            'https://github.com/astral-sh/python-build-standalone/releases/download/20261003/cpython-3.10.22%2B20261003-x86_64-pc-windows-msvc-install_only_stripped.tar.gz' `
            '0ce921091537e76b871333be49fe225940854c17a21be914b792470716abb2a0' $gsplatBase 'python.exe' -StripRoot
        $gsplatPython = New-TrackerEnvironment 'gsplat-venv' (Join-Path $trackerRuntime "$gsplatBase\python.exe")
        $gsplatWheel = Get-TrackerDownload 'gsplat-1.5.3+pt24cu124-cp310-cp310-win_amd64.whl' `
            'https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl' `
            '62fae62e2cf233233527ba890fd322825476118edd4bd27a4e6cb36b1723003e'
        Invoke-TrackerTool $trackerUv @(
            'pip', 'install', '--link-mode', 'copy', '--python', $gsplatPython,
            '--index', 'https://download.pytorch.org/whl/cu124', '--index-strategy', 'unsafe-best-match',
            'torch==2.4.1+cu124'
        )
        Invoke-TrackerTool $trackerUv @(
            'pip', 'install', '--link-mode', 'copy', '--python', $gsplatPython,
            $gsplatWheel, 'numpy==2.2.6', 'opencv-python-headless==4.13.0.92', 'plyfile==1.1.3', 'packaging==26.2'
            'setuptools==81.0.0'
        )
        Invoke-TrackerTool $gsplatPython @(
            '-c', 'import cv2, torch, plyfile; from gsplat import csrc; from gsplat.cuda._backend import _C; assert _C is csrc'
        )
        Write-Host 'gsplat CUDA 12.4 ready.'

        if ($GsplatBlackwellWheel) {
            $blackwellWheel = Get-Item -LiteralPath $GsplatBlackwellWheel
            if ($blackwellWheel.PSIsContainer -or $blackwellWheel.Extension -ne '.whl') {
                throw 'Provide a compiled Windows CPython 3.12 gsplat wheel for CUDA 12.8 and sm_120.'
            }
            $blackwellPython = New-TrackerEnvironment 'gsplat-blackwell-venv'
            Invoke-TrackerTool $trackerUv @(
                'pip', 'install', '--link-mode', 'copy', '--python', $blackwellPython,
                '--index', 'https://download.pytorch.org/whl/cu128', '--index-strategy', 'unsafe-best-match',
                'torch==2.8.0+cu128'
            )
            Invoke-TrackerTool $trackerUv @(
                'pip', 'install', '--link-mode', 'copy', '--python', $blackwellPython,
                $blackwellWheel.FullName, 'numpy==2.2.6', 'opencv-python-headless==4.13.0.92', 'plyfile==1.1.3',
                'packaging==26.4', 'setuptools==84.2.1'
            )
            Invoke-TrackerTool $blackwellPython @(
                '-c', 'import torch; from gsplat import csrc; from gsplat.cuda._backend import _C; assert torch.version.cuda == "12.8" and _C is csrc'
            )
            Write-Host 'Installed the gsplat CUDA 12.8 runtime for Blackwell (sm_120).'
        }
    }

    $rendererPython = New-TrackerEnvironment 'splat-venv'
    $open3dName = 'open3d-0.20.0-cp312-cp312-win_amd64.whl'
    if (-not (Test-Path -LiteralPath (Join-Path $trackerRuntime 'splat-venv\Lib\site-packages\open3d'))) {
        $wheel = Get-TrackerDownload $open3dName `
            "https://github.com/isl-org/Open3D/releases/download/v0.20.0/$open3dName" `
            '60010f21d44f13557ba007893bc13a69827faa4dc49eedd923d1397096c20d92'
        Invoke-TrackerTool $trackerUv @('pip', 'install', '--link-mode', 'copy', '--python', $rendererPython, $wheel)
    }
    Invoke-TrackerTool $rendererPython @('-c', 'import open3d')
}

Write-Host "Ready. Open 'Start ARS_Track.cmd'."
