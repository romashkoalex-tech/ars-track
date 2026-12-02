# AR:S_Track

**AR:S_Track 2027** is a local VFX application for camera tracking, scene reconstruction, and compositing. Import a shot, solve the camera, reconstruct the scene, and export mattes, geometry, or render passes from one node graph.

[Download the AR:S_Track 2027 public preview for Windows x64](https://github.com/romashkoalex-tech/ars-track/releases/tag/v2027)

Save the setup EXE and every companion BIN from the release in the same folder. Keep their original names and run the EXE.

Development continues based on public testing. For a bug report, include your Windows version, GPU and driver, steps to reproduce, and what you expected to happen. [Report a problem or share feedback](https://github.com/romashkoalex-tech/ars-track/issues)

![AR:S_Track in English with the plate and point cloud side by side in Shot + 3D](docs/guide/images/en/workspace.jpg)

*Shot + 3D displays the plate and point cloud above the node graph. The footage, points, and camera poses come from the synthetic Calibration Studio shot.*

## Features

| Workflow | What you can do |
| --- | --- |
| **Camera and lens** | Solve with COLMAP, mask moving objects, recover short gaps in camera poses, and review per-frame reprojection error. Correct lens distortion and refine poses using splats. |
| **Planar tracking** | Pick and edit four corners in the viewer, attach a still or video, and check alignment with a checkerboard. Prepare the insert with Crop and Resize. |
| **Matting** | Use SAM 2.1, SAM 3.1, or Robust Video Matting MobileNetV3. Edit and combine mattes with point and stroke prompts, brush tools, and edge refinement. |
| **Scene reconstruction** | Train 3DGS or 2DGS with automatic backend selection and sky masking. Reconstruct a mesh in its own node, remove stray fragments, and export PLY or textured OBJ. |
| **VFX passes and export** | Preview Z and alpha. Export OpenEXR with RGB, A, Z, coverage, normals, 3D positions, and optional feature channels. Export 16-bit PNG mattes, STMaps, cameras, and geometry. |
| **Workspace** | Review the frame and scene together in Shot + 3D, or work in a dedicated viewer. Choose a horizontal or vertical node graph with thumbnails, proxies, and cached node results. |

```mermaid
flowchart LR
    Plate["Footage"] --> Camera["Solve camera"]
    Plate --> Matte["Object matte"]
    Matte --> Mask["Tracking mask"]
    Mask --> Camera
    Camera --> Splats["Build splat scene"]
    Camera --> CamExport["Camera export"]
    Splats --> Mesh["Reconstruct Mesh"]
    Splats --> Passes["Export Splat VFX Passes"]
    Camera --> Passes
```

![Object matte in the English interface, with point prompts and alpha thumbnails in the graph](docs/guide/images/en/matte.jpg)

*Object matte shows foreground and background prompts over a reference mask from the synthetic shot.*

## Run from source

Run the following commands on Windows x64. `Setup.ps1` prepares a local environment with Python 3.12, COLMAP, FFmpeg, and the available reconstruction backends.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Setup.ps1
& '.\Start ARS_Track.cmd'
```

To switch the interface to English, use **Settings → Language → English**. Open a clip with **File → Import video…**, press `Tab` in the graph to add a node, and connect compatible ports. Click **Run node** in the properties panel. Double-click a node to display its result in the viewer, or use **Show output** to choose a port.

### Splat backends

| Backend | GPU API | Representation |
| --- | --- | --- |
| gsplat | NVIDIA CUDA | 3DGS and 2DGS |
| Spirula | Vulkan | 3DGS and 2DGS |
| Brush | wgpu | 3DGS |

**Auto** tries gsplat, then Spirula, with Brush as a fallback for 3DGS. To install the Vulkan and wgpu backends without gsplat, run `Setup.ps1 -WithoutGsplat`. You can select a Vulkan adapter by setting `SPIRULA_DEVICE` to part of its name. [Backend setup and RTX 50 options (Russian)](docs/workflow.md#запуск)

Install optional model support for depth and matte tools, RVM, SAM 3.1, or sky exclusion using the corresponding script. SAM 3.1 requires access to Meta's model weights. [Setup-Passes.ps1](Setup-Passes.ps1) · [Setup-RVM.ps1](Setup-RVM.ps1) · [Setup-SAM31.ps1](Setup-SAM31.ps1) · [Setup-Sky.ps1](Setup-Sky.ps1)

## Documentation and packaging

- The user guide covers node settings, viewer controls, and export workflows. Press `F1` in the English interface to open the English edition. [English user guide (PDF)](output/pdf/ARS_Track_2027_User_Guide_EN.pdf) · [Russian user guide (PDF)](output/pdf/ARS_Track_2027_User_Guide_RU.pdf)
- With the environment set up, use `packaging/build_portable.py` to build a portable Windows package or `packaging/build_installer.py` with Inno Setup to build an installer. Packaging uses Cargo to build the optimized RGB PNG worker for Windows x64. [Portable build](packaging/build_portable.py) · [Installer build](packaging/build_installer.py)
- GitHub Actions runs the graph, camera, planar tracking, depth, and mesh tests on Python 3.12 without a GPU or model weights. [Source checks](.github/workflows/checks.yml)
- [Interface profile editor (Russian)](tools/README.md) · [Third-party notices (Russian)](THIRD_PARTY.md)
