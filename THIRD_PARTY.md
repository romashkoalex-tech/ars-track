# Сторонние компоненты AR:S_Track

Скрипты установки получают инструменты и модели из их исходных поставок. При распространении собранного приложения учитывайте условия каждой выбранной поставки и сохраните её уведомления об авторских правах. Версии и источники загрузки доступны в скриптах. [Setup.ps1](Setup.ps1) · [Setup-Passes.ps1](Setup-Passes.ps1) · [Упаковка](packaging/build_portable.py)

| Компонент | Источник условий и уведомлений |
| --- | --- |
| Python, Qt for Python и uv | [Python](https://docs.python.org/3.12/license.html) · [Qt for Python](https://doc.qt.io/qtforpython-6/licenses.html) · [uv](https://github.com/astral-sh/uv#license) |
| COLMAP, FFmpeg, Blender | [COLMAP](https://github.com/colmap/colmap/blob/4.2.1/COPYING.txt) · [FFmpeg](https://ffmpeg.org/legal.html) · [Blender](https://www.blender.org/about/license/) |
| gsplat, Spirula, Brush, Open3D | [gsplat](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/LICENSE) · [Spirula](https://github.com/harry7557558/spirula-studio/blob/v2026.11.27/LICENSE) · [Brush](https://github.com/ArthurBrussee/brush/blob/v0.3.0/LICENSE) · [Open3D](https://github.com/isl-org/Open3D/blob/v0.20.0/LICENSE) |
| PyTorch и ONNX Runtime | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| Обработка изображений и PLY | [OpenCV](https://github.com/opencv/opencv/blob/4.x/LICENSE) · [OpenEXR](https://github.com/AcademySoftwareFoundation/openexr/blob/main/LICENSE.md) · [plyfile · GPL-3.0-or-later](https://github.com/dranjan/python-plyfile) |
| CUDA и Microsoft Visual C++ Runtime | [CUDA](https://docs.nvidia.com/cuda/eula/) · [Visual C++](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) |
| SAM 2.1 и SAM 3.1 | [SAM 2.1](https://github.com/facebookresearch/sam2/blob/main/LICENSE) · [SAM 3.1](https://huggingface.co/facebook/sam3.1) |
| Robust Video Matting, Video Depth Anything и PP-LiteSeg | [RVM](https://github.com/PeterL1n/RobustVideoMatting) · [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything#license) · [PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg/blob/release/2.10/LICENSE) |
| Шрифт Roboto в PDF-руководствах | [Roboto 2.138](https://github.com/googlefonts/roboto-2/releases/tag/v2.138) · [Лицензия Roboto](docs/guide/Roboto-LICENSE.txt) |

Лицензии Python-пакетов поставляются вместе с самими пакетами. Сопроводительные файлы зависимостей Rust PNG-обработчика включаются в `.runtime/rgb-png/licenses/` переносимой сборки.

Титульная иллюстрация создана для AR:S_Track. Скриншоты в README и PDF сделаны в приложении на процедурном шоте Calibration Studio. [Описание титульной иллюстрации](camtrack/assets/splash-city-prompt.md)
