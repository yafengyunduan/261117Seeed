# 在 Jetson Orin NX 上部署

已验证的设备组合为 JetPack 5、CUDA 11.4 和 TensorRT 8.5.2。YOLOE 使用 FP16，PP-OCRv6 使用关闭 TF32 的 FP32。引擎由目标设备的 TensorRT 生成。

## 配置 Python 和 D405

在克隆的仓库中，按主 README 创建 Python 3.10 环境、安装 CPU 版 PyTorch 和视觉依赖，并下载默认模型。Torch 为 CPU 版时，双引擎仍由 JetPack 的原生 TensorRT 在 GPU 上运行。[安装命令](../README.md#安装视觉依赖和模型)

用 `python -c 'import pyrealsense2 as rs; print(rs.__file__)'` 检查当前环境的 RealSense 绑定。JetPack 5 若需要为当前 Python 构建绑定，可用 librealsense 2.56.5 的源码。连接 D405 前按 RealSense 的 Jetson 指南配置相机驱动和 udev 权限。[RealSense Jetson 指南](https://github.com/realsenseai/librealsense/blob/v2.56.5/doc/installation_jetson.md) · [Python 绑定说明](https://github.com/realsenseai/librealsense/blob/v2.56.5/wrappers/python/readme.md)

```bash
sudo apt install build-essential libusb-1.0-0-dev libudev-dev libssl-dev pkg-config
python -m pip install 'cmake>=3.21,<4' ninja
git clone --depth 1 --branch v2.56.5 https://github.com/realsenseai/librealsense.git "$HOME/librealsense-2.56.5"
cmake -G Ninja -S "$HOME/librealsense-2.56.5" -B "$HOME/librealsense-2.56.5/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
  -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_INSTALL_RPATH="$CONDA_PREFIX/lib" -DBUILD_PYTHON_BINDINGS=ON \
  -DPython_EXECUTABLE="$(command -v python)" -DPYTHON_EXECUTABLE="$(command -v python)" \
  -DPYTHON_INSTALL_DIR="$CONDA_PREFIX/lib/python3.10/site-packages/pyrealsense2" \
  -DBUILD_WITH_CUDA=OFF -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
  -DBUILD_GLSL_EXTENSIONS=OFF -DBUILD_TOOLS=OFF -DIMPORT_DEPTH_CAM_FW=OFF
cmake --build "$HOME/librealsense-2.56.5/build" --parallel 3
cmake --install "$HOME/librealsense-2.56.5/build"
python -c 'import pyrealsense2 as rs; print(rs.__file__)'
```

## 构建两个 TensorRT 引擎

使用 JetPack 自带的 CUDA 和 TensorRT 8.5 开发库。在仓库根目录执行以下命令。`TRTEXEC` 与 `CUDA_HOME` 可以覆盖默认的 `/usr/src/tensorrt/bin/trtexec` 和 `/usr/local/cuda`。

```bash
sudo apt install build-essential libnvinfer-dev libnvinfer-plugin-dev
python -m pip install onnx==1.20.1 ml-dtypes==0.5.3
python scripts/check_runtime_assets.py --models-only
python scripts/build_jetson_engines.py
```

构建完成后，`models/261120_yoloe_tensorrt/` 和 `models/261120_ppocrv6_tensorrt/` 分别包含引擎、JSON 校验信息和原生接口库。更改 YOLOE 的权重或提示词顺序后，先移开原引擎目录，再重新构建。

## 在 SSH 终端启动

在已激活项目环境的终端运行。`--simulate` 使用合成流程，`--dry-run` 进入相机预览，省略模式参数会执行真实动作。

```bash
REBOT_PYTHON=python scripts/rebot-run --simulate
REBOT_PYTHON=python scripts/rebot-run --dry-run
REBOT_PYTHON=python scripts/rebot-run
```

启动时 `[YOLO]` 和 `[OCR]` 显示 TensorRT 与 `device=cuda:0`。识别到的抓取目标、外呼方向和楼层会在终端更新。`G` 抓放，`N` 跳过，`C` 确认，`U`/`D` 选择方向，`Q` 正常回零；楼层数字可直接键入。[按键与阶段](journey_guide.txt)

如需在任意目录使用 `rebot-run`，把仓库内的可执行文件链接到 PATH 里的目录。`REBOT_PYTHON` 可设为项目解释器的绝对路径；旧盒子的 `~/.local/share/rebotarm-jetson-preview/bin/python` 会被自动识别。

```bash
mkdir -p "$HOME/.local/bin"
ln -s "$(realpath scripts/rebot-run)" "$HOME/.local/bin/rebot-run"
```

执行真实动作前装入本机 D405 的手眼标定，并确认当前用户对控制器串口有读写权限。Ubuntu 默认串口归属 `dialout` 时，可用 `sudo usermod -aG dialout "$(id -un)"` 授权，重新登录后生效。[标定路径](../README.md#准备设备标定)

可以用 CPU 模式排查环境或相机。

```bash
python -u scripts/261113_my_elevator_journey.py \
  --dry-run --no-display --device cpu --ocr-device cpu
```
