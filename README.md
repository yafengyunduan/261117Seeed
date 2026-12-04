# B601-DM + D405：抓放与电梯交互

本项目使用 B601-DM 机械臂和 RealSense D405 完成抓放、呼叫电梯、按楼层键和识别到站楼层。
Linux 工作站可用 PyTorch 推理。Jetson Orin NX 可通过 TensorRT 加速 YOLOE 与 PP-OCRv6，并在 SSH 终端查看实时识别结果。[Jetson 部署](docs/jetson.md)

## 入口

| 程序 | 用途 |
|---|---|
| `scripts/261113_my_elevator_journey.py` | 推荐总流程：抓放 → 外呼 → 轿内楼层按键 → LCD 到站识别 |
| `scripts/261110_my_grasp_then_elevator.py --floor 3` | 抓放后自动选择指定楼层 |
| `scripts/261105_my_main.py` | 原夹取/电梯模式选择入口 |
| `scripts/261112_my_call_panel.py` | 独立上下行两键识别 |
| `scripts/261113_my_floor_display.py` | 独立 LCD 楼层识别 |

其他日期脚本保留供独立视觉调试与现有回归测试调用；`scripts/main.py`、`object_detection.py` 为上游基线。

## 新机器上运行无设备模拟

使用 Conda 或 Miniforge 创建 Python 3.10 环境。

```bash
git clone https://github.com/yafengyunduan/261117Seeed.git rebot_grasp
cd rebot_grasp
conda env create -f environment.yml
conda activate rebotarm
python -m pip install opencv-python==4.11.0.86
python scripts/261113_my_elevator_journey.py --simulate
```

`--simulate` 使用仓库自带的 URDF 和合成数据验证流程及几何计划。
完整的离线回归测试使用下方的视觉环境，命令为 `python -m unittest discover -s tests`。

## 安装视觉依赖和模型

以下命令安装 CPU 版 PyTorch，可用于工作站和 Jetson TensorRT 的 Python 环境。工作站需要 PyTorch CUDA 时，从 PyTorch 官方安装适合驱动的 `2.14.1` 与 `0.29.1` 构建，再继续执行依赖安装和模型下载。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
python -m pip install -r requirements.txt
python scripts/check_runtime_assets.py --download
```

下载命令从固定的 Ultralytics 和 RapidOCR 发布版本取得 YOLOE、MobileCLIP、OCR 权重和字典，逐个校验大小与 SHA256。也可以从以前的工作目录复制资源，再运行 `python scripts/check_runtime_assets.py --models-only`。[资源清单](resources/runtime_assets.json)

Linux x86-64 上接 D405 时，在同一环境安装 `python -m pip install pyrealsense2==2.59.1.11053`。Orin NX 的 RealSense 和 TensorRT 使用对应的 JetPack 部署步骤。[Jetson 部署](docs/jetson.md)

## 准备设备标定

使用原来那套相机和机械臂安装时，从原工作目录复制相应标定。换相机或改变相机相对机械臂的安装时，为新设备重新标定。

- `config/calibration/realsense_d405/intrinsics.npz`
- `config/calibration/realsense_d405/hand_eye.npz`

当前 B601 控制 SDK 的运行源码、配置、DM/RS URDF 与 Mesh 已随仓库保留。
入口从仓库内加载这份 SDK。来源和逐文件哈希见 [source_provenance.json](resources/source_provenance.json)。

## 使用相机或机械臂

补齐依赖和模型后，可先用 CPU 做相机预览。

```bash
python scripts/261113_my_elevator_journey.py --dry-run --device cpu --ocr-device cpu
```

工作站配置 PyTorch CUDA 和设备标定后，用下列命令执行真实动作。

```bash
python scripts/261113_my_elevator_journey.py --execute --device 0 --ocr-device cuda
```

Jetson 完成引擎构建后可运行 `scripts/rebot-run --dry-run` 预览，或运行 `scripts/rebot-run` 执行真实动作。[Jetson 部署](docs/jetson.md)

- G 抓取后放置；N 跳过当前阶段。
- 抬头后 C 开始外呼识别，U/D 选择上下行。
- 人工进入轿厢并站稳后 C 继续，输入楼层数字，停顿后自动提交，无需回车。
- 楼层阶段已确认的缓存持续保留；`memory=[...]` 列出缓存，R 清空。执行前仍核对图像、深度和位姿。
- 按完楼层键或按 N 跳过后，机械臂进入 LCD 观察姿态。按 C 开始识别和计时，等待 C 或识别期间按 N 回零退出。
- Q 正常回零退出；空格/ESC 停止，不追加自动回零。

完整操作、失败回零和缓存边界说明见 [操作指南](docs/journey_guide.txt)。

## 参数集中修改

`config/261105_my_elevator.yaml`：

- `initial_poses.grasp_ready`：夹取预备位，XYZ 米、RPY 弧度、duration 秒。
- `initial_poses.call_view_deg`、`floor_view_deg`、`display_view_deg`：六轴绝对角度，单位度。
- `search_timeout_s` 分别设置外呼、楼层按键和 LCD 单轮搜索时间，当前为 10、15、10 秒。
- `search_retry_delta_deg` 设置每次超时抬头的 [J2, J3] 相对增量。当前从实测角度减 15°、减 25°，最多重试两次，各轴按 URDF 限位缩短动作。
- `grasp_place.xyz_m`：抓取后放置点，base 坐标系 end_link XYZ，米。
- `elevator.target_offset_base_m` 设置外呼和楼层按键共用的 base XYZ 补偿，当前为 `[0.043, 0.055, 0.023]` 米。
- `elevator.floor_cache_until_update`：当前总流程的楼层持续缓存开关。

`config/default.yaml` 的 `grasp_pipeline.grasp.target_offset_base_m` 设置夹取目标和前置点的 base XYZ 补偿，当前为 `[0.0, 0.050, 0.0]` 米。

`config/261113_my_journey.yaml` 管理停稳检查、到站超时和 LCD 识别阈值。
配置保留当前机器的实测调试值；坐标、工具偏移和补偿需结合实际安装核对。
软件到达估计表面不等于已经独立确认实体按钮触发，离线测试不替代实机可达性和碰撞检查。

## 发布内容

仓库包含运行源码、配置、测试样本、控制 SDK 和部署说明。模型由上游下载，TensorRT 引擎在目标 Jetson 上构建，标定取自实际设备。[第三方来源与授权](THIRD_PARTY.md)
