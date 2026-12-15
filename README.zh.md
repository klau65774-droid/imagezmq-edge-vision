# ImageZMQ Edge Vision

基于上游 [`jeffbass/imagezmq`](https://github.com/jeffbass/imagezmq)（MIT）构建的可选低延迟 OpenCV/ONNX 流媒体核心，上游基线提交为
`093b68cf23dd5603d1e01c0ca1f73aedad65bb46`。

原有 `ImageSender` 与 `ImageHub` 保持可用；独立的 `BaselineImageSender`/`BaselineImageHub` 保留用于同进程基准对照。

## 核心能力

- DEALER/ROUTER 可靠传输：显式 HWM/超时、HEARTBEAT/PONG、ACK 信用窗口、带种子的指数退避重连、相机身份和可选 CurveZMQ。
- 固定 66 字节 `IZQ2` 二进制头、CRC32、严格 dtype/shape/长度校验，默认单帧预算 16 MiB。
- 线程安全有界 `LatestFrameRingBuffer`，支持 `drop_oldest`、`drop_newest`、`block`。
- EWMA 自适应 JPEG 质量/缩放/FPS，以及 70/78/85°C 连续热节流策略。
- 高分辨率单调阶段时间戳、P50/P95/P99、Mbps、FPS、PSNR、SSIM。
- 视频、图像目录、USB OpenCV 相机和懒加载 Picamera2 帧源。
- 有界异步 ONNX Runtime 推理，支持线程调优和显式缓存复用。
- 带种子的弱网代理和 Hub 故障控制器，不需要 root 或 Linux `tc`。
- 使用真实视频、HaGRID 图像和 MobileNetV2 的五场景可复现 CLI 基准。

项目不包含 Web UI、仪表盘、消息代理或 FastAPI 服务。

## 架构

```mermaid
flowchart LR
    SRC[视频 / HaGRID / USB / Picamera2] --> ABR[ABR + 热策略]
    ABR --> ENC[RAW / JPEG / PNG + IZQ2]
    ENC --> DEALER[ReliableImageSender DEALER]
    DEALER --> LINK[直连 TCP 或带种子 ChaosProxy]
    LINK --> ROUTER[ReliableImageHub ROUTER]
    ROUTER --> GUARD[CRC / dtype / shape / 预算防护]
    GUARD --> RING[有界最新帧环形队列]
    RING --> ONNX[异步 ONNXInferenceWorker]
    ONNX --> TEL[阶段遥测 + 报告]
    ROUTER --> ACK[PONG / FRAME_ACK 信用]
    ACK --> DEALER
```

## 向后兼容

现有上游代码无需迁移：

```python
from imagezmq import ImageHub, ImageSender

# REQ/REP 与 PUB/SUB API 保持不变。
# sender.send_image(name, image)、sender.send_jpg(name, jpg)
# hub.recv_image()、hub.recv_jpg()、hub.send_reply(b"OK")
```

`ImageSender` / `ImageHub` 保持上游调用方式。它们的 NumPy 重建现在会拒绝非数值 dtype 和过大的 shape，并且每个旧套接字把单个入站 ZMQ 帧限制在 256 MiB。

## 可靠模式快速开始

在推理计算机运行 Hub：

```python
from imagezmq import ReliableImageHub

with ReliableImageHub("tcp://*:5555", auto_reply=True) as hub:
    while True:
        item = hub.recv_image(timeout_ms=1000)
        if item is None:
            continue
        camera_label, bgr_image = item
        # 处理 BGR 像素；hub.last_camera_id 是 DEALER 身份。
```

在每个发送端运行：

```python
from imagezmq import ReliableImageSender, VideoFileFrameSource

with (
    VideoFileFrameSource("video.avi", loop=True) as source,
    ReliableImageSender(
        "tcp://HUB_IP:5555",
        camera_id="pi-camera-1",
        codec="jpeg",
        jpeg_quality=85,
    ) as sender,
):
    while True:
        frame = source.read()
        if frame is not None:
            result = sender.send_image("front-door", frame)
            if result.dropped:
                print(result.status)
```

需要 ACK/RTT 结果时使用 `wait_for_ack=True`。手动 Hub 模式每次接收后调用 `send_reply()`；`auto_reply=True` 会自动确认。

## Raspberry Pi 4B/5 部署

Raspberry Pi OS 使用 CSI 相机时：

```bash
sudo apt update
sudo apt install python3-picamera2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[vision,inference]'
```

使用懒加载 Pi 帧源。导入 `imagezmq` 不会加载 Picamera2、OpenCV 或 ONNX Runtime；它们在实际调用视觉或推理 API 时才导入：

```python
from imagezmq import PiCamera2Source, ReliableImageSender

with (
    PiCamera2Source(width=1280, height=720) as camera,
    ReliableImageSender("tcp://HUB_IP:5555", camera_id="pi5-csi", codec="jpeg") as sender,
):
    while True:
        sender.send_image("csi", camera.read())
```

USB 相机可替换为：

```python
from imagezmq import OpenCVCameraSource

camera = OpenCVCameraSource(0, width=1280, height=720, fps=30)
camera.open()
```

在推理计算机安装并运行真实模型基准：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[vision,inference,dev]'
python scripts/run_benchmarks.py
```

热节流器默认读取 Pi/Linux 的 `/sys/class/thermal/thermal_zone0/temp`；测试和 Windows 基准显式注入摄氏温度。

## 质量门禁

在项目根目录使用准备好的 Windows 环境：

```bash
.venv\Scripts\ruff.exe check imagezmq tests scripts
.venv\Scripts\mypy.exe imagezmq
.venv\Scripts\pytest.exe -v
```

POSIX 使用 `.venv/bin/ruff`、`.venv/bin/mypy`、`.venv/bin/pytest` 和相同参数。
普通 pytest 只收集 `tests/auto/`；上游双终端/GUI 手动脚本保留但不参与自动收集。

## 可复现基准

```bash
.venv\Scripts\python.exe scripts/run_benchmarks.py
```

小规模烟雾运行：

```bash
.venv\Scripts\python.exe scripts/run_benchmarks.py --scenarios A,B --frames-a 4 --duration-b 0.4 --output-dir reports/smoke
```

默认种子为 `20261120`。报告记录包版本、真实数据/模型 SHA-256、场景配置和实测值：

- `reports/benchmark_summary.json`
- `reports/benchmark_report.md`

场景 A 使用 200 帧真实 `vtest.avi`；B 为 30 FPS 生产者到 10 FPS 消费者；C 施加 5 Mbps、30±15 ms RTT、5% 丢包和 1.5 秒故障；D 使用三个发送端与真实 MobileNetV2；E 要求 25/25 畸形帧拒绝、0 次 Hub 崩溃，并在模糊测试后完成有效往返。

## 已验证基准结果

最终在 Windows 11 / Python 3.12.15 上验证：**Ruff 通过、mypy 通过（13 个源码文件）、pytest 118/118 通过**。下表数值取自最终默认配置运行，完整数据见 `reports/benchmark_summary.json` 和 `reports/benchmark_report.md`。

### 场景 A——200 帧真实视频

| 变体 | FPS | Mbps | 压缩率 | 平均头部 B | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|---:|
| 基线 RAW | 7.00 | 74.27 | 1.00 | 64.45 | ∞ | 1.0000 |
| 基线 JPEG | 6.31 | 5.62 | 11.91 | 22.45 | 39.70 | 0.9744 |
| 可靠 RAW | 7.29 | 77.38 | 1.00 | 66.00 | ∞ | 1.0000 |
| 可靠 JPEG | 6.76 | 6.02 | 11.91 | 66.00 | 39.70 | 0.9744 |
| 可靠 ABR（质量 35–85） | 15.24 | 1.75 | 93.18 | 66.00 | 30.08 | 0.8551 |

### 场景 B——30 FPS 生产者、10 FPS 消费者

| 变体 | 生产 | 交付 | 丢弃 | 队列高水位 | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 基线无界交接队列 | 90 | 90 | 0 | 60 | 1029.68 | 1911.00 | 2003.19 |
| 可靠容量 4 最新帧环 | 90 | 34 | 56 | 4 | 125.43 | 143.91 | 161.79 |

### 场景 C——弱 Wi-Fi 与 1.5 秒故障

| 测量项 | 基线 | 可靠 |
|---|---:|---:|
| 结果 | 故障期间阻塞 | 已恢复 |
| 看门狗 / 实际故障 ms | 1015.00 | 1519.33 |
| MTTR ms | — | 2106.90 |
| 恢复后 ACK 数 | — | 10 |
| 恢复后 FPS | — | 11.52 |
| 重连次数 | — | 1 |

### 场景 D——三路真实发送端与 ONNX

传输交付 **180/180** 帧，得到 **180 个真实推理结果**，发送和推理队列均为 0 丢弃。

| 阶段 | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|
| 采集 → 编码 | 2.35 | 10.42 | 12.14 |
| 编码 → 发送 | 0.33 | 0.67 | 1.05 |
| 发送 → 接收 | 0.68 | 22.51 | 26.24 |
| 接收 → 解码 | 4.70 | 22.14 | 24.49 |
| 解码 → 推理完成 | 17.84 | 34.30 | 40.76 |
| 端到端 | 39.05 | 61.71 | 68.25 |

| 推理变体（相同 30 帧） | FPS | 平均新推理 ms | 新推理 | 复用 |
|---|---:|---:|---:|---:|
| 线程 1，不跳帧 | 89.32 | 8.50 | 30 | 0 |
| 线程 4，不跳帧 | 167.38 | 3.12 | 30 | 0 |
| 线程 1，每 3 帧推理 | 186.70 | 8.40 | 10 | 20 |

线程 4 加速比 **1.87×**，跳帧加速比 **2.09×**。模拟 55→82→65°C 曲线产生质量 54–85，最大平滑温度为 82.00°C。

### 场景 E——对抗审计

| 用例 | 干净拒绝 | Hub 崩溃 | 意外接受 | 模糊测试后有效往返 |
|---:|---:|---:|---:|:---:|
| 25 | 25 | 0 | 0 | 是 |

### 测量边界

- 基准在 Windows 上使用进程内 TCP 与确定性链路损伤执行。
- 55→82→65°C 曲线是**模拟策略输入**，不是物理 Raspberry Pi 温度读数。
- 场景 C 的基线结果只声明故障期间实际观察到的阻塞，不宣称所有 REQ/REP 连接永久死锁。
- 不假设跨机器单调时钟已同步；可复现套件使用同一共享高分辨率单调时钟。
- RAW `copy=False` 返回只读 NumPy 视图；需要可写数组时传 `copy=True`。

## 许可证与署名

MIT License。上游 ImageZMQ 的版权与 API 属于 Jeff Bass 及贡献者。
见 `LICENSE.txt`、`CITATION.cff`、`UPSTREAM_COMMIT.txt` 和上游仓库：
<https://github.com/jeffbass/imagezmq>。

English documentation: [`README.md`](README.md)。
