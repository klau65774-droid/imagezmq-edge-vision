# ImageZMQ Edge Vision

An opt-in low-latency OpenCV/ONNX streaming core built around the upstream
[`jeffbass/imagezmq`](https://github.com/jeffbass/imagezmq) API (MIT), preserved at upstream commit
`093b68cf23dd5603d1e01c0ca1f73aedad65bb46`.

The original `ImageSender` and `ImageHub` remain available. The independent
`BaselineImageSender`/`BaselineImageHub` implementation is preserved for same-process comparisons.

## Features

- Reliable DEALER/ROUTER transport with explicit HWM/timeouts, heartbeat/PONG, ACK credits,
  seeded exponential-backoff reconnect, camera identities, and optional CurveZMQ.
- Fixed 66-byte `IZQ2` binary headers, CRC32, strict dtype/shape/length guards, and a 16 MiB
  default frame budget.
- Thread-safe bounded `LatestFrameRingBuffer` with `drop_oldest`, `drop_newest`, and `block`.
- EWMA adaptive JPEG quality/scale/FPS and a continuous 70/78/85 °C thermal policy.
- High-resolution monotonic stage timestamps, P50/P95/P99 latency, Mbps, FPS, PSNR, and SSIM.
- Video, image-directory, USB OpenCV camera, and lazy Raspberry Pi Picamera2 sources.
- Bounded asynchronous ONNX Runtime inference with thread tuning and explicit cache reuse.
- Seeded weak-network proxy and hub-outage controller; no root privileges or Linux `tc` required.
- Five reproducible CLI benchmark scenarios using real video, HaGRID images, and MobileNetV2.

No web UI, dashboard, broker, or FastAPI service is included.

## Architecture

```mermaid
flowchart LR
    SRC[Video / HaGRID / USB / Picamera2] --> ABR[ABR + thermal policy]
    ABR --> ENC[RAW / JPEG / PNG + IZQ2]
    ENC --> DEALER[ReliableImageSender DEALER]
    DEALER --> LINK[Direct TCP or seeded ChaosProxy]
    LINK --> ROUTER[ReliableImageHub ROUTER]
    ROUTER --> GUARD[CRC / dtype / shape / budget guards]
    GUARD --> RING[Bounded latest-frame ring]
    RING --> ONNX[Async ONNXInferenceWorker]
    ONNX --> TEL[Stage telemetry + reports]
    ROUTER --> ACK[PONG / FRAME_ACK credit]
    ACK --> DEALER
```

## Compatibility

Existing upstream code needs no migration:

```python
from imagezmq import ImageHub, ImageSender

# REQ/REP and PUB/SUB APIs are unchanged.
# sender.send_image(name, image), sender.send_jpg(name, jpg)
# hub.recv_image(), hub.recv_jpg(), hub.send_reply(b"OK")
```

`ImageSender` / `ImageHub` keep the upstream call pattern. Their NumPy reconstruction now rejects non-numeric dtypes and oversized shapes, and each legacy socket caps an inbound ZMQ frame at 256 MiB.

## Reliable quick start

Run the hub on the inference computer:

```python
from imagezmq import ReliableImageHub

with ReliableImageHub("tcp://*:5555", auto_reply=True) as hub:
    while True:
        item = hub.recv_image(timeout_ms=1000)
        if item is None:
            continue
        camera_label, bgr_image = item
        # Process BGR pixels. hub.last_camera_id is the DEALER identity.
```

Run this on each sender:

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

Use `wait_for_ack=True` when the caller needs an ACK/RTT result. In manual hub mode,
call `send_reply()` after each receive; `auto_reply=True` acknowledges automatically.

## Raspberry Pi 4B/5 deployment

On Raspberry Pi OS with a CSI camera:

```bash
sudo apt update
sudo apt install python3-picamera2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -e '.[vision,inference]'
```

Use the lazy Pi source. Importing `imagezmq` does not import Picamera2, OpenCV, or ONNX Runtime; those load when a vision or inference API is used:

```python
from imagezmq import PiCamera2Source, ReliableImageSender

with (
    PiCamera2Source(width=1280, height=720) as camera,
    ReliableImageSender("tcp://HUB_IP:5555", camera_id="pi5-csi", codec="jpeg") as sender,
):
    while True:
        sender.send_image("csi", camera.read())
```

For a USB camera, replace `PiCamera2Source` with:

```python
from imagezmq import OpenCVCameraSource

camera = OpenCVCameraSource(0, width=1280, height=720, fps=30)
camera.open()
```

Install the hub and run the real-model benchmark on the inference computer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[vision,inference,dev]'
python scripts/run_benchmarks.py
```

The thermal governor reads `/sys/class/thermal/thermal_zone0/temp` by default on Pi/Linux.
Tests and Windows benchmarks inject Celsius readings explicitly.

## Quality gates

From the project root, using the prepared Windows environment:

```bash
.venv\Scripts\ruff.exe check imagezmq tests scripts
.venv\Scripts\mypy.exe imagezmq
.venv\Scripts\pytest.exe -v
```

On POSIX, use `.venv/bin/ruff`, `.venv/bin/mypy`, and `.venv/bin/pytest` with the same arguments.
Plain pytest collects only `tests/auto/`; upstream manual two-terminal/GUI scripts are preserved
but never collected as automated tests.

## Reproducible benchmarks

```bash
.venv\Scripts\python.exe scripts/run_benchmarks.py
```

Useful smoke options:

```bash
.venv\Scripts\python.exe scripts/run_benchmarks.py --scenarios A,B --frames-a 4 --duration-b 0.4 --output-dir reports/smoke
```

The default seed is `20261120`. Reports include package versions, real dataset/model SHA-256
hashes, scenario settings, and measured values:

- `reports/benchmark_summary.json`
- `reports/benchmark_report.md`

Scenario A uses 200 real `vtest.avi` frames. Scenario B uses a 30 FPS producer and 10 FPS
consumer. Scenario C applies 5 Mbps, 30±15 ms RTT, 5% drop, and a 1.5 s outage. Scenario D
uses three senders and real MobileNetV2 inference. Scenario E requires 25/25 malformed frames
rejected with zero hub crashes and a valid post-fuzz roundtrip.

## Verified benchmark results

Final verification on Windows 11 / Python 3.12.15: **Ruff passed, mypy passed (13 source files),
and pytest passed 118/118**. Values below are copied from the final default run stored in
`reports/benchmark_summary.json` and `reports/benchmark_report.md`.

### Scenario A — 200 real frames

| Variant | FPS | Mbps | Compression | Avg header B | PSNR dB | SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Baseline RAW | 7.00 | 74.27 | 1.00 | 64.45 | ∞ | 1.0000 |
| Baseline JPEG | 6.31 | 5.62 | 11.91 | 22.45 | 39.70 | 0.9744 |
| Reliable RAW | 7.29 | 77.38 | 1.00 | 66.00 | ∞ | 1.0000 |
| Reliable JPEG | 6.76 | 6.02 | 11.91 | 66.00 | 39.70 | 0.9744 |
| Reliable ABR (quality 35–85) | 15.24 | 1.75 | 93.18 | 66.00 | 30.08 | 0.8551 |

### Scenario B — 30 FPS producer, 10 FPS consumer

| Variant | Produced | Delivered | Dropped | Queue high-water | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline unbounded handoff | 90 | 90 | 0 | 60 | 1029.68 | 1911.00 | 2003.19 |
| Reliable capacity-4 latest-frame ring | 90 | 34 | 56 | 4 | 125.43 | 143.91 | 161.79 |

### Scenario C — weak Wi-Fi and 1.5 s outage

| Measurement | Baseline | Reliable |
|---|---:|---:|
| Outcome | blocked during outage | recovered |
| Watchdog / actual outage ms | 1015.00 | 1519.33 |
| MTTR ms | — | 2106.90 |
| Post-recovery ACKs | — | 10 |
| Post-recovery FPS | — | 11.52 |
| Reconnects | — | 1 |

### Scenario D — three real senders and ONNX

Transport delivered **180/180** frames to **180 real inference results**, with zero send or
inference-queue drops.

| Stage | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|
| Capture → encode | 2.35 | 10.42 | 12.14 |
| Encode → send | 0.33 | 0.67 | 1.05 |
| Send → receive | 0.68 | 22.51 | 26.24 |
| Receive → decode | 4.70 | 22.14 | 24.49 |
| Decode → inference complete | 17.84 | 34.30 | 40.76 |
| End to end | 39.05 | 61.71 | 68.25 |

| Inference variant (same 30 frames) | FPS | Mean fresh inference ms | Fresh | Reused |
|---|---:|---:|---:|---:|
| Threads=1, no skip | 89.32 | 8.50 | 30 | 0 |
| Threads=4, no skip | 167.38 | 3.12 | 30 | 0 |
| Threads=1, skip every 3 | 186.70 | 8.40 | 10 | 20 |

Threads=4 speedup was **1.87×**; skip-3 speedup was **2.09×**. The simulated 55→82→65 °C
curve produced quality 54–85 and a maximum smoothed reading of 82.00 °C.

### Scenario E — adversarial audit

| Cases | Clean rejections | Hub crashes | Unexpected accepts | Valid post-fuzz roundtrip |
|---:|---:|---:|---:|:---:|
| 25 | 25 | 0 | 0 | Yes |

### Measurement limits

- Benchmarks were executed on Windows with in-process TCP and deterministic link impairment.
- The 55→82→65 °C curve is **simulated policy input**, not physical Raspberry Pi telemetry.
- Baseline Scenario C reports observed blocking during the outage, not a claim that every
  REQ/REP connection deadlocks permanently.
- Cross-machine monotonic clocks are not assumed synchronized. End-to-end stage measurements
  in the reproducible suite use one shared high-resolution monotonic clock.
- RAW `copy=False` receives are read-only NumPy views; request `copy=True` for writable arrays.

## License and attribution

MIT License. Upstream ImageZMQ copyright and API belong to Jeff Bass and contributors.
See `LICENSE.txt`, `CITATION.cff`, `UPSTREAM_COMMIT.txt`, and the upstream repository:
<https://github.com/jeffbass/imagezmq>.

简体中文文档见 [`README.zh.md`](README.zh.md)。
