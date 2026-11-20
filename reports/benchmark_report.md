# ImageZMQ Edge Benchmark Report

## Environment

| Field | Value |
| --- | --- |
| python | 3.12.15 |
| platform | Windows-11-10.0.26200-SP0 |
| pyzmq | 27.3.0 |
| numpy | 2.5.5 |
| opencv | 5.1.0 |
| onnxruntime | 1.32.0 |
| dataset_sha256 | {"vtest.avi": "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf", "mobilenetv2-12.onnx": "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5", "hagrid_sample": "4e5b292e6f50b5787eb5f6eb6c090d8650b175878ff176792923548eaae76730"} |

## Scenario A

Status: **passed**

| Metric | Value |
| --- | --- |
| frames | 200 |
| source | datasets/vtest.avi |
| header_bytes_izq2 | 66 |

| Metric | baseline_raw | baseline_jpeg | reliable_raw | reliable_jpeg | reliable_abr |
| --- | --- | --- | --- | --- | --- |
| avg_header_bytes | 64.45 | 22.45 | 66.0 | 66.0 | 66.0 |
| chaos | null | null | null | null | {"bandwidth_mbps": 12, "rtt_ms": 30, "jitter_ms": 5, "drop_probability": 0, "seed": 20261120, "burst_bytes": null} |
| compression_ratio | 1.0 | 11.91235224443847 | 1.0 | 11.91235224443847 | 93.18160035809262 |
| fps | 6.995006439777804 | 6.306000635707924 | 7.28813550428038 | 6.755201006578992 | 15.243272956914021 |
| frames | 200 | 200 | 200 | 200 | 200 |
| jpeg_quality | null | 90 | null | 90 | null |
| mbps | 74.26841483535941 | 5.621328130126089 | 77.38142597093854 | 6.024728966980814 | 1.7464614151833273 |
| payload_bytes | 265420800 | 22281141 | 265420800 | 22281141 | 2848425 |
| psnr_db | ∞ | 39.70392816856139 | ∞ | 39.70392816856139 | 30.083053100293036 |
| quality_max | null | null | null | null | 85 |
| quality_min | null | null | null | null | 35 |
| scale_max | null | null | null | null | 1.0 |
| scale_min | null | null | null | null | 0.5 |
| ssim | 1.0 | 0.9744036606293691 | 1.0 | 0.9744036606293691 | 0.8551036472971848 |
| target_fps_max | null | null | null | null | 30.0 |
| target_fps_min | null | null | null | null | 5.0 |
| wire_bytes | 265433690 | 22285631 | 265436290 | 22296631 | 2864315 |

- Baseline JSON header bytes are reconstructed with the same ordered json.dumps metadata.

## Scenario B

Status: **passed**

| Metric | Value |
| --- | --- |
| duration_s | 3.0 |
| producer_fps | 30 |
| consumer_fps | 10 |

| Metric | baseline | reliable |
| --- | --- | --- |
| delivered | 90 | 34 |
| dropped | 0 | 56 |
| freshness_ms | 70.1786 | 70.2917 |
| handoff_bound | unbounded | 4 |
| latency_p50_ms | 1029.67925 | 125.42535 |
| latency_p95_ms | 1910.99743 | 143.910115 |
| latency_p99_ms | 2003.194067 | 161.79147700000004 |
| produced | 90 | 90 |
| queue_high_water | 60 | 4 |

- The measured unbounded queue is the Python handoff, not an infinite ZeroMQ socket queue.

## Scenario C

Status: **passed**

| Metric | Value |
| --- | --- |
| outage_ms | 1500 |

| Metric | baseline | reliable |
| --- | --- | --- |
| actual_outage_ms | null | 1519.3275 |
| blocked_during_outage | True | null |
| chaos_stats | null | {"forwarded_messages": 51, "dropped_messages": 10, "delayed_messages": 59, "forwarded_bytes": 13398, "dropped_bytes": 3654, "frontend_to_backend": 26, "backend_to_frontend": 25} |
| during_outage_acknowledged | null | False |
| mttr_ms | null | 2106.8995 |
| outage_start_ns | 28820030148500 | null |
| outcome | blocked_during_outage | null |
| post_recovery_acks | null | 10 |
| post_recovery_fps | null | 11.524279582710447 |
| process_terminated | True | null |
| reconnects | null | 1 |
| recovery_attempts | null | 3 |
| watchdog_ms | 1014.9999999994179 | null |

### chaos

| Field | Value |
| --- | --- |
| bandwidth_mbps | 5 |
| rtt_ms | 30 |
| jitter_ms | 15 |
| drop_probability | 0.05 |
| seed | 20261120 |
| burst_bytes | null |

- Baseline evidence is blocking during outage, not a claim of permanent REQ/REP deadlock.

## Scenario D

Status: **passed**

| Metric | Value |
| --- | --- |
| sender_count | 3 |
| frames_per_sender | 60 |
| received | 180 |
| submitted | 180 |
| inference_results | 180 |
| reused | 0 |
| send_drops | 0 |
| inference_queue_drops | 0 |
| thread_4_speedup | 1.874010722278046 |
| skip_3_speedup | 2.0903470645636677 |

### telemetry

| Field | Value |
| --- | --- |
| frames | 180 |
| drops | 0 |
| drop_rate | 0.0 |
| reconnects | 0 |
| elapsed_s | 4.1610621 |
| effective_fps | 43.25818641351207 |
| bandwidth_mbps | 45.665575623108346 |
| wire_bytes | 23752162 |
| stages_ms | {"capture_to_encode": {"p50": 2.3538, "p95": 10.424749999999996, "p99": 12.136812000000004}, "encode_to_send": {"p50": 0.32565, "p95": 0.6681849999999984, "p99": 1.0533440000000023}, "send_to_recv": {"p50": 0.67575, "p95": 22.507559999999998, "p99": 26.236787000000003}, "recv_to_decode": {"p50": 4.70355, "p95": 22.137444999999996, "p99": 24.487076000000012}, "decode_to_infer": {"p50": 17.8428, "p95": 34.295539999999995, "p99": 40.76075100000001}, "end_to_end": {"p50": 39.04675, "p95": 61.708719999999985, "p99": 68.25176500000002}} |
| quality | {"psnr_db_mean": null, "ssim_mean": null} |

### inference_variants

| Field | Value |
| --- | --- |
| threads_1 | {"frames": 30, "threads": 1, "infer_every_n": 1, "fps": 89.31575202374609, "reused": 0, "fresh_inferences": 30, "mean_fresh_inference_ms": 8.497503333333334} |
| threads_4 | {"frames": 30, "threads": 4, "infer_every_n": 1, "fps": 167.37867696082725, "reused": 0, "fresh_inferences": 30, "mean_fresh_inference_ms": 3.11843} |
| threads_1_skip_3 | {"frames": 30, "threads": 1, "infer_every_n": 3, "fps": 186.7009200621341, "reused": 20, "fresh_inferences": 10, "mean_fresh_inference_ms": 8.39546} |

### thermal

| Field | Value |
| --- | --- |
| simulated | True |
| hardware | Raspberry Pi 4B policy simulation on Windows |
| raw_curve_c | [55, 82, 65] |
| samples | [{"camera_id": "video-a", "seq_id": 0, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 0, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 1, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 1, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 2, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 0, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 1, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 3, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 2, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 3, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 4, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 2, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 3, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 5, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 4, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 5, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 4, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 6, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 6, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 5, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 7, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 7, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 6, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 8, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 8, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 7, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 9, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 8, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 10, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 9, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 10, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 9, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 11, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 10, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 11, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 12, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 12, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 11, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 13, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 12, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 13, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 14, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 14, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 13, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 15, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 15, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 14, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 16, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 15, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 16, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 17, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 16, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 18, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 17, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 19, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 17, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 18, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 19, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 18, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 20, "raw_c": 82.0, "smoothed_c": 65.80000000000001, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 20, "raw_c": 82.0, "smoothed_c": 65.80000000000001, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 19, "raw_c": 55.0, "smoothed_c": 55.0, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 21, "raw_c": 82.0, "smoothed_c": 72.28, "quality": 85, "target_fps": 18.575}, {"camera_id": "hagrid", "seq_id": 21, "raw_c": 82.0, "smoothed_c": 72.28, "quality": 85, "target_fps": 18.575}, {"camera_id": "video-b", "seq_id": 20, "raw_c": 82.0, "smoothed_c": 65.80000000000001, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 22, "raw_c": 82.0, "smoothed_c": 76.168, "quality": 83, "target_fps": 16.144999999999996}, {"camera_id": "video-b", "seq_id": 21, "raw_c": 82.0, "smoothed_c": 72.28, "quality": 85, "target_fps": 18.575}, {"camera_id": "hagrid", "seq_id": 22, "raw_c": 82.0, "smoothed_c": 76.168, "quality": 83, "target_fps": 16.144999999999996}, {"camera_id": "video-a", "seq_id": 23, "raw_c": 82.0, "smoothed_c": 78.5008, "quality": 77, "target_fps": 14.28457142857143}, {"camera_id": "video-b", "seq_id": 22, "raw_c": 82.0, "smoothed_c": 76.168, "quality": 83, "target_fps": 16.144999999999996}, {"camera_id": "hagrid", "seq_id": 23, "raw_c": 82.0, "smoothed_c": 78.5008, "quality": 77, "target_fps": 14.28457142857143}, {"camera_id": "video-a", "seq_id": 24, "raw_c": 82.0, "smoothed_c": 79.90048, "quality": 68, "target_fps": 12.285028571428569}, {"camera_id": "video-b", "seq_id": 23, "raw_c": 82.0, "smoothed_c": 78.5008, "quality": 77, "target_fps": 14.28457142857143}, {"camera_id": "hagrid", "seq_id": 24, "raw_c": 82.0, "smoothed_c": 79.90048, "quality": 68, "target_fps": 12.285028571428569}, {"camera_id": "video-a", "seq_id": 25, "raw_c": 82.0, "smoothed_c": 80.740288, "quality": 62, "target_fps": 11.085302857142846}, {"camera_id": "video-b", "seq_id": 24, "raw_c": 82.0, "smoothed_c": 79.90048, "quality": 68, "target_fps": 12.285028571428569}, {"camera_id": "hagrid", "seq_id": 25, "raw_c": 82.0, "smoothed_c": 80.740288, "quality": 62, "target_fps": 11.085302857142846}, {"camera_id": "video-a", "seq_id": 26, "raw_c": 82.0, "smoothed_c": 81.2441728, "quality": 59, "target_fps": 10.365467428571426}, {"camera_id": "video-b", "seq_id": 25, "raw_c": 82.0, "smoothed_c": 80.740288, "quality": 62, "target_fps": 11.085302857142846}, {"camera_id": "hagrid", "seq_id": 26, "raw_c": 82.0, "smoothed_c": 81.2441728, "quality": 59, "target_fps": 10.365467428571426}, {"camera_id": "video-b", "seq_id": 26, "raw_c": 82.0, "smoothed_c": 81.2441728, "quality": 59, "target_fps": 10.365467428571426}, {"camera_id": "video-a", "seq_id": 27, "raw_c": 82.0, "smoothed_c": 81.54650368, "quality": 57, "target_fps": 9.93356617142857}, {"camera_id": "hagrid", "seq_id": 27, "raw_c": 82.0, "smoothed_c": 81.54650368, "quality": 57, "target_fps": 9.93356617142857}, {"camera_id": "video-b", "seq_id": 27, "raw_c": 82.0, "smoothed_c": 81.54650368, "quality": 57, "target_fps": 9.93356617142857}, {"camera_id": "video-a", "seq_id": 28, "raw_c": 82.0, "smoothed_c": 81.727902208, "quality": 56, "target_fps": 9.674425417142853}, {"camera_id": "hagrid", "seq_id": 28, "raw_c": 82.0, "smoothed_c": 81.727902208, "quality": 56, "target_fps": 9.674425417142853}, {"camera_id": "video-b", "seq_id": 28, "raw_c": 82.0, "smoothed_c": 81.727902208, "quality": 56, "target_fps": 9.674425417142853}, {"camera_id": "video-a", "seq_id": 29, "raw_c": 82.0, "smoothed_c": 81.8367413248, "quality": 55, "target_fps": 9.518940964571426}, {"camera_id": "hagrid", "seq_id": 29, "raw_c": 82.0, "smoothed_c": 81.8367413248, "quality": 55, "target_fps": 9.518940964571426}, {"camera_id": "video-b", "seq_id": 29, "raw_c": 82.0, "smoothed_c": 81.8367413248, "quality": 55, "target_fps": 9.518940964571426}, {"camera_id": "video-a", "seq_id": 30, "raw_c": 82.0, "smoothed_c": 81.90204479488, "quality": 55, "target_fps": 9.425650293028573}, {"camera_id": "hagrid", "seq_id": 30, "raw_c": 82.0, "smoothed_c": 81.90204479488, "quality": 55, "target_fps": 9.425650293028573}, {"camera_id": "video-b", "seq_id": 30, "raw_c": 82.0, "smoothed_c": 81.90204479488, "quality": 55, "target_fps": 9.425650293028573}, {"camera_id": "video-a", "seq_id": 31, "raw_c": 82.0, "smoothed_c": 81.941226876928, "quality": 55, "target_fps": 9.369675890102858}, {"camera_id": "hagrid", "seq_id": 31, "raw_c": 82.0, "smoothed_c": 81.941226876928, "quality": 55, "target_fps": 9.369675890102858}, {"camera_id": "video-b", "seq_id": 31, "raw_c": 82.0, "smoothed_c": 81.941226876928, "quality": 55, "target_fps": 9.369675890102858}, {"camera_id": "video-a", "seq_id": 32, "raw_c": 82.0, "smoothed_c": 81.9647361261568, "quality": 55, "target_fps": 9.336091248347438}, {"camera_id": "hagrid", "seq_id": 32, "raw_c": 82.0, "smoothed_c": 81.9647361261568, "quality": 55, "target_fps": 9.336091248347438}, {"camera_id": "video-b", "seq_id": 32, "raw_c": 82.0, "smoothed_c": 81.9647361261568, "quality": 55, "target_fps": 9.336091248347438}, {"camera_id": "video-a", "seq_id": 33, "raw_c": 82.0, "smoothed_c": 81.97884167569407, "quality": 54, "target_fps": 9.315940463294185}, {"camera_id": "hagrid", "seq_id": 33, "raw_c": 82.0, "smoothed_c": 81.97884167569407, "quality": 54, "target_fps": 9.315940463294185}, {"camera_id": "video-b", "seq_id": 33, "raw_c": 82.0, "smoothed_c": 81.97884167569407, "quality": 54, "target_fps": 9.315940463294185}, {"camera_id": "video-a", "seq_id": 34, "raw_c": 82.0, "smoothed_c": 81.98730500541645, "quality": 54, "target_fps": 9.30384999226222}, {"camera_id": "hagrid", "seq_id": 34, "raw_c": 82.0, "smoothed_c": 81.98730500541645, "quality": 54, "target_fps": 9.30384999226222}, {"camera_id": "video-b", "seq_id": 34, "raw_c": 82.0, "smoothed_c": 81.98730500541645, "quality": 54, "target_fps": 9.30384999226222}, {"camera_id": "video-a", "seq_id": 35, "raw_c": 82.0, "smoothed_c": 81.99238300324987, "quality": 54, "target_fps": 9.296595709643043}, {"camera_id": "hagrid", "seq_id": 35, "raw_c": 82.0, "smoothed_c": 81.99238300324987, "quality": 54, "target_fps": 9.296595709643043}, {"camera_id": "video-b", "seq_id": 35, "raw_c": 82.0, "smoothed_c": 81.99238300324987, "quality": 54, "target_fps": 9.296595709643043}, {"camera_id": "video-a", "seq_id": 36, "raw_c": 82.0, "smoothed_c": 81.99542980194992, "quality": 54, "target_fps": 9.292243140071536}, {"camera_id": "hagrid", "seq_id": 36, "raw_c": 82.0, "smoothed_c": 81.99542980194992, "quality": 54, "target_fps": 9.292243140071536}, {"camera_id": "video-b", "seq_id": 36, "raw_c": 82.0, "smoothed_c": 81.99542980194992, "quality": 54, "target_fps": 9.292243140071536}, {"camera_id": "video-a", "seq_id": 37, "raw_c": 82.0, "smoothed_c": 81.99725788116996, "quality": 54, "target_fps": 9.289631598328631}, {"camera_id": "hagrid", "seq_id": 37, "raw_c": 82.0, "smoothed_c": 81.99725788116996, "quality": 54, "target_fps": 9.289631598328631}, {"camera_id": "video-b", "seq_id": 37, "raw_c": 82.0, "smoothed_c": 81.99725788116996, "quality": 54, "target_fps": 9.289631598328631}, {"camera_id": "video-a", "seq_id": 38, "raw_c": 82.0, "smoothed_c": 81.99835472870197, "quality": 54, "target_fps": 9.288064673282902}, {"camera_id": "hagrid", "seq_id": 38, "raw_c": 82.0, "smoothed_c": 81.99835472870197, "quality": 54, "target_fps": 9.288064673282902}, {"camera_id": "video-b", "seq_id": 38, "raw_c": 82.0, "smoothed_c": 81.99835472870197, "quality": 54, "target_fps": 9.288064673282902}, {"camera_id": "video-a", "seq_id": 39, "raw_c": 82.0, "smoothed_c": 81.99901283722119, "quality": 54, "target_fps": 9.287124518255448}, {"camera_id": "hagrid", "seq_id": 39, "raw_c": 82.0, "smoothed_c": 81.99901283722119, "quality": 54, "target_fps": 9.287124518255448}, {"camera_id": "video-b", "seq_id": 39, "raw_c": 82.0, "smoothed_c": 81.99901283722119, "quality": 54, "target_fps": 9.287124518255448}, {"camera_id": "video-a", "seq_id": 40, "raw_c": 65.0, "smoothed_c": 75.1994077023327, "quality": 84, "target_fps": 16.75037018604206}, {"camera_id": "hagrid", "seq_id": 40, "raw_c": 65.0, "smoothed_c": 75.1994077023327, "quality": 84, "target_fps": 16.75037018604206}, {"camera_id": "video-a", "seq_id": 41, "raw_c": 65.0, "smoothed_c": 71.11964462139963, "quality": 85, "target_fps": 19.30022211162523}, {"camera_id": "hagrid", "seq_id": 41, "raw_c": 65.0, "smoothed_c": 71.11964462139963, "quality": 85, "target_fps": 19.30022211162523}, {"camera_id": "video-b", "seq_id": 40, "raw_c": 65.0, "smoothed_c": 75.1994077023327, "quality": 84, "target_fps": 16.75037018604206}, {"camera_id": "video-a", "seq_id": 42, "raw_c": 65.0, "smoothed_c": 68.67178677283977, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 42, "raw_c": 65.0, "smoothed_c": 68.67178677283977, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 41, "raw_c": 65.0, "smoothed_c": 71.11964462139963, "quality": 85, "target_fps": 19.30022211162523}, {"camera_id": "video-a", "seq_id": 43, "raw_c": 65.0, "smoothed_c": 67.20307206370386, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 43, "raw_c": 65.0, "smoothed_c": 67.20307206370386, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 44, "raw_c": 65.0, "smoothed_c": 66.32184323822231, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 42, "raw_c": 65.0, "smoothed_c": 68.67178677283977, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 44, "raw_c": 65.0, "smoothed_c": 66.32184323822231, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 43, "raw_c": 65.0, "smoothed_c": 67.20307206370386, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 45, "raw_c": 65.0, "smoothed_c": 65.79310594293338, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 45, "raw_c": 65.0, "smoothed_c": 65.79310594293338, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 44, "raw_c": 65.0, "smoothed_c": 66.32184323822231, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 46, "raw_c": 65.0, "smoothed_c": 65.47586356576002, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 46, "raw_c": 65.0, "smoothed_c": 65.47586356576002, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 45, "raw_c": 65.0, "smoothed_c": 65.79310594293338, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 47, "raw_c": 65.0, "smoothed_c": 65.285518139456, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 47, "raw_c": 65.0, "smoothed_c": 65.285518139456, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 46, "raw_c": 65.0, "smoothed_c": 65.47586356576002, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 48, "raw_c": 65.0, "smoothed_c": 65.1713108836736, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 48, "raw_c": 65.0, "smoothed_c": 65.1713108836736, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 47, "raw_c": 65.0, "smoothed_c": 65.285518139456, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 49, "raw_c": 65.0, "smoothed_c": 65.10278653020416, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 49, "raw_c": 65.0, "smoothed_c": 65.10278653020416, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 48, "raw_c": 65.0, "smoothed_c": 65.1713108836736, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 50, "raw_c": 65.0, "smoothed_c": 65.0616719181225, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 50, "raw_c": 65.0, "smoothed_c": 65.0616719181225, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 51, "raw_c": 65.0, "smoothed_c": 65.03700315087349, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 49, "raw_c": 65.0, "smoothed_c": 65.10278653020416, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 51, "raw_c": 65.0, "smoothed_c": 65.03700315087349, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 50, "raw_c": 65.0, "smoothed_c": 65.0616719181225, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 52, "raw_c": 65.0, "smoothed_c": 65.02220189052409, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 52, "raw_c": 65.0, "smoothed_c": 65.02220189052409, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 51, "raw_c": 65.0, "smoothed_c": 65.03700315087349, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 53, "raw_c": 65.0, "smoothed_c": 65.01332113431445, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 52, "raw_c": 65.0, "smoothed_c": 65.02220189052409, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 53, "raw_c": 65.0, "smoothed_c": 65.01332113431445, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 54, "raw_c": 65.0, "smoothed_c": 65.00799268058867, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 53, "raw_c": 65.0, "smoothed_c": 65.01332113431445, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 55, "raw_c": 65.0, "smoothed_c": 65.00479560835319, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 54, "raw_c": 65.0, "smoothed_c": 65.00799268058867, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 56, "raw_c": 65.0, "smoothed_c": 65.00287736501191, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 54, "raw_c": 65.0, "smoothed_c": 65.00799268058867, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 55, "raw_c": 65.0, "smoothed_c": 65.00479560835319, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 55, "raw_c": 65.0, "smoothed_c": 65.00479560835319, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 57, "raw_c": 65.0, "smoothed_c": 65.00172641900716, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 56, "raw_c": 65.0, "smoothed_c": 65.00287736501191, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 56, "raw_c": 65.0, "smoothed_c": 65.00287736501191, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 57, "raw_c": 65.0, "smoothed_c": 65.00172641900716, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 58, "raw_c": 65.0, "smoothed_c": 65.00103585140428, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 57, "raw_c": 65.0, "smoothed_c": 65.00172641900716, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 58, "raw_c": 65.0, "smoothed_c": 65.00103585140428, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-a", "seq_id": 59, "raw_c": 65.0, "smoothed_c": 65.00062151084256, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 58, "raw_c": 65.0, "smoothed_c": 65.00103585140428, "quality": 85, "target_fps": 20.0}, {"camera_id": "hagrid", "seq_id": 59, "raw_c": 65.0, "smoothed_c": 65.00062151084256, "quality": 85, "target_fps": 20.0}, {"camera_id": "video-b", "seq_id": 59, "raw_c": 65.0, "smoothed_c": 65.00062151084256, "quality": 85, "target_fps": 20.0}] |
| quality_min | 54 |
| quality_max | 85 |
| smoothed_max_c | 81.99901283722119 |

- Thermal readings are injected policy inputs, not physical Raspberry Pi telemetry.

## Scenario E

Status: **passed**

| Metric | Value |
| --- | --- |
| cases | 25 |
| rejected | 25 |
| hub_crashes | 0 |
| liveness_valid | True |

