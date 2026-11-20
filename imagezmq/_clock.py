"""High-resolution monotonic clock shared by every latency-stage timestamp."""

import time

# Windows monotonic_ns uses GetTickCount64 (15.625 ms); QPC is monotonic and finer.
monotonic_ns = time.perf_counter_ns
