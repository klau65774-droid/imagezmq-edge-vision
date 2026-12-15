# Security Policy

**imageZMQ** transfers OpenCV images using ZMQ and TCP. It opens ports on both the
sending and receiving computers. **imageZMQ** does not authenticate peers or encrypt
traffic unless the caller enables CurveZMQ on the reliable API. Firewalls and port
security still belong to the program using **imageZMQ**.

The legacy `ImageSender` / `ImageHub` path accepts JSON metadata plus a raw buffer.
That metadata is limited to numeric dtypes and shapes whose byte count matches the
buffer, and each inbound ZMQ frame is capped at 256 MiB. The reliable IZQ2 path adds
a fixed header, CRC32, a 16 MiB default frame budget, and a container-dimension check
before JPEG/PNG pixels are allocated. None of this replaces a network boundary.

## Reporting a Vulnerability

If you believe you have discovered a security vulnerability (or any other bug)
in **imageZMQ**, open an issue and let's discuss it. Thanks!
