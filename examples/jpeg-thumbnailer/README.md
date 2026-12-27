# Pure `.plang` JPEG Thumbnail Generator Web Server *(Experiment)*

> **Experimental Example:** This project is a language and toolchain stress-test exploring how far pure `.plang` (with **zero external dependencies**) can go on a non-trivial binary-codec and image-processing workload — Baseline JPEG decoding, anti-aliased resampling, Baseline JFIF encoding, `multipart/form-data` parsing, and HTTP/1.1 serving.
>
> It is **not** intended to replace C/SIMD imaging libraries like `libjpeg-turbo` or Pillow in production (for native C/Rust SIMD throughput in `.plang`, use Tier 3 AOT `extern crate` FFI). Instead, it serves as a working end-to-end proof of capability and a real-world benchmark that surfaced concrete language, stdlib, and AOT compiler improvements (tracked in issues [#26](https://github.com/sdcalmes/prefix-compiler/issues/26)–[#33](https://github.com/sdcalmes/prefix-compiler/issues/33)).

## Overview

The entire multi-module application — JPEG decoder, separable resizer, JFIF JPEG encoder, query/multipart parsers, and HTTP server — is written **100% in `.plang`** with zero `extern crate`s and zero subprocess calls. It compiles to **8,187 Prefix IR tokens (21.3 KB `.plbc`)** and runs identically on both the Tier 2 VM and as a standalone ~1.5 MB Tier 3 AOT native binary.

## Module Layout

| File | Responsibility |
|---|---|
| [`jpeg_dec.plang`](./jpeg_dec.plang) | Pure `.plang` Baseline JPEG (`SOF0`/`SOF1`) decoder: DQT (8/16-bit), DHT (canonical + 8-bit fast lookup), DRI/RST restart markers, grayscale & YCbCr (4:4:4, 4:2:2, 4:2:0, 4:4:0), interleaved & non-interleaved scans, fixed-point integer separable 2D IDCT |
| [`resize.plang`](./resize.plang) | Pure `.plang` separable 2-pass RGB resizer: aspect-ratio `target_dims(w, h, long_axis)`, fixed-point area averaging (box filter) for anti-aliased downscaling, center-aligned fixed-point bilinear interpolation for upscaling |
| [`jpeg_enc.plang`](./jpeg_enc.plang) | Pure `.plang` Baseline JFIF (`SOF0`, 4:2:0) JPEG encoder: ITU-T T.81 Annex K quantization & Huffman tables, IJG quality scaling (`1..100`), integer Loeffler/IJG Forward DCT, `0xFF` byte-stuffing bit writer |
| [`thumbnail.plang`](./thumbnail.plang) | End-to-end `generate(jpeg_bytes, long_axis, quality)` pipeline plus RFC 3986 query-string & binary-safe `multipart/form-data` parsers |
| [`server.plang`](./server.plang) | HTTP/1.1 thumbnail web server (`GET /`, `GET /health`, `POST /thumbnail`, `POST /thumbnail/:long:int`, `POST /resize`, `POST /resize/:long:int`) |
| [`jpeg_test.plang`](./jpeg_test.plang) | Pure `.plang` test suite (`prefix-compiler test`, supports both VM and `--aot`) |
| [`verify.plang`](./verify.plang) | Pure `.plang` live HTTP proof client (`http.fetch`) verifying all upload modes, response headers, decoded thumbnail dimensions, pixel fidelity, and error responses |

## Run the Server

```bash
# Tier 2 VM (defaults to 127.0.0.1:8080; override with HOST / PORT)
PORT=8080 cargo run --release -- run examples/jpeg-thumbnailer/server.plang

# Tier 3 AOT: compile to a standalone zero-dependency native binary (~3-4x faster)
cargo run --release -- build examples/jpeg-thumbnailer/server.plang -o /tmp/jpeg_thumbnailer
PORT=8080 /tmp/jpeg_thumbnailer
```

## API Usage

Supply the target **`long` axis** (in pixels, `1..4096`) via query param (`?long=200`), path param (`/thumbnail/200`), multipart form field (`-F long=200`), or header (`X-Long-Axis: 200`). Optional **`quality`** defaults to `85` (`1..100`).

```bash
# 1. Raw JPEG body + query parameter
curl -s -D - \
  --data-binary @photo.jpg \
  -H 'Content-Type: image/jpeg' \
  'http://127.0.0.1:8080/thumbnail?long=200&quality=88' \
  -o thumb_200.jpg

# 2. Raw JPEG body + path parameter
curl -s \
  --data-binary @photo.jpg \
  -H 'Content-Type: image/jpeg' \
  http://127.0.0.1:8080/thumbnail/180 \
  -o thumb_180.jpg

# 3. Standard multipart/form-data file upload
curl -s \
  -F 'file=@photo.jpg' \
  -F 'long=160' \
  -F 'quality=90' \
  http://127.0.0.1:8080/resize \
  -o thumb_160.jpg

# 4. Health check
curl -s http://127.0.0.1:8080/health
```

Successful responses return `200 OK` with `Content-Type: image/jpeg`, the raw resized JPEG bytes, and metadata headers:

```text
HTTP/1.1 200 OK
Content-Type: image/jpeg
X-Original-Width: 640
X-Original-Height: 480
X-Width: 200
X-Height: 150
X-Quality: 88
X-Processing-Ms: 451
Content-Length: 3971
```

## Verification & Proof

### 1. Built-in `.plang` Test Suite (VM & AOT Parity)

```bash
prefix-compiler check examples/jpeg-thumbnailer/server.plang --json --perf
prefix-compiler fmt examples/jpeg-thumbnailer --check
prefix-compiler test examples/jpeg-thumbnailer/jpeg_test.plang --json
prefix-compiler test examples/jpeg-thumbnailer/jpeg_test.plang --aot --json
```

All 6 unit & integration tests pass on both backends (`6 passed, 0 failed`).

### 2. Pure `.plang` Live HTTP Proof (`verify.plang`)

```bash
PORT=18091 /tmp/jpeg_thumbnailer &
PORT=18091 prefix-compiler run examples/jpeg-thumbnailer/verify.plang
```

Verified output against the compiled AOT server (and identically against the Tier 2 VM server):

```text
Verifying pure-.plang JPEG thumbnail server at http://127.0.0.1:18091
[PASS] GET / -> service=plang-jpeg-thumbnailer
[PASS] POST /thumbnail?long=160 (raw binary): 320x240 (3078 B) -> 160x120 (1819 B) in 124 ms
[PASS] POST /thumbnail/100 (path param): 150x250 (3169 B) -> 60x100 (1348 B) in 59 ms
[PASS] POST /resize (multipart/form-data): 200x160 (2319 B) -> 80x64 (910 B) in 50 ms
[PASS] Error handling: missing 'long' -> 400, invalid JPEG -> 400
[PASS] GET /health -> status=ok requests_served=3
All live HTTP JPEG thumbnail verification checks passed!
```

### 3. External Interoperability (`libjpeg-turbo` / Pillow + `file(1)`)

Tested against real baseline JPEGs generated by Pillow (`libjpeg-turbo`) across every major subsampling mode and validated back through `file(1)` and Pillow against Pillow's native `BOX` resize:

| Input Fixture | Input Size | Output Size | Upload Mode | MAE (/255) | PSNR |
|---|---|---|---|---|---|
| Landscape 4:2:0 | `640x480` (17,770 B) | `200x150` (3,971 B) | raw binary (`?long=200`) | 1.64 | 36.2 dB |
| Portrait 4:2:0 | `360x640` (13,562 B) | `101x180` (2,682 B) | path param (`/thumbnail/180`) | 1.99 | 34.9 dB |
| Square 4:4:4 | `300x300` (13,814 B) | `120x120` (3,005 B) | `multipart/form-data` | 2.11 | 33.9 dB |
| Odd dims 4:2:2 | `333x217` (6,738 B) | `111x72` (1,924 B) | raw binary (`/resize?long=111`) | 3.21 | 32.0 dB |
| Grayscale (1-comp) | `256x192` (3,809 B) | `128x96` (1,865 B) | raw binary (`?long=128`) | 0.81 | 42.8 dB |
| Restart markers (DRI) | `320x240` (7,318 B) | `160x120` (2,918 B) | raw binary (`?long=160`) | 1.93 | 36.0 dB |
| Progressive (SOF2) | `160x120` (2,846 B) | `HTTP 422` JSON error | raw binary (`?long=80`) | — | — |

## Experimental Findings & Benchmark vs. Pillow

Measured end-to-end (`decode` → `resize` → `encode`, `quality=85`) on identical 4:2:0 JPEGs against Pillow 13.0 (`libjpeg-turbo` + C SIMD `Image.Resampling.BOX`):

| Case | Pillow (C SIMD) | Pure `.plang` AOT | Pure `.plang` VM | AOT vs. Pillow | Output Size (Pillow / `.plang`) |
|---|---|---|---|---|---|
| `320×240 → 160×120` | 1.25 ms (`0.50` / `0.51` / `0.23`) | 129 ms (`78` / `32` / `19`) | 526 ms (`268` / `162` / `96`) | ~103× | 2,853 B / 2,918 B |
| `640×480 → 200×150` | 2.95 ms (`1.20` / `1.42` / `0.32`) | 500 ms (`325` / `137` / `38`) | 1,780 ms (`1,036` / `590` / `154`) | ~169× | 3,537 B / 3,553 B |
| `1280×960 → 200×150` | 8.87 ms (`4.21` / `4.28` / `0.38`) | 2,097 ms (`1,639` / `415` / `44`) | 5,997 ms (`4,063` / `1,777` / `157`) | ~236× | 3,506 B / 3,518 B |

*(Breakdown in parentheses is `decode / resize / encode` in ms.)*

### Language & Compiler Takeaways Tracked from This Experiment

Running this experiment directly motivated the following roadmap issues:

- **HTTP non-JSON body parsing bug:** [#26](https://github.com/sdcalmes/prefix-compiler/issues/26)
- **Lexer/syntax polish (`0xFF`, `0b1010`, `1_000`, `for _ in ...`):** [#27](https://github.com/sdcalmes/prefix-compiler/issues/27)
- **Bulk `bytes` & buffer primitives (`bytes.extend`, `bytes.index_from`, endian helpers, `list.fill`, `ushr`):** [#28](https://github.com/sdcalmes/prefix-compiler/issues/28)
- **Module-level immutable constants (`const`):** [#29](https://github.com/sdcalmes/prefix-compiler/issues/29)
- **Lifting the practical `MAX_LOCALS = 32` ceiling via dead-local slot reuse:** [#30](https://github.com/sdcalmes/prefix-compiler/issues/30)
- **Tier 3 AOT integer unboxing & loop-hoisted `bytes` slice borrows:** [#31](https://github.com/sdcalmes/prefix-compiler/issues/31)
- **HTTP server parsed query params, multi-core worker pool, and `start`/`close` handle:** [#32](https://github.com/sdcalmes/prefix-compiler/issues/32)
- **Stdlib compression (`zlib`/`deflate`/`gzip`), checksums (`crc32`/`adler32`), and `multipart/form-data`:** [#33](https://github.com/sdcalmes/prefix-compiler/issues/33)
