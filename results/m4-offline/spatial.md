# M4 spatial component measurements

Measured on Apple M4 with 24 GiB RAM, macOS-27.2.1-arm64-arm-64bit-Mach-O, Python 3.14.7, NumPy 2.5.5 and SciPy 1.18.1.
Each of 5 repeats ran 14 held-out bilingual spatial anchors 100 times. The test uses an inclusive one-metre radius for every anchor. This isolates radius lookup from anchor resolution and language-model inference.

| Objects | Scan µs (range) | Tree µs (range) | Tree setup ms | Speedup | Tree queries/s | Exact ID-set agreement |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 3.28 (3.11–3.44) | 2.87 (2.63–3.27) | 0.136 | 1.14× | 348,707 | 100% |
| 180 | 8.70 (8.67–9.04) | 2.75 (2.60–2.80) | 0.267 | 3.16× | 362,980 | 100% |
| 360 | 17.05 (17.02–17.65) | 2.83 (2.61–3.01) | 0.436 | 6.03× | 353,721 | 100% |

![Radius query latency](spatial.png)

All radius results met the exact ID-set agreement target against brute force on every repeat. Tree setup includes lexical metadata. The raw file records process RSS changes, which can be zero or affected by allocator reuse. This run made no model calls and used zero model tokens. End-to-end accuracy, resource thresholds and model variability require the NVIDIA run described in the README.

[Raw measurements](spatial.json)
