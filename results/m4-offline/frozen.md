# M4 frozen CLIP planner replay

Ran five fresh planning passes on Apple M4, macOS-27.2.1-arm64-arm-64bit-Mach-O, Python 3.14.7 and Torch 2.15.0. CLIP ViT-B/32 ran on CPU with 4 Torch threads. The test used 114 fixed reference parses at each size.

| Objects | Anchor | Ranking | Candidate set | Crop order | Schedule | Classical | Replay median s |
| ---: | --- | --- | --- | --- | --- | --- | ---: |
| 60 | Identical | Identical | Identical | Identical | Identical | Identical | 0.023 |
| 180 | Identical | Identical | Identical | Identical | Identical | Identical | 0.064 |
| 360 | Identical | Identical | Identical | Identical | Identical | Identical | 0.122 |

The replay used real image and text embeddings and the production 50% budget planner. Reference parses and cached text vectors were held fixed. Cutoffs were fitted on the calibration split, with unit gains for this experiment because no verifier was called. No language-model token usage or response variability is inferred from these measurements.

[Raw decision hashes](frozen.json)
