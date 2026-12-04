# VSA-HDC 16K (`v1.1.0`)

**Zero-dependency 16,384-D MAP-VSA (Multiply-Add-Permute) Hyperdimensional Computing Engine for Node.js & Python with exact cross-runtime bit parity.**

Upgraded and benchmarked from the `Directive-2-Hdc-16384` / `AeonKronos` prototype by replacing `math.sin()` 10-bit low-entropy seeding with exact **64-bit SplitMix64 + FNV-1a-64** bit-generation and measuring the true empirical superposition capacity curve.

## Features

- **`HyperVector` (16,384-D, `256 x u64`):** `bind()` (XOR), `permute()` / `unpermute()` (cyclic block rotation preserving orthogonality), `similarity()`, `partialSimilarity()` (evaluates 50%-dimension survival cleanly), `projectTo512D()` (512-D routing projection), and zero-shot `analogy(a, b, c)`.
- **`ProceduralCodebook` (`v1.1.0`):** Lazy on-demand SplitMix64 16,384-D basis streaming storing only 8-byte `BigInt` seeds (`256:1` vs bit-packed `2,048 B`, `16,384:1` vs Float64 `131,072 B`; measured `0.14 ms`/vector expansion, `mean |sim| = 0.0059` at 16K-D).
- **`IntegerAccumulator`:** Coordinates accumulated in signed `Int32Array(16384)` before majority-rule thresholding — avoids XOR `A ^ A = 0` self-cancellation.
- **Bit-for-Bit Node ↔ Python Parity:** `src/vsa-hdc.js` and `python/vsa_hdc.py` emit identical 16,384-bit vectors for any string label or 64-bit seed.

## Quick Start & Capacity Benchmark

```bash
npm test
npm run benchmark
npm run benchmark:procedural
python -m unittest discover -s python
```

### Measured Capacity (`D = 16,384`, 1,000-item `ItemMemory`, `npm run benchmark`)

| Superposed Items (`k`) | Mean Target Sim | Max Distractor Sim | Full-Dim Recall (`>0.05`) | Half-Dim (`8,192`) Recall (`>0.05`) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0000 | 0.0194 | **100.0%** | **100.0%** |
| 5 | 0.3748 | 0.0231 | **100.0%** | **100.0%** |
| 10 | 0.2457 | 0.0181 | **100.0%** | **100.0%** |
| 25 | 0.1614 | 0.0189 | **100.0%** | **100.0%** |
| 50 | 0.1123 | 0.0200 | **100.0%** | **100.0%** |
| 100 | 0.0793 | 0.0264 | **100.0%** | **100.0%** |
| 200 | 0.0564 | 0.0211 | 82.0% | 73.5% |
| 400 | 0.0394 | 0.0228 | 10.75% | 18.25% |

