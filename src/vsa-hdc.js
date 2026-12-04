// Zero-dependency 16,384-D MAP-VSA (Multiply-Add-Permute) Hyperdimensional Computing Engine.
// Upgrades earlier math.sin() low-entropy seeds to exact 64-bit SplitMix64 + FNV-1a-64 with
// bit-for-bit parity against python/vsa_hdc.py.

const MASK64 = 0xffffffffffffffffn;
const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;

export const DEFAULT_DIMS = 16384;

function popcount64(x) {
  let n = x & MASK64;
  n = n - ((n >> 1n) & 0x5555555555555555n);
  n = (n & 0x3333333333333333n) + ((n >> 2n) & 0x3333333333333333n);
  n = (n + (n >> 4n)) & 0x0f0f0f0f0f0f0f0fn;
  return Number(((n * 0x0101010101010101n) & MASK64) >> 56n);
}

/**
 * Deterministic 64-bit SplitMix64 step returning [nextState, mixedWord].
 */
export function splitMix64Next(state) {
  const s = (BigInt(state) + 0x9e3779b97f4a7c15n) & MASK64;
  let z = s;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
  z = (z ^ (z >> 31n)) & MASK64;
  return [s, z];
}

/**
 * Deterministic 64-bit FNV-1a hash over UTF-8 label bytes (matches python/vsa_hdc.py).
 */
export function seedFromLabel(label) {
  const bytes = new TextEncoder().encode(String(label ?? ''));
  let h = FNV_OFFSET;
  for (const b of bytes) {
    h = ((h ^ BigInt(b)) * FNV_PRIME) & MASK64;
  }
  return h;
}

export class HyperVector {
  constructor(dims = DEFAULT_DIMS, words = null) {
    if (!Number.isInteger(dims) || dims < 64 || dims % 64 !== 0) {
      throw new Error(`dims must be a positive multiple of 64 (got ${dims})`);
    }
    this.dims = dims;
    this.chunks = dims / 64;
    this.words = words ? new BigUint64Array(words) : new BigUint64Array(this.chunks);
    if (this.words.length !== this.chunks) {
      throw new Error(`Expected ${this.chunks} u64 words, got ${this.words.length}`);
    }
  }

  static fromSeed(seed, dims = DEFAULT_DIMS) {
    const hv = new HyperVector(dims);
    let st = BigInt(seed) & MASK64;
    for (let i = 0; i < hv.chunks; i++) {
      const [nextSt, word] = splitMix64Next(st);
      st = nextSt;
      hv.words[i] = word;
    }
    return hv;
  }

  static fromLabel(label, dims = DEFAULT_DIMS) {
    return HyperVector.fromSeed(seedFromLabel(label), dims);
  }

  static analogy(a, b, c) {
    return b.bind(a).bind(c);
  }

  bind(other) {
    if (other.dims !== this.dims) throw new Error('Dimension mismatch');
    const out = new HyperVector(this.dims);
    for (let i = 0; i < this.chunks; i++) out.words[i] = this.words[i] ^ other.words[i];
    return out;
  }

  permute(shifts = 1) {
    const s = ((shifts % this.chunks) + this.chunks) % this.chunks;
    const out = new HyperVector(this.dims);
    for (let i = 0; i < this.chunks; i++) {
      out.words[(i + s) % this.chunks] = this.words[i];
    }
    return out;
  }

  unpermute(shifts = 1) {
    return this.permute(-shifts);
  }

  /**
   * Non-localized slice: evaluates Hamming similarity over only the first `activeWords` u64 chunks
   * (e.g. half = chunks/2 -> 8,192 dimensions surviving out of 16,384).
   */
  partialSimilarity(other, activeWords = this.chunks / 2) {
    if (other.dims !== this.dims) throw new Error('Dimension mismatch');
    const limit = Math.max(1, Math.min(this.chunks, activeWords));
    let diff = 0;
    for (let i = 0; i < limit; i++) diff += popcount64(this.words[i] ^ other.words[i]);
    return 1.0 - (2.0 * diff) / (limit * 64);
  }

  hammingDistance(other) {
    if (other.dims !== this.dims) throw new Error('Dimension mismatch');
    let diff = 0;
    for (let i = 0; i < this.chunks; i++) diff += popcount64(this.words[i] ^ other.words[i]);
    return diff;
  }

  similarity(other) {
    return 1.0 - (2.0 * this.hammingDistance(other)) / this.dims;
  }

  onesCount() {
    let ones = 0;
    for (let i = 0; i < this.chunks; i++) ones += popcount64(this.words[i]);
    return ones;
  }

  equals(other) {
    return this.dims === other.dims && this.hammingDistance(other) === 0;
  }

  toHex() {
    let out = '';
    for (let i = 0; i < this.chunks; i++) {
      out += this.words[i].toString(16).padStart(16, '0');
    }
    return out;
  }

  /**
   * Projects 16,384-D binary HyperVector into a lower-dimensional Float64 routing vector
   * (default 512-D: sums normalized +-1 bits across contiguous 32-bit blocks per coordinate).
   */
  projectTo512D(targetDims = 512) {
    if (!Number.isInteger(targetDims) || targetDims < 1 || this.dims % targetDims !== 0) {
      throw new Error(`targetDims (${targetDims}) must evenly divide dims (${this.dims})`);
    }
    const blockBits = this.dims / targetDims;
    const out = new Float64Array(targetDims);
    for (let d = 0; d < targetDims; d++) {
      const startBit = d * blockBits;
      let sum = 0;
      for (let b = 0; b < blockBits; b++) {
        const bitIdx = startBit + b;
        const word = this.words[bitIdx >>> 6];
        const isOne = ((word >> BigInt(bitIdx & 63)) & 1n) === 1n;
        sum += isOne ? 1 : -1;
      }
      out[d] = sum / Math.sqrt(blockBits);
    }
    return out;
  }
}

export function cosineSimilarityF64(a, b) {
  if (a.length !== b.length) throw new Error('Dimension mismatch');
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}

/**
 * Lazy SplitMix64 Procedural Codebook:
 * Persists only 8-byte BigInt seeds per label and expands 16,384-D vectors on-demand.
 * Exact bit-parity with HyperVector.fromLabel while reducing persistent storage 256:1 vs bit-packed
 * (2,048 B -> 8 B) and 16,384:1 vs Float64 (131,072 B -> 8 B).
 */
export class ProceduralCodebook {
  constructor(dims = DEFAULT_DIMS) {
    this.dims = dims;
    this.seeds = new Map();
  }

  register(label, explicitSeed = null) {
    const key = String(label);
    const seed = explicitSeed !== null ? BigInt(explicitSeed) & MASK64 : seedFromLabel(key);
    this.seeds.set(key, seed);
    return seed;
  }

  materialize(label) {
    const key = String(label);
    let seed = this.seeds.get(key);
    if (seed === undefined) {
      seed = this.register(key);
    }
    return HyperVector.fromSeed(seed, this.dims);
  }

  bindLabels(labelA, labelB) {
    return this.materialize(labelA).bind(this.materialize(labelB));
  }

  similarityLabels(labelA, labelB) {
    return this.materialize(labelA).similarity(this.materialize(labelB));
  }

  footprintReport() {
    const count = this.seeds.size;
    const seedBytes = count * 8;
    const bitPackedBytes = count * (this.dims / 8);
    const float64Bytes = count * this.dims * 8;
    return {
      entries: count,
      dims: this.dims,
      seedStorageBytes: seedBytes,
      bitPackedEquivalentBytes: bitPackedBytes,
      float64EquivalentBytes: float64Bytes,
      ratioVsBitPacked: count === 0 ? 0 : Number((bitPackedBytes / seedBytes).toFixed(1)),
      ratioVsFloat64: count === 0 ? 0 : Number((float64Bytes / seedBytes).toFixed(1)),
    };
  }
}

export class IntegerAccumulator {
  constructor(dims = DEFAULT_DIMS) {
    this.dims = dims;
    this.chunks = dims / 64;
    this.counts = new Int32Array(dims);
    this.itemsAdded = 0;
  }

  add(hv, weight = 1) {
    if (hv.dims !== this.dims) throw new Error('Dimension mismatch');
    this.itemsAdded++;
    for (let w = 0; w < this.chunks; w++) {
      const word = hv.words[w];
      const base = w * 64;
      for (let b = 0; b < 64; b++) {
        this.counts[base + b] += ((word >> BigInt(b)) & 1n) === 1n ? weight : -weight;
      }
    }
    return this;
  }

  threshold(tieBreakSeed = 0n) {
    const out = new HyperVector(this.dims);
    let st = BigInt(tieBreakSeed) & MASK64;
    for (let w = 0; w < this.chunks; w++) {
      let word = 0n;
      const base = w * 64;
      let tieWord = 0n;
      const [nextSt, rngWord] = splitMix64Next(st);
      st = nextSt;
      tieWord = rngWord;
      for (let b = 0; b < 64; b++) {
        const c = this.counts[base + b];
        const bit = c > 0 ? 1n : c < 0 ? 0n : ((tieWord >> BigInt(b)) & 1n);
        word |= bit << BigInt(b);
      }
      out.words[w] = word;
    }
    return out;
  }
}

export class ItemMemory {
  constructor(dims = DEFAULT_DIMS) {
    this.dims = dims;
    this.items = new Map();
  }

  add(name, hv = null) {
    const vec = hv || HyperVector.fromLabel(name, this.dims);
    this.items.set(name, vec);
    return vec;
  }

  get(name) {
    return this.items.get(name) || null;
  }

  query(hv, topK = 3, activeWords = null) {
    const scored = [];
    for (const [name, vec] of this.items.entries()) {
      const sim = activeWords != null ? hv.partialSimilarity(vec, activeWords) : hv.similarity(vec);
      scored.push({ name, similarity: sim });
    }
    scored.sort((a, b) => b.similarity - a.similarity);
    return scored.slice(0, topK);
  }
}
