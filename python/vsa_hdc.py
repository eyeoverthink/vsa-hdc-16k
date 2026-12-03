"""Zero-dependency Python 3.10+ port of 16,384-D MAP-VSA with bit-exact Node.js parity."""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

MASK64 = 0xFFFFFFFFFFFFFFFF
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
DEFAULT_DIMS = 16384


def splitmix64_next(state: int) -> Tuple[int, int]:
    s = (int(state) + 0x9E3779B97F4A7C15) & MASK64
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return s, z


def seed_from_label(label: str) -> int:
    h = FNV_OFFSET
    for b in str(label).encode("utf-8"):
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


class HyperVector:
    def __init__(self, dims: int = DEFAULT_DIMS, words: Optional[List[int]] = None):
        if dims < 64 or dims % 64 != 0:
            raise ValueError(f"dims must be a positive multiple of 64 (got {dims})")
        self.dims = dims
        self.chunks = dims // 64
        if words is not None:
            if len(words) != self.chunks:
                raise ValueError(f"Expected {self.chunks} words, got {len(words)}")
            self.words = [w & MASK64 for w in words]
        else:
            self.words = [0] * self.chunks

    @classmethod
    def from_seed(cls, seed: int, dims: int = DEFAULT_DIMS) -> "HyperVector":
        hv = cls(dims)
        st = int(seed) & MASK64
        for i in range(hv.chunks):
            st, w = splitmix64_next(st)
            hv.words[i] = w
        return hv

    @classmethod
    def from_label(cls, label: str, dims: int = DEFAULT_DIMS) -> "HyperVector":
        return cls.from_seed(seed_from_label(label), dims)

    @staticmethod
    def analogy(a: "HyperVector", b: "HyperVector", c: "HyperVector") -> "HyperVector":
        return b.bind(a).bind(c)

    def bind(self, other: "HyperVector") -> "HyperVector":
        if other.dims != self.dims:
            raise ValueError("Dimension mismatch")
        return HyperVector(self.dims, [a ^ b for a, b in zip(self.words, other.words)])

    def permute(self, shifts: int = 1) -> "HyperVector":
        s = shifts % self.chunks
        rotated = [0] * self.chunks
        for i, w in enumerate(self.words):
            rotated[(i + s) % self.chunks] = w
        return HyperVector(self.dims, rotated)

    def unpermute(self, shifts: int = 1) -> "HyperVector":
        return self.permute(-shifts)

    def hamming_distance(self, other: "HyperVector") -> int:
        if other.dims != self.dims:
            raise ValueError("Dimension mismatch")
        return sum((a ^ b).bit_count() for a, b in zip(self.words, other.words))

    def similarity(self, other: "HyperVector") -> float:
        return 1.0 - (2.0 * self.hamming_distance(other)) / self.dims

    def to_hex(self) -> str:
        return "".join(f"{w:016x}" for w in self.words)


class IntegerAccumulator:
    def __init__(self, dims: int = DEFAULT_DIMS):
        self.dims = dims
        self.chunks = dims // 64
        self.counts = [0] * dims
        self.items_added = 0

    def add(self, hv: HyperVector, weight: int = 1) -> "IntegerAccumulator":
        if hv.dims != self.dims:
            raise ValueError("Dimension mismatch")
        self.items_added += 1
        for w in range(self.chunks):
            word = hv.words[w]
            base = w * 64
            for b in range(64):
                self.counts[base + b] += weight if ((word >> b) & 1) else -weight
        return self

    def threshold(self, tie_break_seed: int = 0) -> HyperVector:
        words = [0] * self.chunks
        st = int(tie_break_seed) & MASK64
        for w in range(self.chunks):
            st, tie_word = splitmix64_next(st)
            base = w * 64
            word = 0
            for b in range(64):
                c = self.counts[base + b]
                bit = 1 if c > 0 else (0 if c < 0 else ((tie_word >> b) & 1))
                word |= bit << b
            words[w] = word
        return HyperVector(self.dims, words)


class ItemMemory:
    def __init__(self, dims: int = DEFAULT_DIMS):
        self.dims = dims
        self.items: Dict[str, HyperVector] = {}

    def add(self, name: str, hv: Optional[HyperVector] = None) -> HyperVector:
        vec = hv if hv is not None else HyperVector.from_label(name, self.dims)
        self.items[name] = vec
        return vec

    def query(self, hv: HyperVector, top_k: int = 3) -> List[Tuple[str, float]]:
        scored = [(name, hv.similarity(vec)) for name, vec in self.items.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
