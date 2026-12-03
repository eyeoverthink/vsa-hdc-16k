import unittest
from vsa_hdc import HyperVector, IntegerAccumulator, ItemMemory


class TestVsaHdc(unittest.TestCase):
    def test_xor_and_permute_invariants(self):
        a = HyperVector.from_label("alpha")
        b = HyperVector.from_label("beta")
        self.assertEqual(a.bind(b).bind(b).hamming_distance(a), 0)
        self.assertLess(abs(a.permute(2).similarity(a)), 0.05)
        self.assertEqual(a.permute(2).unpermute(2).hamming_distance(a), 0)

    def test_integer_accumulator_superposition(self):
        mem = ItemMemory()
        for i in range(40):
            mem.add(f"item_{i}")
        acc = IntegerAccumulator()
        for i in range(20):
            acc.add(mem.items[f"item_{i}"])
        bundle = acc.threshold(7)
        for i in range(20):
            self.assertGreater(bundle.similarity(mem.items[f"item_{i}"]), 0.08)


if __name__ == "__main__":
    unittest.main()
