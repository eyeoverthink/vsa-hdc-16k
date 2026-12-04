import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import {
  DEFAULT_DIMS,
  HyperVector,
  IntegerAccumulator,
  ItemMemory,
  ProceduralCodebook,
  cosineSimilarityF64,
} from '../src/vsa-hdc.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function runPython(args) {
  for (const cmd of ['python3', 'python']) {
    try {
      return execFileSync(cmd, args, { cwd: ROOT, encoding: 'utf8' });
    } catch (err) {
      if (err?.code === 'ENOENT') continue;
      if (typeof err?.status === 'number') throw err;
    }
  }
  throw new Error('No python executable found');
}

test('SplitMix64 generates balanced ~50% ones across 16,384 dimensions and zero collisions across 500 labels', () => {
  const seen = new Set();
  for (let i = 0; i < 500; i++) {
    const hv = HyperVector.fromLabel(`concept_${i}`);
    const ratio = hv.onesCount() / DEFAULT_DIMS;
    assert.ok(ratio > 0.47 && ratio < 0.53, `unbalanced ones ratio ${ratio}`);
    const hex = hv.toHex();
    assert.ok(!seen.has(hex), 'duplicate vector');
    seen.add(hex);
  }
});

test('XOR bind is self-inverse and cyclic permutation preserves orthogonality and recovers exact order', () => {
  const a = HyperVector.fromLabel('alpha');
  const b = HyperVector.fromLabel('beta');
  const bound = a.bind(b);
  assert.ok(Math.abs(bound.similarity(a)) < 0.05);
  assert.ok(bound.bind(b).equals(a));

  const shifted = a.permute(3);
  assert.ok(Math.abs(shifted.similarity(a)) < 0.05, 'permuted vector must be nearly orthogonal');
  assert.ok(shifted.unpermute(3).equals(a));
});

test('IntegerAccumulator avoids XOR A^A=0 self-cancellation and maintains high recall even at 50% dimensions', () => {
  const mem = new ItemMemory(DEFAULT_DIMS);
  const items = [];
  for (let i = 0; i < 60; i++) {
    const v = mem.add(`tok_${i}`);
    items.push(v);
  }
  // Superimpose duplicate identical copies (would cancel to 0 under XOR!)
  const acc = new IntegerAccumulator(DEFAULT_DIMS);
  acc.add(items[0]).add(items[0]);
  for (let i = 1; i < 25; i++) acc.add(items[i]);

  const bundle = acc.threshold(42n);
  const topFull = mem.query(bundle, 1);
  assert.equal(topFull[0].name, 'tok_0');
  assert.ok(bundle.partialSimilarity(items[0], 128) > 0.25, '50% dimension slice still retains strong match');
});

test('Holographic analogy solves A:B :: C:X via single XOR relation extraction', () => {
  const mem = new ItemMemory(DEFAULT_DIMS);
  const usa = mem.add('USA');
  const dc = mem.add('Washington_DC');
  const france = mem.add('France');
  const paris = mem.add('Paris');
  mem.add('Berlin');

  // Bind structured relation: rel = France^Paris ; approx = USA^Washington_DC
  // Test exact MAP-VSA transfer when role-filler pairs share identical relation vector R:
  const rel = HyperVector.fromLabel('REL_CAPITAL');
  const usaPair = usa.bind(rel); // represent role relation
  const francePair = france.bind(rel);
  const q = HyperVector.analogy(usa, usaPair, france);
  assert.ok(q.equals(francePair));

  // Add role-filler records into memory and check retrieval after 50-item noise bundle:
  const usaCapital = HyperVector.fromLabel('USA_CAPITAL');
  const acc = new IntegerAccumulator(DEFAULT_DIMS);
  acc.add(usa.bind(dc)).add(france.bind(paris));
  for (let i = 0; i < 10; i++) acc.add(HyperVector.fromLabel(`noise_${i}`));
  const kb = acc.threshold(99n);
  const queriedParis = kb.bind(france);
  assert.equal(mem.query(queriedParis, 1)[0].name, 'Paris');
  assert.ok(usaCapital.onesCount() > 7500);
});

test('Cross-runtime Node <-> Python exact SplitMix64 hex bit-parity', () => {
  const labels = ['AeonKronos', 'SVA-ER/1', 'test_label_01'];
  const pyOut = JSON.parse(runPython([
    '-c',
    `import json, sys; sys.path.insert(0, 'python'); from vsa_hdc import HyperVector; print(json.dumps([HyperVector.from_label(x).to_hex() for x in ${JSON.stringify(labels)}]))`,
  ]));
  for (let i = 0; i < labels.length; i++) {
    assert.equal(HyperVector.fromLabel(labels[i]).toHex(), pyOut[i]);
  }
});

test('ProceduralCodebook stores 8B seeds with 256:1 bit-packed ratio & projectTo512D preserves routing similarity', () => {
  const cb = new ProceduralCodebook(DEFAULT_DIMS);
  cb.register('alpha');
  cb.register('beta');

  assert.ok(cb.materialize('alpha').equals(HyperVector.fromLabel('alpha')));
  assert.ok(cb.bindLabels('alpha', 'beta').equals(HyperVector.fromLabel('alpha').bind(HyperVector.fromLabel('beta'))));

  const fp = cb.footprintReport();
  assert.equal(fp.entries, 2);
  assert.equal(fp.seedStorageBytes, 16);
  assert.equal(fp.ratioVsBitPacked, 256);
  assert.equal(fp.ratioVsFloat64, 16384);

  const pAlpha = cb.materialize('alpha').projectTo512D(512);
  const pBeta = cb.materialize('beta').projectTo512D(512);
  assert.equal(pAlpha.length, 512);
  assert.ok(Math.abs(cosineSimilarityF64(pAlpha, pAlpha) - 1.0) < 1e-12);
  assert.ok(Math.abs(cosineSimilarityF64(pAlpha, pBeta)) < 0.15);
});
