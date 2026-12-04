#!/usr/bin/env node
import {
  DEFAULT_DIMS,
  HyperVector,
  ProceduralCodebook,
  cosineSimilarityF64,
} from "../src/vsa-hdc.js";

const N_LABELS = 200;
const cookbook = new ProceduralCodebook(DEFAULT_DIMS);

for (let i = 0; i < N_LABELS; i++) {
  cookbook.register(`concept_${i}`);
}

// Measure on-demand SplitMix64 16,384-D materialization speed vs 60Hz budget (16.67ms)
const t0 = performance.now();
const sampleVectors = [];
for (let i = 0; i < N_LABELS; i++) {
  sampleVectors.push(cookbook.materialize(`concept_${i}`));
}
const materializeMs = performance.now() - t0;

// Measure pairwise binary orthogonality across 100 disjoint pairs
const sims16k = [];
const sims512 = [];
for (let i = 0; i < 100; i++) {
  const a = sampleVectors[i];
  const b = sampleVectors[i + 100];
  sims16k.push(Math.abs(a.similarity(b)));
  sims512.push(Math.abs(cosineSimilarityF64(a.projectTo512D(512), b.projectTo512D(512))));
}

const summarize = (arr) => {
  const mean = arr.reduce((x, y) => x + y, 0) / arr.length;
  const max = Math.max(...arr);
  return { meanAbs: Number(mean.toFixed(4)), maxAbs: Number(max.toFixed(4)) };
};

console.log(
  JSON.stringify(
    {
      dims: DEFAULT_DIMS,
      labels: N_LABELS,
      totalMaterializeMs: Number(materializeMs.toFixed(3)),
      perVectorMs: Number((materializeMs / N_LABELS).toFixed(4)),
      fits60HzFramePerVector: materializeMs / N_LABELS < 16.67,
      footprint: cookbook.footprintReport(),
      orthogonality16k: summarize(sims16k),
      orthogonality512dProjection: summarize(sims512),
    },
    null,
    2,
  ),
);
