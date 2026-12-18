// Summarises the monitoring reference CSV into src/data/referenceSummary.json
// Usage: node scripts/build-reference.mjs <path/to/reference_data.csv>
import fs from 'node:fs';
const [, , src = 'reference_data.csv', out = 'src/data/referenceSummary.json'] = process.argv;
const lines = fs.readFileSync(src, 'utf8').trim().split(/\r?\n/);
const head = lines[0].split(',');
const rows = lines.slice(1).map((l) => l.split(','));
const NUM = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'];
const r = (x, d = 3) => Number(x.toFixed(d));
const features = {};
for (const name of NUM) {
  const ci = head.indexOf(name);
  if (ci < 0) throw new Error('Missing column ' + name);
  const v = rows.map((x) => Number(x[ci])).sort((a, b) => a - b);
  const n = v.length;
  const q = (p) => { const k = (n - 1) * p, f = Math.floor(k); return v[f] + (v[Math.min(f + 1, n - 1)] - v[f]) * (k - f); };
  const mean = v.reduce((s, x) => s + x, 0) / n;
  const std = Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0) / n);
  const min = v[0], max = v[n - 1], bins = 20, w = (max - min) / bins;
  const counts = new Array(bins).fill(0);
  for (const x of v) counts[Math.min(bins - 1, Math.floor((x - min) / w))]++;
  const edges = [...new Set([1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => q(i / 10)))];
  const props = new Array(edges.length + 1).fill(0);
  for (const x of v) { let i = 0; while (i < edges.length && x > edges[i]) i++; props[i]++; }
  features[name] = {
    min, max, mean: r(mean), std: r(std), p05: r(q(0.05)), p25: r(q(0.25)), p50: r(q(0.5)), p75: r(q(0.75)), p95: r(q(0.95)),
    hist: { min, max, counts }, psiEdges: edges, psiProps: props.map((c) => r(c / n, 6)),
  };
}
const ti = head.indexOf('Type');
const type = { L: 0, M: 0, H: 0 };
for (const x of rows) type[x[ti]]++;
fs.writeFileSync(out, JSON.stringify({ source: src.split(/[\\/]/).pop(), rows: rows.length, features, type }, null, 1));
console.log('wrote', out, rows.length, 'rows');
