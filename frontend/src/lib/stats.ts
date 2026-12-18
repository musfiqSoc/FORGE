import { REF } from './risk';
import { SENSORS, type PredictionRecord, type SensorKey } from '../types';

export const psi = (expected: number[], actual: number[]) =>
  expected.reduce((s, e, i) => {
    const x = Math.max(e, 1e-4), y = Math.max(actual[i], 1e-4);
    return s + (y - x) * Math.log(y / x);
  }, 0);

export function psiFor(key: SensorKey, values: number[]): number | null {
  if (!values.length) return null;
  const f = REF.features[key];
  const counts = new Array(f.psiProps.length).fill(0);
  for (const v of values) { let i = 0; while (i < f.psiEdges.length && v > f.psiEdges[i]) i++; counts[i]++; }
  return psi(f.psiProps, counts.map((c) => c / values.length));
}
export function psiType(records: PredictionRecord[]): number | null {
  if (!records.length) return null;
  const t = REF.type, total = t.L + t.M + t.H;
  const e = [t.L / total, t.M / total, t.H / total];
  const a = (['L', 'M', 'H'] as const).map((k) => records.filter((r) => r.input.Type === k).length / records.length);
  return psi(e, a);
}
export function liveHist(key: SensorKey, values: number[]): number[] {
  const { min, max, counts } = REF.features[key].hist;
  const out = new Array(counts.length).fill(0);
  for (const v of values) out[Math.max(0, Math.min(counts.length - 1, Math.floor(((v - min) / (max - min)) * counts.length)))]++;
  return out.map((c) => c / Math.max(values.length, 1));
}
export const psiStatus = (v: number) => (v < 0.1 ? 'Stable' : v < 0.25 ? 'Moderate shift' : 'Significant shift');
export const psiColor = (v: number) => (v < 0.1 ? '#2dd4bf' : v < 0.25 ? '#f5b84a' : '#f0605d');
export const featureValues = (rs: PredictionRecord[], key: SensorKey) => rs.map((r) => r.input[key]);
export { SENSORS };

export const fmtTime = (iso: string) => new Date(iso).toLocaleString(undefined, { month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit' });
export const pct = (p: number, d = 1) => (p * 100).toFixed(d) + '%';
