import ref from '../data/referenceSummary.json';
import { SENSORS, type PredictInput, type SensorKey } from '../types';

export type RiskLevel = 'low' | 'watch' | 'high' | 'critical';
export const RISK: Record<RiskLevel, { label: string; color: string; guidance: string }> = {
  low: { label: 'Low', color: '#2dd4bf', guidance: 'No failure signal at the current readings. Continue the scheduled inspection routine.' },
  watch: { label: 'Watch', color: '#f5b84a', guidance: 'Probability is approaching the alert threshold. Re-check readings on the next cycle and bring the routine inspection forward.' },
  high: { label: 'High', color: '#f0605d', guidance: 'The model flags a likely failure (at or above threshold). Plan an inspection soon and review tool condition, load and cooling.' },
  critical: { label: 'Critical', color: '#ff4d6d', guidance: 'Strong failure signal. Prioritise an inspection now and consider taking the machine out of service until it is checked.' },
};
export const LEVELS: RiskLevel[] = ['low', 'watch', 'high', 'critical'];

// Bands are UI conventions anchored to the threshold returned by the API (not model outputs).
export function riskLevel(p: number, threshold: number): RiskLevel {
  if (p >= 0.5) return 'critical';
  if (p >= threshold) return 'high';
  if (p >= threshold * 0.5) return 'watch';
  return 'low';
}

export const REF = ref;
export function readingFlags(input: PredictInput): string[] {
  const out: string[] = [];
  for (const s of SENSORS) {
    const f = REF.features[s.key as SensorKey];
    const v = input[s.key];
    if (v > f.p95) out.push(`${s.short} ${v} ${s.unit} is above the reference 95th percentile (${f.p95}).`);
    else if (v < f.p05) out.push(`${s.short} ${v} ${s.unit} is below the reference 5th percentile (${f.p05}).`);
  }
  return out;
}
