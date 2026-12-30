import { known } from './format';
import type { Filter } from './history';
import type { Sample } from './types';

export type PerformanceRate = 'decode_tps' | 'prefill_tps' | 'ttft_ms' | 'tpot_ms';

export function historicalFilter(filter: Filter) {
  return !!(filter.model_id || filter.run_id || filter.range || filter.source === 'prometheus');
}

// The latency denominators count completed requests. Throughput includes idle
// intervals, weighted by duration, even when the collector changes cadence.
export function weightedMean(points: Sample[], key: PerformanceRate) {
  const weightKey =
    key === 'ttft_ms' ? 'ttft_seconds_count' : key === 'tpot_ms' ? 'tpot_seconds_count' : 'seconds';
  let total = 0;
  let count = 0;
  for (const p of points) {
    const value = p.rates[key];
    const weight = p.totals?.[weightKey];
    if (!known(value) || !known(weight) || weight <= 0) continue;
    total += value * weight;
    count += weight;
  }
  return count && Number.isFinite(total) ? total / count : null;
}

export function minuteSamples(points: Sample[], endMs: number) {
  return points.filter((p) => p.ts > endMs - 60_000 && p.ts <= endMs && (p.totals?.seconds ?? 0) <= 60);
}

export function lastReading(points: Sample[], key: PerformanceRate) {
  const throughput = key === 'prefill_tps' || key === 'decode_tps';
  for (let i = points.length - 1; i >= 0; i--) {
    const value = points[i].rates[key];
    if (known(value) && (!throughput || value > 0)) return { value, ts: points[i].ts };
  }
  return null;
}
