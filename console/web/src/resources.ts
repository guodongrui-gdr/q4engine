import { known, metric, ratio } from './format';
import { href, type Filter } from './history';
import type { Sample } from './types';

const peakKeys = [
  'admission_waiting_requests',
  'scheduler_waiting_requests',
  'kv_pages_used',
  'kv_pages_reclaimable_idle',
  'resident_states_used',
  'used_bytes',
  'utilization',
  'power_w',
  'temperature_c',
  'clock_mhz',
] as const;

type PeakKey = (typeof peakKeys)[number];
export interface ResourcePeak {
  value: number;
  ts: number;
  run_id: string | null;
}

export function peakValue(point: Sample, key: PeakKey) {
  const peak = point.peaks?.[key];
  if (known(peak)) return peak;
  if (
    key === 'used_bytes' ||
    key === 'utilization' ||
    key === 'power_w' ||
    key === 'temperature_c' ||
    key === 'clock_mhz'
  )
    return point.gpu?.[key] ?? null;
  return metric(point, key);
}

export function peakRequestHref(filter: Filter, peak: ResourcePeak) {
  const range = { start_ms: Math.max(1, peak.ts - 15_000), end_ms: peak.ts + 15_000 };
  return href('requests', { ...filter, run_id: peak.run_id ?? filter.run_id }, range) + '&time_mode=overlap';
}

// Each pair has its own coverage. Missing power must exclude the interval's
// tokens as well as its energy from the efficiency calculation.
function weightedValue(points: Sample[], numerator: string, denominator: string) {
  let total = 0;
  let weight = 0;
  for (const { totals } of points) {
    const n = totals?.[numerator];
    const d = totals?.[denominator];
    if (!known(n) || !known(d) || d <= 0) continue;
    total += n;
    weight += d;
  }
  return { value: ratio(total, weight), weight };
}

export function summarizeResources(points: Sample[]) {
  const peaks: Partial<Record<PeakKey, ResourcePeak>> = {};
  let partial = false;
  for (const point of points) {
    partial ||= !!point.partial;
    for (const key of peakKeys) {
      const value = peakValue(point, key);
      if (known(value) && value > (peaks[key]?.value ?? -Infinity)) {
        peaks[key] = { value, ts: point.peak_ts?.[key] ?? point.ts, run_id: point.run_id };
      }
    }
  }
  const power = weightedValue(points, 'joules', 'power_seconds');
  return {
    peaks,
    partial,
    averagePower: power.value,
    powerSeconds: power.weight,
    averageUtilization: weightedValue(points, 'utilization_sum', 'utilization_seconds').value,
    tokensPerJoule: weightedValue(points, 'powered_tokens', 'decode_joules').value,
  };
}
