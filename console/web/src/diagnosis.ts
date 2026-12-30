import type { RequestStats } from './requestStats';

export const MIN_P95_SAMPLES = 20;
export const MIN_INCREASE = 0.2;
export const MIN_INCREASE_MS = 1;

export const latencyMetrics = [
  ['ttft', 'ttft_ms'],
  ['tpot', 'tpot_ms'],
  ['queue', 'queue_wait_ms'],
  ['prefillWait', 'prefill_wait_ms'],
  ['prefill', 'prefill_ms'],
] as const;
const outcomes = ['rejected', 'failed', 'timeout'] as const;

export type Finding =
  | { kind: (typeof latencyMetrics)[number][0]; current: number; previous: number; increase: number }
  | { kind: (typeof outcomes)[number]; count: number; total: number };

interface Diagnosis {
  findings: Finding[];
  comparison: 'available' | 'insufficient' | 'incomplete';
}

export function diagnose({ current, previous }: RequestStats): Diagnosis {
  const findings: Finding[] = [];
  // Observed failures are useful even without a baseline or a complete request history.
  for (const kind of outcomes) {
    const count = current[kind];
    if (count > 0 && count <= current.total) findings.push({ kind, count, total: current.total });
  }
  if ([current, previous].some((s) => s && (s.lost || s.unknown || s.retention_limited))) {
    return { findings, comparison: 'incomplete' };
  }
  const duration = current.end_ms - current.start_ms;
  if (
    !previous ||
    duration <= 0 ||
    previous.start_ms < 0 ||
    previous.end_ms + 1 !== current.start_ms ||
    previous.end_ms - previous.start_ms !== duration
  ) {
    return { findings, comparison: 'insufficient' };
  }

  let comparison: Diagnosis['comparison'] = 'insufficient';
  // Each stage has its own measured requests. Comparing stages independently avoids
  // treating a missing measurement (for example TPOT for a single token) as zero.
  for (const [kind, field] of latencyMetrics) {
    const now = current[field];
    const before = previous[field];
    if (now.count < MIN_P95_SAMPLES || before.count < MIN_P95_SAMPLES) continue;
    const value = now.p95;
    const baseline = before.p95;
    if (value === null || baseline === null || value < 0 || baseline <= 0) continue;
    const increase = (value - baseline) / baseline;
    if (!Number.isFinite(increase)) continue;
    comparison = 'available';
    const threshold = Math.max(baseline + MIN_INCREASE_MS, baseline * (1 + MIN_INCREASE));
    if (value >= threshold) {
      findings.push({ kind, current: value, previous: baseline, increase });
    }
  }
  return { findings, comparison };
}
