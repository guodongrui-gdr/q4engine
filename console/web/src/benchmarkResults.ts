import type { BenchJob } from './benchmark';

// Versions may differ so a new build can be measured against the previous one.
const conditions = [
  'model_id',
  'architecture',
  'kv_cache_dtype',
  'mode',
  'batch_size',
  'prompt_len',
  'decode_steps',
  'draft_id',
  'gpu',
  'driver',
] as const;

const sweepGroupKeys = ['model_id', 'architecture', 'kv_cache_dtype', 'mode', 'draft_id'] as const;

export type SweepAxis = 'batch_size' | 'prompt_len';

export const SWEEP_METRICS = [
  'decode_tps',
  'per_request_tps',
  'ttft_p95_ms',
  'tpot_p95_ms',
  'peak_vram_bytes',
  'prefill_tps',
  'ttft_ms',
] as const;

export type SweepMetric = (typeof SWEEP_METRICS)[number];

export interface SweepPoint {
  axisValue: number;
  job: BenchJob;
  runCount: number;
}

export interface SweepGroup {
  axis: SweepAxis;
  fixedKey: SweepAxis;
  fixedValue: number;
  fixedChoices: number[];
  points: SweepPoint[];
  availableMetrics: SweepMetric[];
}

export function canCompareRuns(current: BenchJob, baseline: BenchJob) {
  return (
    current.id !== baseline.id &&
    current.status === 'completed' &&
    baseline.status === 'completed' &&
    conditions.every((key) => current[key] === baseline[key]) &&
    (current.mtp_depth ?? null) === (baseline.mtp_depth ?? null) &&
    (current.dflash_block_size ?? null) === (baseline.dflash_block_size ?? null)
  );
}

export function sameSweepFamily(a: BenchJob, b: BenchJob) {
  return (
    a.status === 'completed' &&
    b.status === 'completed' &&
    sweepGroupKeys.every((key) => a[key] === b[key]) &&
    (a.mtp_depth ?? null) === (b.mtp_depth ?? null) &&
    (a.dflash_block_size ?? null) === (b.dflash_block_size ?? null)
  );
}

export function defaultSweepAxis(history: BenchJob[], anchor: BenchJob): SweepAxis {
  if (anchor.mode === 'cold') return 'prompt_len';
  const family = history.filter((row) => sameSweepFamily(anchor, row));
  const byBatch = new Set(
    family.filter((row) => row.prompt_len === anchor.prompt_len).map((row) => row.batch_size),
  ).size;
  const byContext = new Set(
    family.filter((row) => row.batch_size === anchor.batch_size).map((row) => row.prompt_len),
  ).size;
  return byContext > byBatch ? 'prompt_len' : 'batch_size';
}

export function buildSweepGroup(
  history: BenchJob[],
  anchor: BenchJob,
  axis: SweepAxis,
  fixedValue?: number,
): SweepGroup {
  const effectiveAxis: SweepAxis = anchor.mode === 'cold' ? 'prompt_len' : axis;
  const fixedKey: SweepAxis = effectiveAxis === 'batch_size' ? 'prompt_len' : 'batch_size';
  const family = history.filter((row) => sameSweepFamily(anchor, row));
  const fixedChoices = Array.from(new Set(family.map((row) => row[fixedKey]))).sort((a, b) => a - b);
  const resolvedFixed =
    fixedValue !== undefined && fixedChoices.includes(fixedValue)
      ? fixedValue
      : fixedChoices.includes(anchor[fixedKey])
        ? anchor[fixedKey]
        : (fixedChoices[0] ?? anchor[fixedKey]);

  const byPoint = new Map<number, { job: BenchJob; runCount: number }>();
  for (const row of family) {
    if (row[fixedKey] !== resolvedFixed) continue;
    const x = row[effectiveAxis];
    const existing = byPoint.get(x);
    if (!existing) {
      byPoint.set(x, { job: row, runCount: 1 });
    } else {
      existing.runCount += 1;
      if (row.started_at_ms > existing.job.started_at_ms) {
        existing.job = row;
      }
    }
  }

  const points: SweepPoint[] = Array.from(byPoint.entries())
    .sort(([a], [b]) => a - b)
    .map(([axisValue, entry]) => ({ axisValue, job: entry.job, runCount: entry.runCount }));

  const preferredOrder: SweepMetric[] =
    anchor.mode === 'cold'
      ? ['prefill_tps', 'ttft_ms', 'peak_vram_bytes']
      : ['decode_tps', 'per_request_tps', 'ttft_p95_ms', 'tpot_p95_ms', 'peak_vram_bytes'];

  const availableMetrics = preferredOrder.filter((metric) =>
    points.some((p) => {
      const value = p.job.metrics[metric];
      return typeof value === 'number' && Number.isFinite(value);
    }),
  );

  return {
    axis: effectiveAxis,
    fixedKey,
    fixedValue: resolvedFixed,
    fixedChoices,
    points,
    availableMetrics,
  };
}

export function benchmarkChange(name: string, current: number | undefined, baseline: number | undefined) {
  if (
    current === undefined ||
    baseline === undefined ||
    !Number.isFinite(current) ||
    !Number.isFinite(baseline) ||
    current < 0 ||
    baseline < 0
  )
    return null;
  const acceptance = name === 'accept_rate';
  if (!acceptance && baseline === 0) return null;
  const value = ((current - baseline) * 100) / (acceptance ? 1 : baseline);
  if (!Number.isFinite(value)) return null;
  const lowerIsBetter = name.endsWith('_ms') || name === 'peak_vram_bytes';
  const improved = lowerIsBetter ? value < 0 : value > 0;
  return {
    value,
    unit: acceptance ? 'pp' : '%',
    direction: value === 0 ? 'same' : improved ? 'better' : 'worse',
  } as const;
}
