import type { Translate } from './i18n';

export const benchModeKey = {
  decode: 'benchDecode',
  cold: 'benchCold',
  mtp: 'benchMtp',
  dflash: 'benchDflash',
  dfly2: 'benchDfly',
} as const;
export const benchStatusKey = {
  waiting: 'benchWaiting',
  running: 'running',
  cancelling: 'benchCancelling',
  completed: 'completed',
  failed: 'failed',
  cancelled: 'cancelled',
} as const;

export const benchStageKey = {
  waiting_gpu: 'benchStageWaitingGpu',
  version: 'benchStageVersion',
  baseline: 'benchStageBaseline',
  speculative: 'benchStageSpeculative',
  running: 'benchStageRunning',
  verifying: 'benchStageVerifying',
  cancelling: 'benchStageCancelling',
} as const;

export const benchStepKey = {
  waiting_gpu: 'benchStepGpu',
  baseline: 'benchStepBaseline',
  speculative: 'benchStepSpeculative',
  verifying: 'benchStepVerify',
  running: 'benchStepRun',
} as const;

export type BenchMode = keyof typeof benchModeKey;
export type BenchStage = keyof typeof benchStageKey;
export type BenchStepKey = keyof typeof benchStepKey;

export interface BenchStep {
  key: BenchStepKey;
  state: 'done' | 'active' | 'pending';
}

export interface BenchModel {
  id: string;
  architecture: string;
  kv_cache_dtype: string;
  kv_cache_dtypes?: string[];
  mtp_depths?: number[];
  dflash_block_sizes?: number[];
  modes: BenchMode[];
  drafts: string[];
  contexts: number[];
  batches: number[];
  max_context: number;
  max_total_tokens: number;
}

export interface BenchPlan {
  model_id: string;
  mode: BenchMode;
  batch_size: number;
  prompt_len: number;
  decode_steps: number;
  draft_id?: string;
  kv_cache_dtype?: string;
  mtp_depth?: number;
  dflash_block_size?: number;
}

export interface BenchJob extends Omit<
  BenchPlan,
  'draft_id' | 'kv_cache_dtype' | 'mtp_depth' | 'dflash_block_size'
> {
  id: string;
  architecture: string;
  kv_cache_dtype: string;
  draft_id: string | null;
  mtp_depth?: number | null;
  dflash_block_size?: number | null;
  stage?: BenchStage | null;
  started_at_ms: number;
  ended_at_ms: number | null;
  status: keyof typeof benchStatusKey;
  error: string | null;
  version: string | null;
  binary_sha256: string | null;
  gpu: string | null;
  driver: string | null;
  metrics: Record<string, number>;
}

export interface BenchData {
  enabled: boolean;
  blocked: 'disabled' | 'engine_running' | 'busy' | 'no_models' | null;
  models: BenchModel[];
  active: BenchJob | null;
  history: BenchJob[];
}

const errorKeys = {
  gpu_busy: 'benchGpuBusy',
  gpu_unavailable: 'benchGpuUnavailable',
  engine_running: 'benchRunning',
  launch_failed: 'benchLaunchFailed',
  benchmark_failed: 'benchFailed',
  invalid_report: 'benchInvalidReport',
  output_mismatch: 'benchMismatch',
  timed_out: 'benchTimeout',
  storage_error: 'benchStorage',
  model_changed: 'benchModelChanged',
} as const;

export function benchError(t: Translate, error: string | null) {
  return error && Object.hasOwn(errorKeys, error)
    ? t(errorKeys[error as keyof typeof errorKeys])
    : t('requestError');
}

export function isSpeculativeMode(mode: BenchMode) {
  return mode === 'mtp' || mode === 'dflash' || mode === 'dfly2';
}

export function benchStage(job: Pick<BenchJob, 'mode' | 'status' | 'stage'>): BenchStage {
  if (job.status === 'cancelling' || job.stage === 'cancelling') return 'cancelling';
  if (job.stage && Object.hasOwn(benchStageKey, job.stage)) return job.stage;
  if (job.status === 'running') {
    return isSpeculativeMode(job.mode) ? 'baseline' : 'running';
  }
  return 'waiting_gpu';
}

export function benchSteps(job: Pick<BenchJob, 'mode' | 'status' | 'stage'>): BenchStep[] {
  const current = benchStage(job);
  const order: BenchStepKey[] = isSpeculativeMode(job.mode)
    ? ['waiting_gpu', 'baseline', 'speculative', 'verifying']
    : ['waiting_gpu', 'running'];
  const activeIndex =
    current === 'version' ? 0 : current === 'cancelling' ? -1 : order.indexOf(current as BenchStepKey);
  return order.map((key, index) => ({
    key,
    state:
      activeIndex < 0
        ? 'pending'
        : index < activeIndex
          ? 'done'
          : index === activeIndex
            ? 'active'
            : 'pending',
  }));
}

function defaultKvDtype(model: BenchModel): string | undefined {
  if (!model.kv_cache_dtypes || model.kv_cache_dtypes.length <= 1) return undefined;
  return model.kv_cache_dtypes.includes(model.kv_cache_dtype)
    ? model.kv_cache_dtype
    : model.kv_cache_dtypes[0];
}

function defaultMtpDepth(model: BenchModel): number | undefined {
  if (!model.mtp_depths?.length) return undefined;
  return model.mtp_depths.includes(3) ? 3 : model.mtp_depths[0];
}

function defaultDflashBlockSize(model: BenchModel): number | undefined {
  if (!model.dflash_block_sizes?.length) return undefined;
  const preferred = model.architecture === 'muse_glimmer' ? 16 : 8;
  return model.dflash_block_sizes.includes(preferred) ? preferred : model.dflash_block_sizes[0];
}

export function initialPlan(model: BenchModel): BenchPlan {
  const mode = model.modes[0];
  const kv = defaultKvDtype(model);
  const mtpDepth = mode === 'mtp' ? defaultMtpDepth(model) : undefined;
  const dflashBlock = mode === 'dflash' ? defaultDflashBlockSize(model) : undefined;
  return {
    model_id: model.id,
    mode,
    batch_size: model.batches[0],
    prompt_len: model.contexts[0],
    decode_steps: 64,
    ...(kv !== undefined && { kv_cache_dtype: kv }),
    ...(mode === 'dflash' && { draft_id: model.drafts[0] }),
    ...(mtpDepth !== undefined && { mtp_depth: mtpDepth }),
    ...(dflashBlock !== undefined && { dflash_block_size: dflashBlock }),
  };
}

export function switchMode(model: BenchModel, plan: BenchPlan, mode: BenchMode): BenchPlan {
  const next: BenchPlan = { ...plan, mode };
  if (next.mode === 'cold') {
    next.batch_size = 1;
    next.decode_steps = 64;
  }
  if (next.mode === 'dflash') {
    next.draft_id = model.drafts[0];
    const block = defaultDflashBlockSize(model);
    if (block !== undefined) next.dflash_block_size = block;
    else delete next.dflash_block_size;
  } else {
    delete next.draft_id;
    delete next.dflash_block_size;
  }
  if (next.mode === 'mtp') {
    const depth = defaultMtpDepth(model);
    if (depth !== undefined) next.mtp_depth = depth;
    else delete next.mtp_depth;
  } else {
    delete next.mtp_depth;
  }
  return next;
}

export function planProblem(model: BenchModel, plan: BenchPlan) {
  const {
    mode,
    model_id,
    prompt_len,
    batch_size,
    decode_steps,
    draft_id,
    kv_cache_dtype,
    mtp_depth,
    dflash_block_size,
  } = plan;
  const allowedKv = model.kv_cache_dtypes?.length ? model.kv_cache_dtypes : [model.kv_cache_dtype];
  const allowedMtp = model.mtp_depths ?? [];
  const allowedBlocks = model.dflash_block_sizes ?? [];
  if (
    model_id !== model.id ||
    !model.modes.includes(mode) ||
    !model.contexts.includes(prompt_len) ||
    !model.batches.includes(batch_size) ||
    (mode === 'cold' && batch_size !== 1) ||
    (mode === 'dflash' ? !draft_id || !model.drafts.includes(draft_id) : draft_id !== undefined) ||
    (kv_cache_dtype !== undefined && !allowedKv.includes(kv_cache_dtype)) ||
    (mode === 'mtp' ? mtp_depth !== undefined && !allowedMtp.includes(mtp_depth) : mtp_depth !== undefined) ||
    (mode === 'dflash'
      ? dflash_block_size !== undefined && !allowedBlocks.includes(dflash_block_size)
      : dflash_block_size !== undefined)
  )
    return 'benchModelChanged';
  if (!Number.isInteger(decode_steps) || decode_steps < 2 || decode_steps > 512) return 'benchBadSteps';
  // Cold Prefill generates one token to measure TTFT.
  const context = prompt_len + (mode === 'cold' ? 1 : decode_steps);
  if (context > model.max_context) return 'benchOverContext';
  if (context * batch_size > model.max_total_tokens) return 'benchOverBudget';
  return null;
}
