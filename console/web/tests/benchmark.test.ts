import { describe, expect, it } from 'vitest';
import {
  benchStage,
  benchStageKey,
  benchSteps,
  initialPlan,
  planProblem,
  switchMode,
  type BenchModel,
} from '../src/benchmark';
import { translate } from '../src/i18n';

const model: BenchModel = {
  id: 'qwen',
  architecture: 'qwen4_moe',
  kv_cache_dtype: 'nvfp4',
  modes: ['decode', 'cold', 'mtp', 'dflash'],
  contexts: [128, 4096, 32768, 1048064, 1048575],
  batches: [1, 2, 4, 8, 16, 32, 64],
  drafts: ['dflash-small'],
  max_context: 1048576,
  max_total_tokens: 1048576,
};

const tunableModel: BenchModel = {
  ...model,
  kv_cache_dtypes: ['nvfp4', 'fp8', 'bf16'],
  mtp_depths: [1, 2, 3, 4, 5],
  dflash_block_sizes: [4, 8, 16],
};

const plan = initialPlan(model);

describe('benchmark plan', () => {
  it('starts with a single request and only passes a draft for DFlash2', () => {
    expect(plan).toEqual({
      model_id: 'qwen',
      mode: 'decode',
      prompt_len: 128,
      batch_size: 1,
      decode_steps: 64,
    });
    const dflash = switchMode(model, plan, 'dflash');
    expect(dflash.draft_id).toBe('dflash-small');
    expect(planProblem(model, dflash)).toBeNull();
    expect(switchMode(model, dflash, 'mtp')).not.toHaveProperty('draft_id');
    expect(switchMode(model, dflash, 'decode')).toEqual(plan);
  });

  it('exposes optional whitelisted kv_cache_dtype, mtp_depth and dflash_block_size selectors', () => {
    const start = initialPlan(tunableModel);
    expect(start.kv_cache_dtype).toBe('nvfp4');
    expect(start.mtp_depth).toBeUndefined();
    expect(start.dflash_block_size).toBeUndefined();
    expect(planProblem(tunableModel, { ...start, kv_cache_dtype: 'fp8' })).toBeNull();
    expect(planProblem(tunableModel, { ...start, kv_cache_dtype: 'int4' })).toBe('benchModelChanged');

    const mtp = switchMode(tunableModel, start, 'mtp');
    expect(mtp.mtp_depth).toBe(3);
    expect(mtp.dflash_block_size).toBeUndefined();
    expect(planProblem(tunableModel, { ...mtp, mtp_depth: 5 })).toBeNull();
    expect(planProblem(tunableModel, { ...mtp, mtp_depth: 9 })).toBe('benchModelChanged');

    const dflash = switchMode(tunableModel, mtp, 'dflash');
    expect(dflash.mtp_depth).toBeUndefined();
    expect(dflash.dflash_block_size).toBe(8);
    expect(dflash.draft_id).toBe('dflash-small');
    expect(planProblem(tunableModel, { ...dflash, dflash_block_size: 16 })).toBeNull();
    expect(planProblem(tunableModel, { ...dflash, dflash_block_size: 32 })).toBe('benchModelChanged');

    // Reject mode-specific options when switched back to decode.
    const back = switchMode(tunableModel, dflash, 'decode');
    expect(back.mtp_depth).toBeUndefined();
    expect(back.dflash_block_size).toBeUndefined();
    expect(planProblem(tunableModel, { ...back, mtp_depth: 3 })).toBe('benchModelChanged');
    expect(planProblem(tunableModel, { ...back, dflash_block_size: 8 })).toBe('benchModelChanged');
  });

  it('prefers block size 16 for Muse-Glimmer DFlash2 when available', () => {
    const muse: BenchModel = {
      ...tunableModel,
      architecture: 'muse_glimmer',
      kv_cache_dtype: 'bf16',
      kv_cache_dtypes: ['bf16'],
    };
    const start = initialPlan(muse);
    expect(start.kv_cache_dtype).toBeUndefined();
    const dflash = switchMode(muse, start, 'dflash');
    expect(dflash.dflash_block_size).toBe(16);
  });

  it('reserves one output token for cold Prefill and resets hidden inputs', () => {
    const before = { ...plan, prompt_len: model.max_context - 1, batch_size: 8, decode_steps: 0 };
    const cold = switchMode(model, before, 'cold');
    expect(cold.batch_size).toBe(1);
    expect(planProblem(model, cold)).toBeNull();
    expect(planProblem(model, switchMode(model, cold, 'decode'))).toBe('benchOverContext');
    expect(planProblem(model, { ...cold, batch_size: 2 })).toBe('benchModelChanged');
  });

  it('enforces per-request and aggregate context limits including Decode', () => {
    expect(planProblem(model, { ...plan, prompt_len: 1048064, decode_steps: 512 })).toBeNull();
    expect(planProblem(model, { ...plan, prompt_len: 32768, batch_size: 32 })).toBe('benchOverBudget');
    expect(planProblem(model, { ...plan, prompt_len: 32768, batch_size: 16 })).toBeNull();
    for (const n of [1, 2.5, 513, NaN, Infinity]) {
      expect(planProblem(model, { ...plan, decode_steps: n })).toBe('benchBadSteps');
    }
  });

  it('rejects options no longer present in the server catalog', () => {
    const old = switchMode(model, plan, 'dflash');
    for (const changed of [
      { id: 'renamed' },
      { contexts: [4096] },
      { batches: [4] },
      { modes: [] },
      { drafts: [] },
    ]) {
      expect(planProblem({ ...model, ...changed }, old)).toBe('benchModelChanged');
    }
    expect(planProblem(model, { ...plan, draft_id: model.drafts[0] })).toBe('benchModelChanged');
  });
});

describe('benchmark stages', () => {
  it('maps every stage key to a localized label', () => {
    for (const key of Object.values(benchStageKey)) {
      expect(translate(key)).not.toBe(key);
    }
  });

  it('builds speculative and non-speculative step progressions', () => {
    expect(benchStage({ mode: 'mtp', status: 'waiting', stage: 'version' })).toBe('version');
    expect(benchSteps({ mode: 'mtp', status: 'running', stage: 'speculative' })).toEqual([
      { key: 'waiting_gpu', state: 'done' },
      { key: 'baseline', state: 'done' },
      { key: 'speculative', state: 'active' },
      { key: 'verifying', state: 'pending' },
    ]);
    expect(benchSteps({ mode: 'dflash', status: 'running', stage: 'verifying' })).toEqual([
      { key: 'waiting_gpu', state: 'done' },
      { key: 'baseline', state: 'done' },
      { key: 'speculative', state: 'done' },
      { key: 'verifying', state: 'active' },
    ]);
    expect(benchSteps({ mode: 'decode', status: 'running', stage: 'running' })).toEqual([
      { key: 'waiting_gpu', state: 'done' },
      { key: 'running', state: 'active' },
    ]);
    expect(benchStage({ mode: 'decode', status: 'cancelling', stage: 'running' })).toBe('cancelling');
    expect(
      benchSteps({ mode: 'mtp', status: 'cancelling', stage: 'baseline' }).every(
        (s) => s.state === 'pending',
      ),
    ).toBe(true);
  });
});
