import { expect, it } from 'vitest';
import {
  configGroups,
  fieldApplyMode,
  isValidSetting,
  kvCacheDtypes,
  launchGroups,
  makePatch,
  settingsForLaunch,
} from '../src/components/Settings';
import { modelLabel } from '../src/format';
import type { ArchCapabilities } from '../src/types';

it('sends only changed, supported settings and preserves scalar types', () => {
  const base = { temperature: 0.8, top_p: 1, enable_cuda_graphs: true, cors_origin: 'local', unknown: 3 };
  const draft = {
    temperature: '0.80',
    top_p: '.95',
    enable_cuda_graphs: false,
    cors_origin: '',
    unknown: 9,
    max_batch_size: 8,
  };
  expect(makePatch(draft, base)).toEqual({ top_p: 0.95, enable_cuda_graphs: false, cors_origin: '' });
});

it('does not apply a cleared numeric field as zero when search hides the input', () => {
  const patch = makePatch({ temperature: '' }, { temperature: 0 });
  expect(patch.temperature).toBe('');
  expect(isValidSetting('temperature', patch.temperature, 'qwen4_moe')).toBe(false);
  expect(isValidSetting('temperature', 0, 'qwen4_moe')).toBe(true);
  expect(isValidSetting('top_p', 0, 'qwen4_moe')).toBe(false);
  expect(isValidSetting('max_batch_size', 33, 'hy_v4_flash')).toBe(false);
  expect(isValidSetting('dflash_block_size', 16, 'muse_glimmer')).toBe(true);
});

const qwen = launchGroups({ architecture: 'qwen4_moe', dry_run: false });

it('omits defaults for the next launch and preserves explicit zero and false', () => {
  expect(
    settingsForLaunch(
      { max_batch_size: '', prewarm_graphs: false, mtp_depth: '0', kv_cache_dtype: 'nvfp4' },
      qwen,
    ),
  ).toEqual({ prewarm_graphs: false, mtp_depth: 0, kv_cache_dtype: 'nvfp4' });
});

it('preserves saved launch options when one field is edited and clears the entire profile on reset', () => {
  const saved = {
    max_batch_size: 8,
    max_prefill_chunk: 4096,
    max_prefill_chunk_with_decode: 0,
    decode_recent_grace_steps: 0,
    decode_steps_per_prefill_chunk: 4,
    short_prefill_fast_tokens: 32,
    prefix_coalesce_min_tokens: 4096,
    kv_admission_watermark: 0.75,
    max_connections: 256,
    log_format: 'json',
    enable_mixed_batch: false,
    prewarm_graphs: true,
    shutdown_timeout_ms: 0,
  };
  expect(settingsForLaunch({ ...saved, max_batch_size: '12' }, qwen)).toEqual({
    ...saved,
    max_batch_size: 12,
  });
  const typed = settingsForLaunch(
    { max_prefill_chunk: '1024', kv_admission_watermark: '0.875', max_connections: '64', log_format: 'text' },
    qwen,
  );
  expect(typed).toEqual({
    max_prefill_chunk: 1024,
    kv_admission_watermark: 0.875,
    max_connections: 64,
    log_format: 'text',
  });
  expect(settingsForLaunch({ ...typed, log_format: '', max_connections: '' }, qwen)).toEqual({
    max_prefill_chunk: 1024,
    kv_admission_watermark: 0.875,
  });
  expect(settingsForLaunch({}, qwen)).toEqual({});
});

it('only exposes startup fields supported by the architecture and launch mode', () => {
  expect(qwen.batchingSettings).toContain('prefix_coalesce_min_tokens');
  expect(qwen.main).toContain('dflash_model');
  const hy = launchGroups({ architecture: 'hy_v4_flash', dry_run: false });
  const muse = launchGroups({ architecture: 'muse_glimmer', dry_run: false });
  expect(hy.main).not.toContain('dflash_model');
  expect(muse.main).toContain('dflash_model');
  expect(launchGroups({ architecture: 'qwen4_moe', dry_run: true }).main).not.toContain('dflash_model');
  for (const sections of [hy, muse]) {
    expect(sections.batchingSettings).not.toContain('prefix_coalesce_min_tokens');
    expect(
      settingsForLaunch(
        { temperature: 1, max_connections: 32, prefix_coalesce_min_tokens: 64, mtp_depth: 2 },
        sections,
      ),
    ).toEqual({ max_connections: 32 });
  }
});

it('checks connection, token, watermark and scheduling limits', () => {
  for (const [name, min, max] of [
    ['max_connections', 1, Number.MAX_SAFE_INTEGER],
    ['max_prefill_chunk', 1, 8192],
    ['max_prefill_chunk_with_decode', 0, 8192],
    ['short_prefill_fast_tokens', 0, 8192],
    ['decode_recent_grace_steps', 0, 1024],
    ['decode_steps_per_prefill_chunk', 0, 1024],
    ['prefix_coalesce_min_tokens', 0, 1048576],
    ['kv_admission_watermark', 0, 1],
  ] as const) {
    expect(isValidSetting(name, min, 'qwen4_moe')).toBe(true);
    expect(isValidSetting(name, max, 'qwen4_moe')).toBe(true);
    expect(isValidSetting(name, min - 1, 'qwen4_moe')).toBe(false);
    expect(isValidSetting(name, max + 1, 'qwen4_moe')).toBe(false);
  }
  expect(isValidSetting('max_connections', 1.5, 'qwen4_moe')).toBe(false);
  expect(isValidSetting('kv_admission_watermark', 0.5, 'qwen4_moe')).toBe(true);
});

it('supports gpt_oss labels, bf16-only kv cache, batch limits and excludes unsupported controls', () => {
  for (const tag of ['gpt_oss', 'gpt-oss', 'gptoss', 'GptOssForCausalLM', 'dry-run-gptoss']) {
    expect(modelLabel(tag)).toBe('GPT-OSS');
  }

  expect(kvCacheDtypes('gpt_oss')).toEqual(['bf16']);
  expect(isValidSetting('kv_cache_dtype', 'bf16', 'gpt_oss')).toBe(true);
  expect(isValidSetting('kv_cache_dtype', 'nvfp4', 'gpt_oss')).toBe(false);
  expect(isValidSetting('kv_cache_dtype', 'fp8', 'gpt_oss')).toBe(false);
  expect(isValidSetting('max_batch_size', 64, 'gpt_oss')).toBe(true);
  expect(isValidSetting('max_batch_size', 65, 'gpt_oss')).toBe(false);
  expect(isValidSetting('max_kv_pages', 4096, 'gpt_oss')).toBe(true);

  const gptossLaunch = launchGroups({ architecture: 'gpt_oss', dry_run: false });
  expect(gptossLaunch.main).toEqual([
    'max_batch_size',
    'kv_cache_dtype',
    'max_kv_pages',
    'gpu_memory_utilization',
  ]);
  expect(gptossLaunch.main).not.toContain('dflash_model');
  expect(gptossLaunch.main).not.toContain('dflash_block_size');
  expect(gptossLaunch.main).not.toContain('mtp_depth');
  expect(gptossLaunch.main).not.toContain('max_resident_states');
  expect(gptossLaunch.batchingSettings).not.toContain('prefix_coalesce_min_tokens');
  expect(
    settingsForLaunch(
      {
        max_batch_size: '64',
        kv_cache_dtype: 'bf16',
        max_kv_pages: '4096',
        mtp_depth: 2,
        dflash_block_size: 8,
        dflash_model: 'draft',
        max_resident_states: 64,
        prefix_coalesce_min_tokens: 1024,
      },
      gptossLaunch,
    ),
  ).toEqual({
    max_batch_size: 64,
    kv_cache_dtype: 'bf16',
    max_kv_pages: 4096,
  });

  const sections = Object.fromEntries(configGroups('gpt_oss'));
  expect(sections).not.toHaveProperty('speculative');
  expect(sections.vramSettings).toEqual([
    'max_batch_size',
    'max_kv_pages',
    'kv_cache_dtype',
    'kv_admission_watermark',
    'scratch_bytes',
    'enable_cuda_graphs',
  ]);
  expect(sections.batchingSettings).not.toContain('enable_lpm_admission');
  expect(sections.batchingSettings).not.toContain('prefix_coalesce_min_tokens');
  expect(sections.batchingSettings).toContain('enable_mixed_batch');
  expect(sections.batchingSettings).toContain('short_prefill_first');
  expect(sections.batchingSettings).toContain('prewarm_small_graphs');
  expect(sections.samplingSettings).toEqual(['temperature', 'top_p', 'top_k']);
  expect(sections.connectionSettings).toEqual([
    'log_format',
    'cors_origin',
    'max_body_bytes',
    'read_timeout_ms',
    'write_timeout_ms',
    'shutdown_timeout_ms',
  ]);
});

it('reports runtime apply modes matching engine reload behavior', () => {
  for (const key of [
    'temperature',
    'top_p',
    'top_k',
    'kv_admission_watermark',
    'log_format',
    'cors_origin',
    'max_body_bytes',
    'read_timeout_ms',
    'write_timeout_ms',
    'shutdown_timeout_ms',
  ]) {
    expect(fieldApplyMode(key)).toBe('online');
  }
  for (const key of [
    'enable_mixed_batch',
    'max_prefill_chunk',
    'max_prefill_chunk_with_decode',
    'decode_steps_per_prefill_chunk',
    'decode_recent_grace_steps',
    'short_prefill_fast_tokens',
    'short_prefill_first',
    'prewarm_small_graphs',
    'enable_lpm_admission',
    'prefix_coalesce_min_tokens',
    'enable_tree_mtp',
    'enable_mixed_mtp',
    'enable_tool_spec',
  ]) {
    expect(fieldApplyMode(key)).toBe('drain');
  }
  for (const key of [
    'max_batch_size',
    'max_kv_pages',
    'max_resident_states',
    'kv_cache_dtype',
    'scratch_bytes',
    'enable_cuda_graphs',
    'dflash_block_size',
    'speculation_enabled',
  ]) {
    expect(fieldApplyMode(key)).toBe('rebuild');
  }
  for (const key of [
    'gpu_memory_utilization',
    'mtp_depth',
    'dflash_model',
    'prewarm_graphs',
    'max_connections',
  ]) {
    expect(fieldApplyMode(key)).toBeUndefined();
  }
});

it('drives kvCacheDtypes, validation limits, configGroups and launchGroups from capabilities', () => {
  const cap: ArchCapabilities = {
    kv_cache_dtypes: ['fp8', 'nvfp4'],
    default_kv_cache_dtype: 'fp8',
    max_batch_size: 24,
    uses_resident_states: true,
    supports_mtp: false,
    supports_external_draft: true,
    supports_dflash_block_size: true,
    max_dflash_block_size: 12,
    reasoning_efforts: ['low', 'high'],
  };
  expect(kvCacheDtypes('unknown', cap)).toEqual(['fp8', 'nvfp4']);
  expect(isValidSetting('kv_cache_dtype', 'fp8', 'unknown', cap)).toBe(true);
  expect(isValidSetting('kv_cache_dtype', 'bf16', 'unknown', cap)).toBe(false);
  expect(isValidSetting('max_batch_size', 24, 'unknown', cap)).toBe(true);
  expect(isValidSetting('max_batch_size', 25, 'unknown', cap)).toBe(false);
  expect(isValidSetting('dflash_block_size', 12, 'unknown', cap)).toBe(true);
  expect(isValidSetting('dflash_block_size', 13, 'unknown', cap)).toBe(false);

  const sections = Object.fromEntries(configGroups('unknown', cap));
  expect(sections.vramSettings).toContain('max_resident_states');
  expect(sections.batchingSettings).toContain('enable_lpm_admission');
  expect(sections.speculative).toEqual(['speculation_enabled', 'dflash_block_size']);

  const launch = launchGroups({ architecture: 'unknown', dry_run: false, capabilities: cap });
  expect(launch.main).toEqual([
    'max_batch_size',
    'kv_cache_dtype',
    'max_kv_pages',
    'gpu_memory_utilization',
    'max_resident_states',
    'dflash_model',
    'dflash_block_size',
  ]);
  expect(launch.batchingSettings).toContain('prefix_coalesce_min_tokens');
});
