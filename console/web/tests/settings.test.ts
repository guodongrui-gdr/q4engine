import { expect, it } from 'vitest';
import { isValidSetting, launchGroups, makePatch, settingsForLaunch } from '../src/components/Settings';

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
