import { expect, it } from 'vitest';
import { serviceState, statusTone } from '../src/format';
import { translate } from '../src/i18n';
import { launchRows, staleLaunch, type LaunchPreview } from '../src/launch';
import type { Snapshot } from '../src/types';

const instance = { pid: 123, run_id: 'run-a', revision: 0 };
const preview: LaunchPreview = {
  ...instance,
  confirmation: 'ticket',
  model_id: 'dry-run-qwen4',
  architecture: 'qwen4_moe',
  dry_run: true,
  current: { cors_origin: '', temperature: 1, enable_mixed_batch: false, top_k: 0 },
  next: { cors_origin: '', temperature: 0, enable_mixed_batch: false, top_k: 0 },
  current_overrides: ['temperature', 'top_k'],
  overrides: ['temperature'],
  automatic: [],
};

it('lists dropped overrides before value changes and preserves zero, false and empty strings', () => {
  const [dropped, changed, ...same] = launchRows(preview);
  expect(dropped).toMatchObject({
    key: 'top_k',
    before: 0,
    after: 0,
    dropped: true,
    changed: true,
    override: false,
  });
  expect(changed).toMatchObject({
    key: 'temperature',
    before: 1,
    after: 0,
    dropped: false,
    changed: true,
    override: true,
  });
  expect(same).toHaveLength(2);
  expect(same.find((r) => r.key === 'cors_origin')).toMatchObject({ before: '', after: '', changed: false });
  expect(same.find((r) => r.key === 'enable_mixed_batch')).toMatchObject({
    before: false,
    after: false,
    changed: false,
  });
});

it('keeps unknown launch defaults and automatic sizing distinct from measured values', () => {
  const rows = launchRows({
    ...preview,
    current: { max_batch_size: 16 },
    next: { gpu_memory_utilization: 0.8 },
    current_overrides: [],
    overrides: [],
    automatic: ['max_kv_pages'],
  });
  const byKey = Object.fromEntries(rows.map((r) => [r.key, r]));
  expect(byKey.max_batch_size.after).toBeUndefined();
  expect(byKey.gpu_memory_utilization.before).toBeUndefined();
  expect(byKey.max_kv_pages.automatic).toBe(true);
  expect(byKey.max_kv_pages.after).toBeUndefined();
  expect(rows.some((r) => r.changed)).toBe(false);
});

it('can preview a launch without a running configuration', () => {
  const rows = launchRows({ ...preview, current: null, current_overrides: [] });
  expect(rows).toHaveLength(4);
  expect(rows.every((r) => r.before === undefined && !r.changed)).toBe(true);
});

it('invalidates a confirmation when the process, run or configuration changes', () => {
  expect(staleLaunch(preview, instance)).toBe(false);
  expect(staleLaunch(preview, { ...instance, pid: 124 })).toBe(true);
  expect(staleLaunch(preview, { ...instance, run_id: 'run-b' })).toBe(true);
  expect(staleLaunch(preview, { ...instance, revision: 1 })).toBe(true);
  expect(staleLaunch(preview, { ...instance, revision: null })).toBe(true);
  const unavailable = { ...preview, run_id: null, revision: null };
  expect(staleLaunch(unavailable, instance)).toBe(false);
  expect(staleLaunch(unavailable, { ...instance, pid: null })).toBe(true);
  expect(staleLaunch({ ...unavailable, pid: null }, instance)).toBe(true);
});

it('reports benchmarking phase status and exposes localized log labels', () => {
  const snap = {
    phase: 'benchmarking',
    ready: false,
    online: false,
    process: { state: 'stopped' },
  } as Snapshot;
  expect(serviceState(snap)).toBe('benchmarking');
  expect(statusTone(snap)).toBe('amber');
  expect(translate('benchmarking')).not.toBe('benchmarking');
  expect(translate('engineLog')).not.toBe('engineLog');
  expect(translate('engineLogDisabled')).not.toBe('engineLogDisabled');
});
