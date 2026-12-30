import { describe, expect, it } from 'vitest';
import { eligibleForRestore, formatEventTitle, operationWindow, type Operation } from '../src/events';
import { parseFilter } from '../src/history';
import { text, type Translate } from '../src/i18n';
import type { Config, Settings } from '../src/types';

const current: Config = {
  model_id: 'Qwen4 + MTP',
  run_id: 'run-1',
  architecture: 'qwen4_moe',
  revision: 4,
  settings: { temperature: 0, speculation_enabled: false, top_k: 10 },
  persistent: true,
  dry_run: true,
  estimated_vram_bytes: 0,
  speculation_available: true,
};

const change: Operation = {
  id: 'change-1',
  ts: 900_000,
  kind: 'config',
  mode: 'online',
  result: 'applied',
  model_id: current.model_id,
  run_id: current.run_id,
  target_model_id: null,
  previous_revision: 1,
  revision: 2,
  restorable: true,
  changes: {
    temperature: { old: 0.6, new: 0 },
    speculation_enabled: { old: true, new: false },
  },
};

describe('configuration history', () => {
  it('can preview a confirmed change after unrelated settings changed', () => {
    expect(eligibleForRestore(change, current)).toBe(true);
    expect(eligibleForRestore({ ...change, result: 'verified' }, current)).toBe(true);
  });

  it('requires the original model and a known matching run', () => {
    expect(eligibleForRestore(change, undefined)).toBe(false);
    expect(eligibleForRestore(change, { ...current, run_id: 'run-2' })).toBe(false);
    expect(eligibleForRestore(change, { ...current, model_id: 'Muse' })).toBe(false);
    expect(eligibleForRestore({ ...change, model_id: '' }, { ...current, model_id: '' })).toBe(false);
    expect(eligibleForRestore({ ...change, run_id: null }, { ...current, run_id: null })).toBe(false);
  });

  it('rejects non-config, incomplete or ineligible changes', () => {
    expect(eligibleForRestore({ ...change, kind: 'cache' }, current)).toBe(false);
    expect(eligibleForRestore({ ...change, restorable: false }, current)).toBe(false);
    expect(eligibleForRestore({ ...change, changes: {} }, current)).toBe(false);
    for (const result of ['unconfirmed', 'conflict', 'unchanged', 'failed', 'restart_required']) {
      expect(eligibleForRestore({ ...change, result }, current)).toBe(false);
    }
  });

  it('requires every changed setting to retain the recorded value and type', () => {
    const mismatches: Settings[] = [
      { temperature: 0 },
      { ...current.settings, temperature: '0' },
      { ...current.settings, speculation_enabled: true },
    ];
    for (const settings of mismatches) {
      expect(eligibleForRestore(change, { ...current, settings })).toBe(false);
    }
  });
});

describe('monitoring around an event', () => {
  it('opens five minutes on either side with the original model and run', () => {
    const url = operationWindow(change);
    expect(url).toMatch(/^#\/monitor\?/);
    expect(parseFilter(url)).toMatchObject({
      period: 'custom',
      model_id: change.model_id,
      run_id: change.run_id,
      range: { start_ms: 600_000, end_ms: 1_200_000 },
    });
  });

  it('keeps both sides of a model transition visible', () => {
    for (const mode of ['start', 'stop', 'restart', 'switch', 'restore']) {
      const url = operationWindow({ ...change, kind: 'model', mode, target_model_id: 'Muse' });
      expect(parseFilter(url)).toMatchObject({ model_id: '', run_id: '', period: 'custom' });
    }
  });

  it('keeps a valid range for early events without a model or run', () => {
    const url = operationWindow({ ...change, kind: 'alert', ts: 10_000, model_id: null, run_id: null });
    expect(parseFilter(url)).toMatchObject({
      model_id: '',
      run_id: '',
      range: { start_ms: 1, end_ms: 310_000 },
    });
  });

  it('formats benchmark events in Chinese and English and excludes them from restore', () => {
    const zh: Translate = (key) => text[key][0];
    const en: Translate = (key) => text[key][1];
    const bench: Operation = {
      ...change,
      kind: 'benchmark',
      mode: 'dflash',
      result: 'applied',
      run_id: null,
      changes: {},
      restorable: false,
    };
    expect(eligibleForRestore(bench, current)).toBe(false);
    expect(formatEventTitle(bench, zh)).toBe('性能测试 · DFlash2 对比');
    expect(formatEventTitle(bench, en)).toBe('Benchmark · Compare DFlash2');
    expect(formatEventTitle({ kind: 'benchmark', mode: 'decode' }, en)).toBe(
      'Benchmark · Single & concurrent',
    );
    expect(formatEventTitle({ kind: 'benchmark', mode: 'custom_mode' }, en)).toBe('Benchmark · custom_mode');
    expect(formatEventTitle({ kind: 'benchmark', mode: '' }, en)).toBe('Benchmark');
    expect(parseFilter(operationWindow(bench))).toMatchObject({
      model_id: bench.model_id,
      run_id: '',
      range: { start_ms: 600_000, end_ms: 1_200_000 },
    });
  });
});
