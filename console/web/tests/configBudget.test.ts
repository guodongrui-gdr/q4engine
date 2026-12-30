import { expect, it } from 'vitest';
import { allocationGroups } from '../src/components/ConfigBudget';
import { displayValue } from '../src/components/Settings';
import type { Config } from '../src/types';

const base: Config = {
  run_id: 'run',
  model_id: 'qwen4',
  architecture: 'qwen4_moe',
  dry_run: true,
  persistent: false,
  revision: 0,
  settings: {},
  speculation_available: true,
  estimated_vram_bytes: 55,
  budget: {
    total_vram_weights_bytes: 30,
    kv_cache_bytes: 10,
    resident_state_bytes: 9,
    scratch_arena_bytes: 2,
    ple_staging_device_bytes: 0,
    cuda_graph_overhead_bytes: 4,
    gdn_recurrent_state_bytes: 7,
    draft_bytes: 5,
    total_host_ram_bytes: 20,
  },
};

it('only stacks disjoint GPU allocations, preserving reported zeroes', () => {
  const { entries, complete } = allocationGroups(base);
  expect(complete).toBe(true);
  expect(entries.map((e) => e.value)).toEqual([30, 10, 9, 2, 0, 4]);
  expect(entries[2].title).toBe('configState');
  for (const architecture of ['hy_v4_flash', 'muse_glimmer', 'gpt_oss']) {
    expect(allocationGroups({ ...base, architecture }).entries[2].title).toBe('configSliding');
  }
});

it('does not infer missing or malformed memory allocations or stack an inconsistent total', () => {
  const legacy = allocationGroups({ ...base, budget: undefined });
  expect(legacy.complete).toBe(false);
  expect(legacy.entries.every((e) => e.value === null)).toBe(true);
  expect(allocationGroups({ ...base, estimated_vram_bytes: 50 }).complete).toBe(false);
  for (const bad of [false, -1, 0.2, NaN, undefined]) {
    const result = allocationGroups({ ...base, budget: { ...base.budget, ple_staging_device_bytes: bad } });
    expect(result.entries[4].value).toBeNull();
    expect(result.complete).toBe(false);
  }
});

it('shows byte units for settings diffs without changing other numeric labels', () => {
  expect(displayValue(256 * 2 ** 20, 'scratch_bytes')).toBe('256 MiB');
  expect(displayValue(2 ** 30, 'max_body_bytes')).toBe('1 GiB');
  expect(displayValue(16384, 'max_kv_pages')).toBe('16384');
  expect(displayValue(NaN, 'scratch_bytes')).toBe('—');
});
