import { expect } from '@playwright/test';
import type { BenchData, BenchJob } from '../src/benchmark';
import { test } from './fixture';

function completed(id: string, started: number, throughput: number): BenchJob {
  return {
    id,
    model_id: 'test-qwen',
    architecture: 'qwen4_moe',
    kv_cache_dtype: 'nvfp4',
    binary_sha256: 'a'.repeat(64),
    mode: 'decode',
    batch_size: 4,
    prompt_len: 4096,
    decode_steps: 48,
    draft_id: null,
    started_at_ms: started,
    ended_at_ms: started + 10_000,
    status: 'completed',
    error: null,
    version: 'test-build',
    gpu: 'Test GPU',
    driver: 'test-driver',
    metrics: { decode_tps: throughput },
  };
}

test('benchmark setup, confirmed start and cancel, comparisons and export', async ({ page, service }) => {
  // The fixture starts Console without a benchmark executable. Intercept the entire
  // benchmark API before opening the page, including any future polling requests.
  const now = Date.now();
  const current = completed('a'.repeat(32), now - 30_000, 125);
  const baseline = completed('b'.repeat(32), now - 60_000, 100);
  const activeId = 'c'.repeat(32);
  const data: BenchData = { enabled: false, blocked: 'disabled', models: [], active: null, history: [] };
  const writes: unknown[] = [];
  await page.route(service.origin + '/api/models/action', (route) => {
    writes.push(route.request().postDataJSON());
    return route.abort();
  });
  await page.route(
    (url) => url.origin === service.origin && url.pathname.startsWith('/api/benchmarks'),
    async (route) => {
      const req = route.request();
      const url = new URL(req.url());
      if (req.method() === 'GET' && url.pathname === '/api/benchmarks') return route.fulfill({ json: data });
      if (req.method() === 'POST') {
        writes.push(req.postDataJSON());
        if (url.pathname === '/api/benchmarks/start') {
          data.active = {
            ...current,
            id: activeId,
            started_at_ms: Date.now(),
            ended_at_ms: null,
            status: 'running',
            metrics: {},
          };
          return route.fulfill({ json: data.active });
        }
        if (url.pathname === '/api/benchmarks/cancel' && data.active) {
          const cancelled = { ...data.active, status: 'cancelled' as const, ended_at_ms: Date.now() };
          data.active = null;
          data.history.unshift(cancelled);
          return route.fulfill({ json: cancelled });
        }
      }
      return route.abort();
    },
  );
  await page.goto(service.origin + '/#/benchmark');
  await page.locator('#password').fill(service.password);
  await page.locator('.login-panel .primary').click();
  await expect(page.locator('.bench-setup')).toContainText('--bench-bin');
  await expect(page.locator('#benchmark .primary:enabled')).toHaveCount(0);

  data.enabled = true;
  data.blocked = 'engine_running';
  data.models.push({
    id: current.model_id,
    architecture: current.architecture,
    kv_cache_dtype: 'nvfp4',
    max_context: 65536,
    max_total_tokens: 131072,
    contexts: [4096, 32768],
    batches: [1, 4, 16],
    modes: ['decode', 'cold', 'mtp', 'dflash'],
    drafts: ['test-draft'],
  });
  data.history = [current, baseline];
  await page.reload();
  await page.locator('.bench-result-run').selectOption(current.id);
  await page.locator('.bench-result-baseline').selectOption(baseline.id);
  await expect(page.locator('.bench-result-delta').first()).toContainText(/25(\.0+)?%/);
  await expect(page.locator('#benchmark .primary')).toBeDisabled();
  await expect(page.locator('.page-benchmark .notice a[href="#/models"]')).toBeVisible();
  // Chromium handles native downloads outside Playwright's page routes.
  for (const format of ['json', 'csv', 'md']) {
    const link = page.locator('.bench-export-' + format);
    await expect(link).toHaveAttribute('href', `/api/benchmarks/${current.id}/export?format=${format}`);
    await expect(link).toHaveAttribute('download');
  }

  data.blocked = null;
  await page.reload();
  const form = page.locator('#benchmark');
  const submit = form.locator('.primary');
  await form.locator('select[name="model_id"]').selectOption(current.model_id);
  await form.locator('[data-mode="cold"]').click();
  await expect(form.locator('[name="batch_size"]')).toHaveCount(0);
  await form.locator('[data-mode="dflash"]').click();
  await expect(form.locator('[name="draft_id"]')).toHaveValue('test-draft');
  await form.locator('[data-mode="decode"]').click();
  await form.locator('[name="batch_size"]').selectOption('4');
  await form.locator('[name="prompt_len"]').selectOption('32768');
  await expect(form.getByRole('alert')).toBeVisible();
  await expect(submit).toBeDisabled();
  await form.locator('[name="prompt_len"]').selectOption('4096');
  await form.locator('[name="decode_steps"]').fill('48');
  await submit.click();
  await expect(page.locator('dialog')).toContainText(current.model_id);
  await page.keyboard.press('Escape');
  await expect(page.locator('dialog')).toHaveCount(0);
  expect(writes).toEqual([]);

  await submit.click();
  await page.locator('dialog .primary').click();
  const cancel = page.locator('.bench-active button.danger');
  await expect(cancel).toBeEnabled();
  expect(writes).toEqual([
    { model_id: current.model_id, mode: 'decode', batch_size: 4, prompt_len: 4096, decode_steps: 48 },
  ]);
  await cancel.click();
  await expect(page.locator('dialog .danger')).toBeEnabled();
  expect(writes).toHaveLength(1);
  await page.locator('dialog .danger').click();
  await expect(cancel).toHaveCount(0);
  expect(writes.slice(1)).toEqual([{ id: activeId }]);
  await page.setViewportSize({ width: 375, height: 812 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
});
