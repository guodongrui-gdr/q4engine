import { expect } from '@playwright/test';
import { test } from './fixture';

test('linked chart cursors, grouped operations and latency selection', async ({ page, service }) => {
  // Fixed samples make the hovered values deterministic, even across live refreshes.
  const end = Date.now();
  const start = end - 60_000;
  const points = [0, 1, 2].map((n) => ({
    ts: start + n * 30_000,
    model_id: 'test',
    run_id: 'run',
    metrics: {},
    gpu: null,
    rates: { decode_tps: 41 + n, prefill_tps: 80, ttft_ms: 36 + n, tpot_ms: 6 },
  }));
  const items = ['start', 'restart'].map((mode, index) => ({
    id: mode,
    mode,
    model_id: 'test',
    ts: start + 1000 + index,
    kind: 'model',
    result: 'applied',
    changes: {},
  }));
  await page.route('**/api/history?*', (route) => route.fulfill({ json: { source: 'sqlite', points } }));
  await page.route('**/api/operations?*', (route) => route.fulfill({ json: { items, total: 2 } }));
  await page.goto(service.origin + '/#/monitor?start_ms=' + start + '&end_ms=' + end + '&model_id=test');
  await page.locator('#password').fill(service.password);
  await page.locator('.login-panel .primary').click();

  const speed = page.locator('.plot-canvas').first();
  const latency = page.locator('.plot-canvas').nth(1);
  // The axes render before the samples. Wait for the Prefill scale and the
  // summary above the charts so a late layout change cannot move the cursor.
  await expect(speed.locator('svg text').filter({ hasText: /^80$/ })).toBeVisible();
  await expect(page.locator('.request-statistics .stat-summary')).toBeVisible();
  await page.locator('.plot-event.multiple button').first().click();
  await expect(page.locator('.event-details select option')).toHaveCount(2);
  await page.keyboard.press('Escape');
  await speed.evaluate((chart) => chart.scrollIntoView({ block: 'center' }));
  await speed.hover();
  await expect(speed).toContainText('42 tok/s');
  await expect(latency).toContainText('37 ms');
  await page.mouse.move(0, 0);
  await expect(latency).not.toContainText('37 ms');

  const legend = page.locator('.chart-labels .legend-toggle').first();
  await expect(legend).toHaveAttribute('aria-pressed', 'true');
  await legend.click();
  await expect(legend).toHaveAttribute('aria-pressed', 'false');
  await legend.click();
  await expect(legend).toHaveAttribute('aria-pressed', 'true');

  await latency.scrollIntoViewIfNeeded();
  const box = (await latency.boundingBox())!;
  const dragSelection = async () => {
    await page.mouse.move(box.x + 90, box.y + 100);
    await page.mouse.down();
    await page.mouse.move(box.x + 200, box.y + 100);
    await page.mouse.up();
  };
  await dragSelection();
  const bar = page.locator('.plot-selection-bar');
  await expect(bar).toBeVisible();
  await expect(bar.locator('button.primary')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(bar).toBeHidden();

  await dragSelection();
  await expect(bar).toBeVisible();
  await bar.locator('a[href^="#/requests"]').click();
  await expect(page.locator('select.trace-mode')).toHaveValue('end');
  const args = new URLSearchParams(page.url().split('?')[1]);
  expect(args.get('model_id')).toBe('test');
  expect(Number(args.get('start_ms'))).toBeGreaterThan(start);
  expect(Number(args.get('end_ms'))).toBeLessThan(end);
});
