import { expect, type Page } from '@playwright/test';
import { navigate, startQwen, test } from './fixture';

async function completeRequest(page: Page, origin: string) {
  const response = await page.request.post(origin + '/api/chat', {
    headers: { Origin: origin },
    data: { max_tokens: 64, messages: [{ role: 'user', content: 'Check cache statistics.' }] },
  });
  expect(response.ok()).toBe(true);
  expect(await response.text()).toContain('[DONE]');
}

test('freeze live requests, resume updates and read mobile latency without horizontal scrolling', async ({
  page,
  service,
}) => {
  await startQwen(page, service);
  await navigate(page, 'requests');
  const density = page.locator('.topbar .toggle-density');
  await density.click();
  await expect(page.locator('.shell')).toHaveClass(/\bdense\b/);
  await page.locator('.topbar .toggle-fullscreen').click();
  await expect(page.locator('.shell')).toHaveClass(/\bfullscreen\b/);
  await page.keyboard.press('Escape');
  await expect(page.locator('.shell')).not.toHaveClass(/\bfullscreen\b/);
  await expect(page.locator('.shell')).toHaveClass(/\bdense\b/);
  await density.click();
  await expect(page.locator('.shell')).not.toHaveClass(/\bdense\b/);

  const rows = page.locator('.trace-table tbody tr');
  await expect(page.locator('select.trace-mode')).toHaveValue('overlap');
  await completeRequest(page, service.origin);
  await expect(rows.locator('.trace-phase .badge.green')).toHaveCount(1);

  const pause = page.locator('button.trace-pause');
  await pause.click();
  await expect(pause).toHaveAttribute('aria-pressed', 'true');
  await completeRequest(page, service.origin);
  await expect(page.locator('.trace-paused')).toContainText(/新增 1 条|filtering: 1\./);
  await expect(rows).toHaveCount(1);
  await pause.click();
  await expect(rows.locator('.trace-phase .badge.green')).toHaveCount(2);

  await page.setViewportSize({ width: 375, height: 812 });
  const first = rows.first();
  await first.scrollIntoViewIfNeeded();
  for (const field of ['ttft', 'tpot', 'rate']) {
    await expect(first.locator('.trace-' + field)).toBeInViewport({ ratio: 0.99 });
  }
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
  await first.locator('.trace-id').click();
  await expect(page.locator('.trace-drawer')).toContainText('dry-run-qwen4');
});

test('historical metrics, request filters and cache safeguards survive a model switch', async ({
  page,
  service,
}) => {
  await startQwen(page, service);
  await completeRequest(page, service.origin);
  await expect
    .poll(async () => {
      const reply = await page.request.get(service.origin + '/api/requests?phase=completed');
      return (await reply.json()).total;
    })
    .toBe(1);
  await page.locator('[data-model="dry-run-muse"] .primary').click();
  await page.locator('dialog .danger').click();
  await expect(page.locator('.engine-link')).toContainText('dry-run-muse', { timeout: 15_000 });

  await page.goto(service.origin + '/#/overview?model_id=dry-run-qwen4');
  await expect(page.locator('.perf-metrics[data-mode="history"]')).toBeVisible();
  await expect(page.locator('.board-panel')).toContainText('dry-run-qwen4');
  await expect(page.locator('.board-panel')).not.toContainText('dry-run-muse');
  await page.locator('.cache-usage a[href*="model_id=dry-run-qwen4"]').click();
  const live = page.locator('.page-cache [data-live-cache]');
  await expect(live).toBeVisible();
  await expect(page.locator('.page-cache button.danger')).toHaveCount(0);
  await live.click();
  await page.locator('.page-cache button.danger').click();
  const snapshot = await (await page.request.get(service.origin + '/api/snapshot')).json();
  const confirm = page.locator('dialog');
  await expect(confirm).toContainText('dry-run-muse');
  await expect(confirm).toContainText(snapshot.run_id);
  await expect(confirm).toContainText(/等待准入|Admission queue/);
  await expect(confirm).toContainText(/等待 Prefill|Prefill queue/);
  await page.keyboard.press('Escape');

  await page.goto(service.origin + '/#/monitor?model_id=dry-run-qwen4');
  await expect(page.locator('.chart-panel a[href*="time_mode=end"]').first()).toBeVisible();
  await expect(page.locator('.chart-panel a[href*="time_mode=overlap"]').first()).toBeVisible();
  const stats = page.locator('.request-statistics');
  await expect(stats.locator('table').getByText('P95', { exact: true }).first()).toBeVisible();
  await stats.locator('a[href*="time_mode=end"][href*="sort=ttft_ms"]').first().click();
  const mode = page.locator('select.trace-mode');
  await expect(mode).toHaveValue('end');
  await expect(page.locator('.trace-table tbody')).toContainText('dry-run-qwen4');
  await expect(page).toHaveURL(/model_id=dry-run-qwen4/);
  const request = page.waitForRequest((r) => {
    const url = new URL(r.url());
    return url.pathname === '/api/requests' && url.searchParams.get('time_mode') === 'start';
  });
  await mode.selectOption('start');
  expect(new URL((await request).url()).searchParams.get('model_id')).toBe('dry-run-qwen4');
  await expect(page).toHaveURL(/time_mode=start/);

  // This fixture does not configure a benchmark executable or expose a GPU.
  await navigate(page, 'benchmark');
  await expect(page.locator('.bench-setup')).toContainText('--bench-bin');
  await expect(page.locator('#benchmark .primary:enabled')).toHaveCount(0);
});
