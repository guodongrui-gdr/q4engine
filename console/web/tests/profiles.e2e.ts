import { expect } from '@playwright/test';
import { navigate, startQwen, test } from './fixture';

test('named presets persist independently of the next launch configuration', async ({ page, service }) => {
  await page.goto(service.origin + '/#/models');
  await page.locator('#password').fill(service.password);
  await page.locator('.login-panel .primary').click();
  const qwen = page.locator('[data-model="dry-run-qwen4"]');
  const edit = qwen.locator('button:not(.primary)');
  const batch = page.locator('#profile [name="max_batch_size"]');
  const name = page.locator('.launch-presets [name="preset_name"]');
  const presets = page.locator('.launch-presets [name="preset"]');
  await edit.click();
  for (const [label, value] of [
    ['throughput', '16'],
    ['interactive', '8'],
  ]) {
    await batch.fill(value);
    await name.fill(label);
    await page.locator('[data-action="preset-save"]').click();
    await expect(presets.locator(`option[value="${label}"]`)).toHaveCount(1);
  }
  await page.keyboard.press('Escape');
  await expect(page.locator('.profile-dialog')).toBeHidden();
  await edit.click();
  await expect(batch).toHaveValue('');
  await presets.selectOption('interactive');
  await page.locator('[data-action="preset-delete"]').click();
  await expect(presets.locator('option[value="interactive"]')).toHaveCount(1);
  await page.locator('[data-action="preset-confirm"]').click();
  await expect(presets.locator('option[value="interactive"]')).toHaveCount(0);
  await presets.selectOption('throughput');
  await page.locator('[data-action="preset-load"]').click();
  await expect(batch).toHaveValue('16');
  await page.locator('.profile-dialog .dialog-footer .primary').click();
  await expect(qwen).toContainText('16');

  await qwen.locator('.primary').click();
  await expect(page.locator('.launch-dialog [data-setting="max_batch_size"]')).toContainText('16');
  await page.locator('.launch-dialog .primary').click();
  await expect(page.locator('.process-strip .danger')).toBeEnabled({ timeout: 15_000 });
  await navigate(page, 'config');
  await expect(page.locator('[name="max_batch_size"]')).toHaveValue('16');
});

test('restoring a configuration change requires a new preview and explicit confirmation', async ({
  page,
  service,
}) => {
  await startQwen(page, service);
  await navigate(page, 'config');
  const temperature = page.locator('[name="temperature"]');
  const original = await temperature.inputValue();
  const next = original === '0.34' ? '0.42' : '0.34';
  await temperature.fill(next);
  await page.locator('.settings-preview .primary').click();
  await page.locator('.config-preview-dialog .primary').click();
  await expect(page.locator('.notice.green')).toBeVisible();
  await page.locator('.config-history-button').click();
  await page.locator('.event-browser .event-row').filter({ hasText: 'temperature' }).first().click();
  const diff = page.locator('.event-details .change-list');
  await expect(diff).toContainText(original);
  await expect(diff).toContainText(next);
  await page.locator('.event-details .event-restore').click();
  const preview = page.locator('.config-preview-dialog');
  await expect(preview).toContainText(original);
  async function currentTemperature() {
    const config = await page.request.get(service.origin + '/api/config');
    expect(config.ok()).toBe(true);
    return (await config.json()).settings.temperature;
  }
  expect(await currentTemperature()).toBe(Number(next));
  await preview.locator('.primary').click();
  await expect(page.locator('.event-details .notice.green')).toBeVisible();
  expect(await currentTemperature()).toBe(Number(original));
  await page.keyboard.press('Escape');
  await expect(page.locator('.event-details')).toBeHidden();
  await page.keyboard.press('Escape');
  await expect(page.locator('.event-browser')).toBeHidden();
  await expect(temperature).toHaveValue(original);
});
