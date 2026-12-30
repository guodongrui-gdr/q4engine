import { expect } from '@playwright/test';
import type { Prompt } from '../src/chat';
import { navigate, startQwen, test } from './fixture';

test.beforeEach(async ({ page, service }) => {
  await startQwen(page, service);
  await navigate(page, 'chat');
});

test('open the engine trace for an earlier reply without leaving the conversation', async ({
  page,
  service,
}) => {
  const prompt = page.locator('#chat [name="prompt"]');
  await page.locator('[name="max_tokens"]').fill('32');
  const ids: string[] = [];
  let run = '';
  for (const input of ['Original question', 'Follow-up question']) {
    await prompt.fill(input);
    const reply = page.waitForResponse(service.origin + '/api/chat');
    await page.locator('#chat .primary').click();
    const headers = (await reply).headers();
    expect(headers['x-q4-run-id']).toMatch(/^[a-f0-9]{32}$/);
    run ||= headers['x-q4-run-id'];
    expect(headers['x-q4-run-id']).toBe(run);
    expect(headers['x-q4-request-id']).toMatch(/^[1-9]\d*$/);
    ids.push(headers['x-q4-request-id']);
    await expect(page.locator('.chat-message .markdown')).toHaveCount(ids.length);
  }
  expect(ids[0]).not.toBe(ids[1]);
  await prompt.fill('Keep this draft');
  await page.locator('[data-reply="0"] .chat-trace').click();
  const drawer = page.locator('.trace-drawer');
  await expect(drawer.locator('h2')).toContainText('#' + ids[0]);
  await expect(drawer).toContainText('dry-run-qwen4', { timeout: 10_000 });
  await expect(drawer).toContainText(run);
  await expect(drawer).toContainText('TTFT');
  await expect(drawer).not.toContainText('Original question');
  await page.keyboard.press('Escape');
  await expect(prompt).toHaveValue('Keep this draft');
  await expect(page.locator('.chat-message .markdown')).toHaveCount(2);
});

test('compare two settings on one prompt and restore a version without resending', async ({
  page,
  service,
}) => {
  const snapshot = async () => (await page.request.get(service.origin + '/api/snapshot')).json();
  await expect.poll(async () => (await snapshot()).max_model_len).toBeGreaterThan(1234);
  const limit: number = (await snapshot()).max_model_len;
  const calls: { messages: Prompt[]; temperature: number }[] = [];
  await page.route(service.origin + '/api/chat', async (route) => {
    calls.push(route.request().postDataJSON());
    const content = calls.length === 1 ? 'First answer' : 'Second answer';
    const frames = [
      { choices: [{ delta: { content }, finish_reason: 'stop' }] },
      ...[1, 11, 34].map((completion_tokens, i) => ({
        choices: [],
        usage: { prompt_tokens: 1200, completion_tokens, decode_ms: 500 * i },
      })),
    ];
    await route.fulfill({
      contentType: 'text/event-stream',
      body: frames.map((event) => 'data: ' + JSON.stringify(event) + '\n\n').join('') + 'data: [DONE]\n\n',
    });
  });
  const prompt = page.locator('#chat [name="prompt"]');
  const temperature = page.locator('[name="temperature"]');
  await expect(page.locator('.chat-ab')).toBeDisabled();
  await prompt.fill('Test draft');
  await page.locator('.chat-templates').selectOption('math');
  const question = await prompt.inputValue();
  expect(question).toContain('Test draft');
  expect(question.length).toBeGreaterThan('Test draft'.length);
  await page.locator('.chat-options label.field textarea').fill('Temporary system message');
  await temperature.fill('0.2');
  await page.locator('.chat-ab').click();
  const setup = page.locator('.chat-ab-dialog');
  await setup.locator('[name="b_temperature"]').fill('0.8');
  expect(calls).toHaveLength(0);
  await setup.locator('.primary').click();
  const comparison = page.locator('dialog.reply-compare');
  const columns = comparison.locator('.reply-column');
  await expect(columns.nth(0).locator('.reply-body')).toContainText('First answer');
  await expect(columns.nth(1).locator('.reply-body')).toContainText('Second answer');
  expect(calls.map((call) => call.temperature)).toEqual([0.2, 0.8]);
  expect(calls[0].messages).toEqual([
    { role: 'system', content: 'Temporary system message' },
    { role: 'user', content: question },
  ]);
  expect(calls[1].messages).toEqual(calls[0].messages);
  await expect(columns.first().locator('.reply-setting.changed').first()).toBeVisible();
  await page.setViewportSize({ width: 375, height: 812 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
  await columns.nth(1).locator('.reply-restore').click();
  await expect(temperature).toHaveValue('0.8');
  await expect(comparison).toBeHidden();
  await expect(page.locator('.chat-context')).toContainText('1,234 / ' + limit.toLocaleString('en-US'));
  await expect(page.locator('.chat-remaining')).toContainText((limit - 1234).toLocaleString('en-US'));
  await expect(page.locator('.chat-rate-curve svg')).toBeVisible();
  await page.locator('.chat-compare').click();
  await columns.first().locator('.reply-restore').click();
  await expect(temperature).toHaveValue('0.2');
  expect(calls).toHaveLength(2);
  const saved = await page.evaluate(() => JSON.stringify([localStorage, sessionStorage]));
  expect(saved).not.toContain('Temporary system message');
  expect(saved).not.toContain('Test draft');
});

test('cancel before comparison B and distinguish context and capacity errors', async ({ page, service }) => {
  let release!: () => void;
  const waiting = new Promise<void>((resolve) => {
    release = resolve;
  });
  let calls = 0;
  await page.route(service.origin + '/api/chat', async (route) => {
    calls++;
    if (calls === 1) {
      await waiting;
      await route.abort();
      return;
    }
    const busy = calls === 2;
    await route.fulfill({
      status: busy ? 503 : 400,
      json: { detail: busy ? 'chat_busy' : 'chat_context', message: 'Private upstream detail' },
    });
  });
  await page.locator('#chat [name="prompt"]').fill('Cancel this comparison');
  await page.locator('.chat-ab').click();
  await page.locator('.chat-ab-dialog [name="b_temperature"]').fill('0.3');
  await page.locator('.chat-ab-dialog .primary').click();
  try {
    await expect.poll(() => calls).toBe(1);
    await page.locator('#chat .danger').click();
    await expect(page.locator('.chat-retry')).toBeEnabled();
    expect(calls).toBe(1);
  } finally {
    release();
  }
  const error = page.locator('.chat-message .notice.red');
  for (const reason of [/服务繁忙|Service busy/, /上下文上限|Context limit/]) {
    await page.locator('.chat-retry').click();
    await expect(error).toContainText(reason);
    await expect(error).not.toContainText('Private upstream detail');
  }
  expect(calls).toBe(3);
});
