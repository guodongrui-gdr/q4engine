import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { createServer } from 'node:net';
import { delimiter, join, resolve } from 'node:path';
import { expect, test as base, type APIRequestContext, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import type { Prompt } from '../src/chat';
import type { ProcessInfo } from '../src/types';

const root = resolve('../..');
const host = '127.0.0.1';
const secret = () => randomBytes(24).toString('hex');

async function port() {
  const socket = createServer().listen(0, host);
  await once(socket, 'listening');
  const address = socket.address();
  await new Promise<void>((resolve, reject) => socket.close((error) => (error ? reject(error) : resolve())));
  if (!address || typeof address === 'string') throw new Error('Expected a loopback TCP socket');
  return address.port;
}

async function stopDryRun(context: APIRequestContext, origin: string) {
  const reply = await context.get(origin + '/api/models');
  if (!reply.ok()) return;
  const state: ProcessInfo = (await reply.json()).process;
  if (state.managed && state.pid && state.dry_run && state.model_id?.startsWith('dry-run-')) {
    const stopped = await context.post(origin + '/api/models/action', {
      headers: { Origin: origin },
      data: { action: 'stop', model_id: state.model_id },
    });
    expect(stopped.ok()).toBe(true);
  }
}

// Own a fresh Console and dry-run engine pair. Never attach to an existing service.
const test = base.extend<{ service: { origin: string; password: string } }>({
  service: async ({ request, page }, use) => {
    const portNumber = await port();
    let engine = await port();
    while (engine === portNumber) engine = await port();
    const origin = 'http://' + host + ':' + portNumber;
    const password = secret();
    await mkdir(join(root, '.local'), { recursive: true });
    const data = await mkdtemp(join(root, '.local', 'console-browser-'));
    const baseEnv = Object.fromEntries(Object.entries(process.env).filter(([k]) => !k.startsWith('Q4_')));
    const child = spawn(
      process.env.Q4_CONSOLE_TEST_PYTHON || 'python3',
      [
        '-m',
        'q4engine_console.cli',
        '--server-bin',
        join(root, 'build', 'q4_serve'),
        '--data-dir',
        data,
        '--port',
        String(portNumber),
        '--engine-url',
        'http://' + host + ':' + engine,
        '--allow-dry-run',
        '--no-gpu-metrics',
        '--interval',
        '0.5',
      ],
      {
        cwd: root,
        stdio: ['ignore', 'ignore', 'inherit'],
        env: {
          ...baseEnv,
          PYTHONPATH: [join(root, 'console'), join(root, 'python')].join(delimiter),
          CUDA_VISIBLE_DEVICES: '',
          OPENBLAS_NUM_THREADS: '1',
          OMP_NUM_THREADS: '1',
          Q4_CONSOLE_PASSWORD: password,
          Q4_ADMIN_KEY: secret(),
          Q4_API_KEY: secret(),
        },
      },
    );
    const closed = new Promise<void>((resolve) => child.once('close', () => resolve()));
    let authenticated = false;
    try {
      await once(child, 'spawn');
      await expect
        .poll(
          async () =>
            request
              .get(origin + '/api/session', { timeout: 500 })
              .then((reply) => reply.ok())
              .catch(() => false),
          { timeout: 10_000 },
        )
        .toBe(true);
      const login = await request.post(origin + '/api/login', {
        headers: { Origin: origin },
        data: { password },
      });
      expect(login.ok()).toBe(true);
      authenticated = true;
      await use({ origin, password });
    } finally {
      try {
        await page.close().catch(() => undefined);
        if (authenticated && child.exitCode === null) await stopDryRun(request, origin);
      } finally {
        if (child.exitCode === null) child.kill('SIGTERM');
        await closed;
        await rm(data, { recursive: true, force: true });
      }
    }
  },
});

async function navigate(page: Page, section: string) {
  await page.locator('nav a[href="#/' + section + '"]').click();
  await expect(page.locator('.page-' + section + ' .heading')).toBeVisible();
}

async function audit(page: Page) {
  await page.evaluate(() => document.fonts.ready);
  const { violations } = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze();
  expect(violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([]);
}

test('model lifecycle, configuration, streaming, private trace history and offline access', async ({
  page,
  service,
}) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto(service.origin + '/#/models');
  await page.locator('#password').fill(service.password);
  await page.locator('.login-panel .primary').click();

  const qwen = page.locator('[data-model="dry-run-qwen4"]');
  await qwen.locator('button:not(.primary)').click();
  await page.locator('#profile [name="max_batch_size"]').fill('16');
  await page.locator('dialog .primary').click();
  await expect(qwen).toContainText('16');
  await qwen.locator('.primary').click();
  await page.locator('dialog .primary').click();
  await expect(page.locator('.process-strip .danger')).toBeEnabled({ timeout: 15_000 });
  await expect(page.locator('.engine-link')).toContainText('dry-run-qwen4');

  await navigate(page, 'config');
  const temperature = page.locator('[name="temperature"]');
  await temperature.fill('');
  await page.locator('[type="search"]').fill('top_k');
  await expect(page.locator('.settings-preview .primary')).toBeDisabled();
  await page.locator('[type="search"]').fill('');
  await temperature.fill('0.34');
  await page.locator('.settings-preview .primary').click();
  await expect(page.locator('dialog')).toContainText('0.34');
  await page.locator('dialog .primary').click();
  await expect(page.locator('.notice.green')).toBeVisible();
  await expect(temperature).toHaveValue('0.34');

  await navigate(page, 'chat');
  const marker = 'prompt-' + secret();
  await page.locator('[name="max_tokens"]').fill('96');
  await page.locator('[name="prompt"]').fill(marker);
  await page.locator('#chat .primary').click();
  await expect(page.locator('.chat-message .markdown')).toBeVisible({ timeout: 15_000 });
  const metrics = page.locator('[data-reply] .chat-metrics');
  await expect(metrics).toContainText(/\d+ tokens/);
  const count = Number((await metrics.innerText()).match(/(\d+) tokens/)?.[1]);
  expect(count).toBeGreaterThan(0);
  await expect
    .poll(async () => {
      const traces = await page.request.get(service.origin + '/api/requests?phase=completed');
      return (await traces.json()).items[0]?.completion_tokens;
    })
    .toBe(count);
  await page.locator('.heading button').nth(1).click();
  await expect(page.locator('dialog')).toContainText('<prompt>');
  await expect(page.locator('dialog')).not.toContainText(marker);
  await page.keyboard.press('Escape');

  await navigate(page, 'requests');
  await page.locator('.trace-id').first().click();
  const dialog = page.locator('.trace-drawer');
  await expect(dialog).toContainText('TPOT');
  await expect(dialog).toContainText('TTFT');
  await expect(dialog).toContainText('dry-run-qwen4');
  await expect(page.locator('body')).not.toContainText(marker);
  expect(await page.evaluate(() => JSON.stringify([localStorage, sessionStorage]))).not.toContain(marker);
  await page.keyboard.press('Escape');
  await audit(page);

  await navigate(page, 'overview');
  await expect(page.locator('.plot-canvas svg').first()).toBeVisible();
  await expect(page.locator('.trace-id')).toHaveCount(1);
  await audit(page);
  await navigate(page, 'monitor');
  await expect(page.locator('.plot-canvas svg').first()).toBeVisible();
  await navigate(page, 'cache');
  await page.locator('button.danger').click();
  await page.locator('dialog .danger').click();
  await expect(page.locator('.notice.green')).toBeVisible();

  await navigate(page, 'models');
  await page.locator('[data-model="dry-run-muse"] .primary').click();
  await page.locator('dialog .danger').click();
  await expect(page.locator('.engine-link')).toContainText('dry-run-muse', { timeout: 15_000 });
  await page.locator('.process-strip .danger').click();
  await page.locator('dialog .danger').click();
  await expect(page.locator('.process-strip .danger')).toHaveCount(0, { timeout: 15_000 });

  await navigate(page, 'requests');
  await expect(page.locator('.trace-table tbody')).toContainText('dry-run-qwen4');
  await page.locator('.prefs button:last-child').click();
  await page.locator('.language').click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await expect(page.locator('html')).toHaveAttribute('lang', 'en');
  await page.setViewportSize({ width: 375, height: 812 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.locator('.account button').click();
  await expect(page.locator('#password')).toBeVisible();
  await page.reload();
  await expect(page.locator('#password')).toBeVisible();
  expect(errors).toEqual([]);
});

test('chat copies raw messages, retries in place and follows the selected reply', async ({
  page,
  service,
}) => {
  await page.goto(service.origin + '/#/models');
  await page.locator('#password').fill(service.password);
  await page.locator('.login-panel .primary').click();
  await page.locator('[data-model="dry-run-qwen4"] .primary').click();
  await page.locator('dialog .primary').click();
  await expect(page.locator('.process-strip .danger')).toBeEnabled({ timeout: 15_000 });
  await expect(page.locator('.engine-link')).toContainText('dry-run-qwen4');
  await navigate(page, 'chat');

  // Keep both clipboard paths inside this page, even when the browser grants permission.
  const clipboard = await page.evaluateHandle(() => {
    const state = { allowed: true, legacy: false, writes: [] as string[] };
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        async writeText(value: string) {
          if (!state.allowed) throw new DOMException('Denied', 'NotAllowedError');
          state.writes.push(value);
        },
      },
    });
    Object.defineProperty(document, 'execCommand', {
      value: (command: string) => {
        const field = document.activeElement;
        if (command !== 'copy' || !state.legacy || !(field instanceof HTMLTextAreaElement)) return false;
        state.writes.push(field.value.slice(field.selectionStart, field.selectionEnd));
        return true;
      },
    });
    return state;
  });
  const first = '**First answer**\n\n- one\n- two';
  const original = '**Original answer**\n\nBefore revision.';
  const revised = '**Revised answer**\n\nAfter revision.';
  const replies = [first, original, revised, null, '**Recovered answer**', 'pending', '**New branch**'];
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  const requests: Prompt[][] = [];
  await page.route(service.origin + '/api/chat', async (route) => {
    const content = replies[requests.length];
    requests.push(route.request().postDataJSON().messages);
    if (content === 'pending') {
      await pending;
      await route.abort();
      return;
    }
    const events = content
      ? [
          { choices: [{ delta: { reasoning_content: 'Private thought', content }, finish_reason: 'stop' }] },
          {
            choices: [],
            usage: { prompt_tokens: 20, completion_tokens: requests.length * 10 + 1, decode_ms: 500 },
          },
        ]
      : [{ error: { message: 'Simulated stream failure' } }];
    await route.fulfill({
      contentType: 'text/event-stream',
      body: events.map((event) => 'data: ' + JSON.stringify(event) + '\n\n').join('') + 'data: [DONE]\n\n',
    });
  });

  const prompt = page.locator('#chat [name="prompt"]');
  const messages = page.locator('.chat-message');
  const send = async (value: string) => {
    await prompt.fill(value);
    await page.locator('#chat .primary').click();
  };
  const question = 'First question\nwith a second line';
  await send(question);
  await expect(messages.nth(1).locator('.markdown strong')).toHaveText('First answer');
  await expect(messages.nth(1).locator('.reasoning')).toContainText('Private thought');
  const copyQuestion = messages.nth(0).locator('.chat-copy');
  const copyAnswer = messages.nth(1).locator('.chat-actions > .chat-copy');
  for (const action of [copyQuestion, copyAnswer, messages.nth(1).locator('.chat-retry')]) {
    await expect(action).toHaveText('', { useInnerText: true });
    await expect(action).toHaveAccessibleName(/\S/);
  }
  for (const copy of [copyQuestion, copyAnswer]) {
    await copy.click();
    await expect(copy.locator('.lucide-check')).toBeVisible();
    await expect(copy).toHaveText('', { useInnerText: true });
  }
  await expect.poll(() => clipboard.evaluate((state) => state.writes)).toEqual([question, first]);

  await send('Second question');
  const answer = messages.nth(3);
  const heading = answer.locator('.markdown strong');
  const metrics = answer.locator('[data-reply] .chat-metrics');
  await expect(heading).toHaveText('Original answer');
  await expect(metrics).toContainText('21 tokens');
  await expect(metrics).toContainText('40 tok/s');
  const draft = 'Unsent follow-up';
  await prompt.fill(draft);
  await page.locator('.chat-options label.field textarea').fill('Respond concisely');
  await answer.locator('.chat-retry').click();
  await expect(heading).toHaveText('Revised answer');
  await expect(metrics).toContainText('31 tokens');
  await expect(metrics).toContainText('60 tok/s');
  await expect(messages).toHaveCount(4);
  await expect(prompt).toHaveValue(draft);
  const context = [
    { role: 'system', content: 'Respond concisely' },
    { role: 'user', content: question },
    { role: 'assistant', content: first },
    { role: 'user', content: 'Second question' },
  ];
  expect(requests[2]).toEqual(context);

  await page.setViewportSize({ width: 375, height: 812 });
  await answer.locator('.version-prev').click();
  await expect(heading).toHaveText('Original answer');
  await expect(metrics).toContainText('21 tokens');
  await expect(metrics).toContainText('40 tok/s');
  await answer.locator('.version-next').click();
  await expect(heading).toHaveText('Revised answer');
  await expect(metrics).toContainText('31 tokens');
  await expect(metrics).toContainText('60 tok/s');
  await answer.locator('.version-prev').click();
  await expect(heading).toHaveText('Original answer');
  await expect(prompt).toHaveValue(draft);
  expect(requests).toHaveLength(3);
  await clipboard.evaluate((state) => {
    state.allowed = false;
  });
  await answer.locator('.chat-actions > .chat-copy').click();
  const manual = page.locator('.message-copy-dialog textarea');
  await expect(manual).toBeVisible();
  await expect(manual).toHaveValue(original);
  expect(
    await manual.evaluate((field: HTMLTextAreaElement) => field.selectionEnd - field.selectionStart),
  ).toBe(original.length);
  await page.keyboard.press('Escape');
  await expect(manual).toBeHidden();
  await clipboard.evaluate((state) => {
    state.legacy = true;
  });
  await answer.locator('.chat-actions > .chat-copy').click();
  await expect.poll(() => clipboard.evaluate((state) => state.writes.at(-1))).toBe(original);
  await expect(manual).toHaveCount(0);
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);

  await page.locator('#chat .primary').click();
  const failed = messages.nth(5);
  await expect(failed.locator('.notice.red')).toBeVisible();
  await prompt.fill('Keep this draft too');
  await failed.locator('.chat-retry').click();
  await expect(failed.locator('.markdown strong')).toHaveText('Recovered answer');
  await expect(failed.locator('.notice.red')).toHaveCount(0);
  await expect(messages).toHaveCount(6);
  await expect(prompt).toHaveValue('Keep this draft too');
  const followUp = [...context, { role: 'assistant', content: original }, { role: 'user', content: draft }];
  expect(requests.slice(3)).toEqual([followUp, followUp]);

  // A stopped retry must keep both the unsent draft and the original conversation.
  const initial = messages.nth(1);
  await initial.locator('.chat-retry').click();
  try {
    await expect.poll(() => requests.length).toBe(6);
    await expect(messages).toHaveCount(2);
    await expect(initial.locator('.chat-retry')).toBeDisabled();
    await expect(initial.locator('.version-prev')).toBeDisabled();
    await page.locator('#chat .danger').click();
    await expect(initial.locator('.chat-retry')).toBeEnabled();
    await expect(initial.locator('.notice.red')).toHaveCount(0);
    await expect(messages).toHaveCount(2);
    await expect(prompt).toHaveValue('Keep this draft too');
    expect(requests).toHaveLength(6);
  } finally {
    release();
  }
  await initial.locator('.chat-retry').click();
  await expect(initial.locator('.markdown strong')).toHaveText('New branch');
  expect(requests.slice(5)).toEqual([context.slice(0, 2), context.slice(0, 2)]);
  await initial.locator('.version-prev').click();
  await initial.locator('.version-prev').click();
  await expect(messages).toHaveCount(6);
  await expect(failed.locator('.markdown strong')).toHaveText('Recovered answer');
  await expect(prompt).toHaveValue('Keep this draft too');
  expect(await page.evaluate(() => JSON.stringify([localStorage, sessionStorage]))).not.toContain(draft);
  await page.locator('.heading button').first().click();
  await expect(messages).toHaveCount(0);
  await expect(prompt).toHaveValue('');

  // Playwright's route.fulfill buffers the entire body. Keep this stream open to
  // check that reasoning tokens appear before the answer or the final usage.
  const finish = await page.evaluateHandle(() => {
    const realFetch = window.fetch;
    const encoder = new TextEncoder();
    let writer!: ReadableStreamDefaultController<Uint8Array>;
    const sample = (completion_tokens: number, decode_ms: number, delta: Record<string, string>) => {
      const event = { choices: [{ delta }], usage: { prompt_tokens: 20, completion_tokens, decode_ms } };
      writer.enqueue(encoder.encode('data: ' + JSON.stringify(event) + '\n\n'));
    };
    window.fetch = async (url, options) => {
      if (url !== '/api/chat') return realFetch(url, options);
      window.fetch = realFetch;
      const body = new ReadableStream<Uint8Array>({
        async start(controller) {
          writer = controller;
          sample(1, 0, { reasoning_content: 'A' });
          await new Promise((resolve) => setTimeout(resolve, 600));
          sample(51, 500, { reasoning_content: 'B' });
        },
      });
      return new Response(body, { headers: { 'Content-Type': 'text/event-stream' } });
    };
    return () => {
      sample(81, 1000, { content: 'Done' });
      writer.enqueue(encoder.encode('data: [DONE]\n\n'));
      writer.close();
    };
  });
  await send('Show the generation speed');
  const live = initial.locator('[data-reply] .chat-metrics');
  await expect(live).toContainText('51 tokens');
  await expect(live).toContainText('100 tok/s');
  await expect(page.locator('#chat .danger')).toBeVisible();
  await finish.evaluate((done) => done());
  await expect(initial.locator('.markdown')).toHaveText('Done');
  await expect(live).toContainText('81 tokens');
  await expect(live).toContainText('80 tok/s');
  await expect(live).toContainText(/TTFT [\d,]+ ms/);
});
