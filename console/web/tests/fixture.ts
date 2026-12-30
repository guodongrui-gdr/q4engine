import { randomBytes } from 'node:crypto';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { createServer } from 'node:net';
import { delimiter, join, resolve } from 'node:path';
import { expect, test as base, type APIRequestContext, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import type { ProcessInfo } from '../src/types';

const root = resolve('../..');
const host = '127.0.0.1';
export const secret = () => randomBytes(24).toString('hex');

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

type Service = { origin: string; password: string };

// Own a fresh Console and dry-run engine pair. Never attach to an existing service.
export const test = base.extend<{ service: Service }>({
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

export async function navigate(page: Page, section: string) {
  await page.locator('nav a[href="#/' + section + '"]').click();
  await expect(page.locator('.page-' + section + ' .heading')).toBeVisible();
}

export async function audit(page: Page) {
  await page.evaluate(() => document.fonts.ready);
  const { violations } = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze();
  expect(violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([]);
}

export async function startQwen(page: Page, service: Service) {
  await page.goto(service.origin + '/#/models');
  await page.locator('#password').fill(service.password);
  await page.locator('.login-panel .primary').click();
  await page.locator('[data-model="dry-run-qwen4"] .primary').click();
  await page.locator('dialog .primary').click();
  await expect(page.locator('.process-strip .danger')).toBeEnabled({ timeout: 15_000 });
  await expect(page.locator('.engine-link')).toContainText('dry-run-qwen4');
}
