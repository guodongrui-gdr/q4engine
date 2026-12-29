import { existsSync } from 'node:fs';
import { defineConfig } from '@playwright/test';

const chrome = '/usr/bin/google-chrome';

export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.e2e.ts',
  workers: 1,
  timeout: 90_000,
  use: {
    viewport: { width: 1440, height: 900 },
    reducedMotion: 'reduce',
    launchOptions: {
      executablePath: process.env.Q4_CONSOLE_TEST_CHROME || (existsSync(chrome) ? chrome : undefined),
      args: [
        '--disable-gpu',
        '--disable-vulkan',
        '--disable-accelerated-video-decode',
        '--disable-accelerated-video-encode',
      ],
    },
  },
});
