import { readFileSync } from 'node:fs';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [
    react(),
    {
      name: 'include-font-licenses',
      apply: 'build',
      generateBundle() {
        const source = ['inter', 'geist-mono']
          .map((name) =>
            readFileSync(
              new URL('./node_modules/@fontsource-variable/' + name + '/LICENSE', import.meta.url),
              'utf8',
            ),
          )
          .join('\n\n');
        this.emitFile({ type: 'asset', fileName: 'assets/font-licenses.txt', source });
      },
    },
  ],
  build: {
    license: { fileName: 'assets/licenses.txt' },
    rolldownOptions: {
      output: {
        codeSplitting: { groups: [{ name: 'renderer', test: /[\\/]node_modules[\\/]zrender[\\/]/ }] },
      },
    },
  },
  server: { host: '127.0.0.1', cors: false },
});
