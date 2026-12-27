import tailwindcss from '@tailwindcss/postcss';
import vinext from 'vinext';
import { defineConfig } from 'vite';

// Enable polling where native file events are unavailable.
const usePolling = ['1', 'true'].includes(process.env.CHOKIDAR_USEPOLLING ?? '');

export default defineConfig({
  css: { postcss: { plugins: [tailwindcss()] } },
  server: usePolling
    ? { watch: { useFsEvents: false, usePolling: true } }
    : undefined,
  plugins: [vinext()],
});
