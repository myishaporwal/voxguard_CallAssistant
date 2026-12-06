import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const apiTarget = process.env.VITE_API_PROXY_TARGET ?? 'http://localhost:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/health': apiTarget,
      '/audit': apiTarget,
      '/metrics': apiTarget,
      '/violations': apiTarget,
      '/policies': apiTarget,
    },
  },
});
