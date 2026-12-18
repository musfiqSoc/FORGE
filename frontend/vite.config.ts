import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The FastAPI backend has no CORS middleware, so the browser talks to it through
// this same-origin proxy: /api/health -> {target}/health, /api/predict -> {target}/predict
const target = process.env.VITE_API_TARGET ?? 'http://127.0.0.1:8000';
const proxy = {
  '/api': { target, changeOrigin: true, rewrite: (p: string) => p.replace(/^\/api/, '') },
};

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy },
  preview: { port: 4173, proxy },
});
