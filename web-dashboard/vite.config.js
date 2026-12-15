import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Base path matches GitHub Pages repository subpath (/NeuroDVT/) in production,
// while keeping root '/' convenient during local Vite dev/preview if overridden.
export default defineConfig({
  plugins: [react()],
  base: process.env.VITE_BASE_PATH || '/NeuroDVT/',
});
