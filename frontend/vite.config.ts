import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import path from 'path'

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = { ...loadEnv(mode, __dirname, ''), ...process.env }
  const port = Number(env.FRONTEND_PORT ?? 5003)
  // The path the app is served under, e.g. /cacao/ behind a proxy that mounts it there.
  // Baked into the build: asset URLs, the API base and invite links all follow it.
  const base = '/' + (env.VITE_BASE_PATH ?? '').replace(/^\/+|\/+$/g, '')
  return {
    base: base === '/' ? '/' : base + '/',
    plugins: [react(), tailwindcss()],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, './src'),
      },
    },
    server: { port: port, allowedHosts: true },
    preview: { port },
  }
})
