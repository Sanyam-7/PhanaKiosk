import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const apiBase = env.VITE_API_BASE_URL || 'https://qa-app.beconversive.com'
  const convApiBase = env.VITE_CONV_API_BASE_URL || env.VITE_ADMIN_API_BASE_URL || 'https://qa-api.txtbox.in'
  return {
    plugins: [
      react(),
      // `npm run demo` only: swap src/api.ts for src/api.demo.ts (sample conversation, no API key needed)
      mode === 'demo' && {
        name: 'demo-api',
        enforce: 'pre' as const,
        resolveId(source: string, importer?: string) {
          if (importer && !importer.includes("node_modules") && /[\\/]src[\\/]/.test(importer) && /(^|\/)api$/.test(source)) {
            return path.resolve(process.cwd(), 'src/api.demo.ts')
          }
          return null
        },
      },
    ],
    server: {
      proxy: {
        '/api': { target: apiBase, changeOrigin: true, secure: true },
        '/v1': { target: apiBase, changeOrigin: true, secure: true },
        '/v2': { target: convApiBase, changeOrigin: true, secure: true },
      }
    }
  }
})
