import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'
import type { Connect } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const apiBase = env.VITE_API_BASE_URL || 'https://qa-app.beconversive.com'
  const convApiBase = env.VITE_CONV_API_BASE_URL || env.VITE_ADMIN_API_BASE_URL || 'https://qa-api.txtbox.in'

  // Local dev middleware for /api/tts and /api/stt so `npm run dev` works without vercel dev.
  // Uses ELEVENLABS_API_KEY from your local .env if present; falls back gracefully in the browser.
  const elKey = env.ELEVENLABS_API_KEY
  const elVoice = env.ELEVENLABS_VOICE_ID || 'EaBs7G1VibMrNAuz2Na7'            // Monika
  const elFallbackVoice = env.ELEVENLABS_VOICE_ID_FALLBACK || '90ipbRoKi4CpHXvKVtl0'  // Anika
  const elModel = env.ELEVENLABS_TTS_MODEL || 'eleven_v3'
  const elModelFallback = env.ELEVENLABS_TTS_MODEL_FALLBACK || 'eleven_v4_turbo'

  // Wrap async body so errors become 500 responses, not unhandled promise rejections
  const elevenlabsMiddleware: Connect.NextHandleFunction = (req, res, next) => {
    void (async () => {
      try {
        if (!req.url?.startsWith('/api/tts') && !req.url?.startsWith('/api/stt')) { next(); return }

        if (req.method !== 'POST') { res.writeHead(405).end(); return }
        const devSecret = env.KIOSK_TTS_SECRET
        if (devSecret && req.headers['x-kiosk-token'] !== devSecret) { res.writeHead(403).end(JSON.stringify({ error: 'forbidden' })); return }
        if (!elKey) { res.writeHead(503).end(JSON.stringify({ error: 'ELEVENLABS_API_KEY not set in dev .env' })); return }

        const chunks: Buffer[] = []
        for await (const chunk of req as AsyncIterable<Buffer>) chunks.push(chunk)
        const rawBody = Buffer.concat(chunks)

        if (req.url.startsWith('/api/tts')) {
          let body: { text?: string }
          try { body = JSON.parse(rawBody.toString()) } catch { res.writeHead(400).end(); return }
          const { text } = body
          if (!text) { res.writeHead(400).end(); return }
          // Detect lang from script (mirrors api/tts.ts)
          let hi = 0, kn = 0
          for (const ch of text) { const cp = ch.codePointAt(0)!; if (cp >= 0x0900 && cp <= 0x097F) hi++; else if (cp >= 0x0C80 && cp <= 0x0CFF) kn++ }
          const lang = (hi === 0 && kn === 0) ? 'en' : kn >= hi ? 'kn' : 'hi'
          // Try tier 0 (primary voice + primary model), tier 1 (primary + fallback), tier 2 (fallback + primary)
          const tiers = [
            { voice: elVoice, model: elModel },
            { voice: elVoice, model: elModelFallback },
            { voice: elFallbackVoice, model: elModel },
          ]
          let upstream: Response | null = null
          for (const tier of tiers) {
            const payload = JSON.stringify({ text, model_id: tier.model, language_code: lang, voice_settings: { stability: 0.5, similarity_boost: 0.75 } })
            const r = await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${tier.voice}/stream`, {
              method: 'POST',
              headers: { 'xi-api-key': elKey, 'Content-Type': 'application/json', Accept: 'audio/mpeg' },
              body: payload,
            })
            if (r.ok) { upstream = r; break }
            r.body?.cancel()
          }
          if (!upstream) { res.writeHead(503).end(); return }
          res.writeHead(200, { 'Content-Type': 'audio/mpeg' })
          if (upstream.body) {
            const reader = upstream.body.getReader()
            for (;;) { const { done, value } = await reader.read(); if (done) break; res.write(Buffer.from(value)) }
          }
          res.end()
          return
        }

        if (req.url.startsWith('/api/stt')) {
          const rawCT = (req.headers['content-type'] ?? 'audio/webm') as string
          const mime = rawCT.split(';')[0].trim()  // strip 'audio/webm;codecs=opus' → 'audio/webm'
          const ext = mime.includes('mp4') ? 'mp4' : mime.includes('ogg') ? 'ogg' : 'webm'
          const lang = (req.headers['x-language'] as string | undefined) ?? 'auto'

          // Manual multipart — avoids Node.js native FormData/Blob binary quirks
          const boundary = '----EL' + Date.now().toString(36)
          const CRLF = '\r\n'
          const parts: Buffer[] = []
          parts.push(Buffer.from(`--${boundary}${CRLF}Content-Disposition: form-data; name="model_id"${CRLF}${CRLF}scribe_v1${CRLF}`, 'utf8'))
          if (lang && lang !== 'auto') {
            parts.push(Buffer.from(`--${boundary}${CRLF}Content-Disposition: form-data; name="language_code"${CRLF}${CRLF}${lang}${CRLF}`, 'utf8'))
          }
          parts.push(Buffer.from(`--${boundary}${CRLF}Content-Disposition: form-data; name="file"; filename="recording.${ext}"${CRLF}Content-Type: ${mime}${CRLF}${CRLF}`, 'utf8'))
          parts.push(rawBody)
          parts.push(Buffer.from(`${CRLF}--${boundary}--${CRLF}`, 'utf8'))
          const multipartBody = Buffer.concat(parts)

          const r = await fetch('https://api.elevenlabs.io/v1/speech-to-text', {
            method: 'POST',
            headers: { 'xi-api-key': elKey, 'Content-Type': `multipart/form-data; boundary=${boundary}`, 'Accept': 'application/json' },
            body: multipartBody,
          })
          if (!r.ok) {
            const errText = await r.text()
            console.error('[elevenlabs-dev STT]', r.status, errText.slice(0, 300))
            res.writeHead(r.status, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error: errText.slice(0, 300) }))
            return
          }
          const data = await r.json() as { text?: string }
          res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ text: data.text?.trim() ?? '' }))
          return
        }

        next()
      } catch (err) {
        console.error('[elevenlabs-dev]', err)
        if (!res.headersSent) res.writeHead(500).end(JSON.stringify({ error: String(err) }))
      }
    })()
  }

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
      {
        name: 'elevenlabs-dev',
        configureServer(server) {
          server.middlewares.use(elevenlabsMiddleware)
        },
      },
    ],
    server: {
      proxy: {
        '/api': {
          target: apiBase,
          changeOrigin: true,
          secure: true,
          bypass(req) {
            // Let the elevenlabs-dev plugin handle these; don't forward to Conversive
            if (req.url?.startsWith('/api/tts') || req.url?.startsWith('/api/stt')) return req.url
            return null
          },
        },
        '/v1': { target: apiBase, changeOrigin: true, secure: true },
        '/v2': { target: convApiBase, changeOrigin: true, secure: true },
      }
    }
  }
})
