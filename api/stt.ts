import type { IncomingMessage, ServerResponse } from 'node:http'

// ── Auth: Conversive session validation (+ optional shared secret) ───────────
// The browser holds no secret of ours. Every call must carry the session the user
// started with THEIR Conversive API key; we confirm it with Conversive before
// spending ElevenLabs credits. Kept inline: Vercel fails to resolve a shared
// `./_auth` import under "type": "module".
const CONV_BASES: Record<string, string> = {   // allowlist — never fetch a client-supplied URL
  qa:      'https://qa-api.txtbox.in',
  staging: 'https://api.txtbox.in',
  aus:     'https://aus-api.sms-magic.com',
  eu:      'https://eu.api.sms-magic.com',
  us:      'https://api.sms-magic.com',
}
const AUTH_TTL_OK  = 5 * 60_000
const AUTH_TTL_BAD = 60_000
const _authCache = new Map<string, { ok: boolean; until: number }>()

// Per-IP rate limit. In-memory = per serverless instance, so it is a speed bump, not a wall.
const RATE_WINDOW = 60_000
const RATE_MAX = 60
const _rate = new Map<string, { n: number; reset: number }>()

function deny(res: ServerResponse, code: number, error: string): false {
  res.writeHead(code, { 'Content-Type': 'application/json' }).end(JSON.stringify({ error })); return false
}

async function authenticate(req: IncomingMessage, res: ServerResponse): Promise<boolean> {
  const now = Date.now()
  const ip = String(req.headers['x-forwarded-for'] ?? req.socket.remoteAddress ?? '').split(',')[0].trim()
  const r0 = _rate.get(ip)
  if (!r0 || r0.reset < now) _rate.set(ip, { n: 1, reset: now + RATE_WINDOW })
  else if (++r0.n > RATE_MAX) return deny(res, 429, 'rate limited')
  if (_rate.size > 5000) for (const [k, v] of _rate) if (v.reset < now) _rate.delete(k)

  const secret = process.env.KIOSK_TTS_SECRET
  if (secret && req.headers['x-kiosk-token'] !== secret) return deny(res, 403, 'forbidden')

  const sid  = req.headers['x-session-id'] as string | undefined
  const key  = req.headers['x-api-key']    as string | undefined
  const uid  = (req.headers['x-user-id'] as string | undefined) ?? ''
  const env  = (req.headers['x-env'] as string | undefined) ?? process.env.CONV_DEFAULT_ENV ?? 'qa'
  const base = CONV_BASES[env]
  if (!sid || !key || !/^[\w-]{1,128}$/.test(sid)) return deny(res, 401, 'session required')
  if (!base) return deny(res, 400, 'unknown env')

  const ck  = `${env}:${sid}:${key}:${uid}`
  const hit = _authCache.get(ck)
  if (hit && hit.until > now) return hit.ok || deny(res, 403, 'invalid session')

  try {
    const headers: Record<string, string> = { apiKey: key }
    if (uid) headers.userId = uid
    const ctrl = new AbortController()
    const t = setTimeout(() => ctrl.abort(), 5_000)
    const r = await fetch(`${base}/v2/guided-conv/flow-session/${encodeURIComponent(sid)}`, { headers, signal: ctrl.signal })
    clearTimeout(t)
    r.body?.cancel()
    // 5xx = Conversive trouble, not a bad caller: don't cache, fail closed for this request
    if (r.status >= 500) return deny(res, 503, 'auth unavailable')
    if (_authCache.size > 1000) for (const [k, v] of _authCache) if (v.until < now) _authCache.delete(k)
    _authCache.set(ck, { ok: r.ok, until: now + (r.ok ? AUTH_TTL_OK : AUTH_TTL_BAD) })
    if (!r.ok) {
      console.log(`[auth] session check ${r.status} env=${env}`)
      return deny(res, 403, 'invalid session')
    }
    return true
  } catch {
    return deny(res, 503, 'auth unavailable')
  }
}

const MAX_AUDIO_BYTES = 10 * 1024 * 1024  // 10 MB

// Disable Vercel's default body parser — we need raw binary
export const config = { api: { bodyParser: false } }

/** Manual multipart — avoids Node.js native FormData/Blob binary quirks */
function buildMultipart(
  fields: Array<{ name: string; value: string }>,
  file: { name: string; mime: string; data: Buffer },
): { body: Buffer; contentType: string } {
  const boundary = '----EL' + Date.now().toString(36)
  const CRLF = '\r\n'
  const parts: Buffer[] = []
  for (const { name, value } of fields) {
    parts.push(Buffer.from(
      `--${boundary}${CRLF}Content-Disposition: form-data; name="${name}"${CRLF}${CRLF}${value}${CRLF}`,
      'utf8',
    ))
  }
  parts.push(Buffer.from(
    `--${boundary}${CRLF}Content-Disposition: form-data; name="file"; filename="${file.name}"${CRLF}Content-Type: ${file.mime}${CRLF}${CRLF}`,
    'utf8',
  ))
  parts.push(file.data)
  parts.push(Buffer.from(`${CRLF}--${boundary}--${CRLF}`, 'utf8'))
  return { body: Buffer.concat(parts), contentType: `multipart/form-data; boundary=${boundary}` }
}

export default async function handler(req: IncomingMessage, res: ServerResponse) {
  if (req.method !== 'POST') { res.writeHead(405).end(); return }

  const origin = (req.headers['origin'] ?? req.headers['referer'] ?? '') as string
  const allowed = process.env.ALLOWED_ORIGIN
  if (allowed && !origin.startsWith(allowed)) { res.writeHead(403).end(); return }

  if (!await authenticate(req, res)) return

  const apiKey = process.env.ELEVENLABS_API_KEY
  if (!apiKey) { res.writeHead(500).end(JSON.stringify({ error: 'STT not configured' })); return }

  const chunks: Buffer[] = []
  for await (const chunk of req as AsyncIterable<Buffer>) chunks.push(chunk)
  const audioData = Buffer.concat(chunks)

  if (audioData.length === 0) { res.writeHead(400).end(JSON.stringify({ error: 'empty audio' })); return }
  if (audioData.length > MAX_AUDIO_BYTES) { res.writeHead(413).end(JSON.stringify({ error: 'audio too large' })); return }

  const rawCT = (req.headers['content-type'] ?? 'audio/webm') as string
  const mime = rawCT.split(';')[0].trim()  // strip 'audio/webm;codecs=opus' → 'audio/webm'
  const ext = mime.includes('mp4') ? 'mp4' : mime.includes('ogg') ? 'ogg' : 'webm'
  const lang = (req.headers['x-language'] as string | undefined) ?? 'auto'

  const fields: Array<{ name: string; value: string }> = [{ name: 'model_id', value: 'scribe_v1' }]
  if (lang && lang !== 'auto') fields.push({ name: 'language_code', value: lang })

  const { body, contentType } = buildMultipart(fields, { name: `recording.${ext}`, mime, data: audioData })

  try {
    const r = await fetch('https://api.elevenlabs.io/v1/speech-to-text', {
      method: 'POST',
      headers: { 'xi-api-key': apiKey, 'Content-Type': contentType, 'Accept': 'application/json' },
      body,
    })

    if (!r.ok) {
      const errText = await r.text()
      console.error('[STT] ElevenLabs', r.status, errText.slice(0, 300))
      res.writeHead(r.status, { 'Content-Type': 'application/json' })
        .end(JSON.stringify({ error: errText.slice(0, 300) }))
      return
    }

    const data = (await r.json()) as { text?: string }
    res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ text: data.text?.trim() ?? '' }))
  } catch (e) {
    console.error('[STT] fetch error:', e instanceof Error ? e.message : e)
    res.writeHead(500).end(JSON.stringify({ error: 'STT failed' }))
  }
}
