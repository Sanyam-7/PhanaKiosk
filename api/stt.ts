import type { IncomingMessage, ServerResponse } from 'node:http'

// ── Auth: session validation + optional shared secret ────────────────────────
const _authCache = new Map<string, { ok: boolean; until: number }>()

async function authenticate(req: IncomingMessage, res: ServerResponse): Promise<boolean> {
  const secret = process.env.KIOSK_TTS_SECRET
  if (secret && req.headers['x-kiosk-token'] !== secret) {
    res.writeHead(403).end(JSON.stringify({ error: 'forbidden' })); return false
  }
  const sid = req.headers['x-session-id'] as string | undefined
  const key = req.headers['x-api-key']   as string | undefined
  if (!sid || !key) {
    res.writeHead(403).end(JSON.stringify({ error: 'session required' })); return false
  }
  const ck = `${sid}:${key}`
  const hit = _authCache.get(ck)
  if (hit && Date.now() < hit.until) {
    if (!hit.ok) { res.writeHead(403).end(JSON.stringify({ error: 'invalid session' })); return false }
    return true
  }
  const base = process.env.CONV_API_BASE ?? 'https://qa-api.txtbox.in'
  try {
    const r = await fetch(`${base}/v2/guided-conv/flow-session/${sid}`, { headers: { apiKey: key } })
    if (_authCache.size > 500) { const now = Date.now(); for (const [k, v] of _authCache) if (v.until < now) _authCache.delete(k) }
    _authCache.set(ck, { ok: r.ok, until: Date.now() + 60_000 })
    if (!r.ok) { res.writeHead(403).end(JSON.stringify({ error: 'invalid session' })); return false }
    return true
  } catch {
    if (process.env.NODE_ENV !== 'production') return true
    res.writeHead(503).end(JSON.stringify({ error: 'auth unavailable' })); return false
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
