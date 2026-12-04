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

const EL = 'https://api.elevenlabs.io/v1'
const MAX_TEXT = 500

// ── Tier config from env ──────────────────────────────────────────────────────
const PRIMARY_VOICE   = process.env.ELEVENLABS_VOICE_ID          ?? 'EaBs7G1VibMrNAuz2Na7'  // Monika
const FALLBACK_VOICE  = process.env.ELEVENLABS_VOICE_ID_FALLBACK  ?? '90ipbRoKi4CpHXvKVtl0'  // Anika
const PRIMARY_MODEL   = process.env.ELEVENLABS_TTS_MODEL          ?? 'eleven_v3'
const FALLBACK_MODEL  = process.env.ELEVENLABS_TTS_MODEL_FALLBACK ?? 'eleven_v4_turbo'

type Tier = 0 | 1 | 2
const TIERS: Array<{ voice: string; model: string }> = [
  { voice: PRIMARY_VOICE,  model: PRIMARY_MODEL  },  // tier 0
  { voice: PRIMARY_VOICE,  model: FALLBACK_MODEL },  // tier 1
  { voice: FALLBACK_VOICE, model: PRIMARY_MODEL  },  // tier 2
]

// ── Circuit breaker: tier → expiry ms ────────────────────────────────────────
const _broken = new Map<Tier, number>()

// ── Audio cache: text|voice|model|lang → ArrayBuffer ─────────────────────────
const _cache = new Map<string, ArrayBuffer>()
const CACHE_MAX = 100

// ── Models language cache: model_id → Set<language_id> ───────────────────────
let _modelsCache: Map<string, Set<string>> | null = null
const _skippedLog = new Set<string>()  // avoid repeating "skipped tier N" logs

async function getModels(apiKey: string): Promise<Map<string, Set<string>>> {
  if (_modelsCache) return _modelsCache
  try {
    const r = await fetch(`${EL}/models`, { headers: { 'xi-api-key': apiKey } })
    if (!r.ok) throw new Error(`models ${r.status}`)
    const list = await r.json() as Array<{ model_id: string; languages?: Array<{ language_id: string }> }>
    _modelsCache = new Map(list.map(m => [m.model_id, new Set(m.languages?.map(l => l.language_id) ?? [])]))
  } catch (e) {
    console.error('[TTS] models fetch:', e instanceof Error ? e.message : e)
    _modelsCache = new Map()
  }
  return _modelsCache
}

// Detect script from text: Kannada → kn, Devanagari → hi, else → en
function detectLang(text: string): 'en' | 'hi' | 'kn' {
  let hi = 0, kn = 0
  for (const ch of text) {
    const cp = ch.codePointAt(0)!
    if (cp >= 0x0900 && cp <= 0x097F) hi++
    else if (cp >= 0x0C80 && cp <= 0x0CFF) kn++
  }
  if (hi === 0 && kn === 0) return 'en'
  return kn >= hi ? 'kn' : 'hi'
}

export default async function handler(req: IncomingMessage, res: ServerResponse) {
  if (req.method !== 'POST') { res.writeHead(405).end(); return }

  const origin = (req.headers['origin'] ?? req.headers['referer'] ?? '') as string
  const allowed = process.env.ALLOWED_ORIGIN
  if (allowed && !origin.startsWith(allowed)) { res.writeHead(403).end(); return }

  if (!await authenticate(req, res)) return

  const apiKey = process.env.ELEVENLABS_API_KEY
  if (!apiKey) { res.writeHead(500).end(JSON.stringify({ error: 'TTS not configured' })); return }

  const chunks: Buffer[] = []
  for await (const chunk of req as AsyncIterable<Buffer>) chunks.push(chunk)
  let body: { text?: string }
  try { body = JSON.parse(Buffer.concat(chunks).toString()) } catch { res.writeHead(400).end(); return }

  const { text } = body
  if (!text || typeof text !== 'string' || !text.trim()) {
    res.writeHead(400).end(JSON.stringify({ error: 'text required' })); return
  }
  if (text.length > MAX_TEXT) {
    res.writeHead(400).end(JSON.stringify({ error: 'text too long' })); return
  }

  const lang = detectLang(text)
  const models = await getModels(apiKey)
  const now = Date.now()

  for (let t = 0; t < 3; t++) {
    const tier = t as Tier
    const { voice, model } = TIERS[tier]

    // Circuit breaker
    const brokenUntil = _broken.get(tier)
    if (brokenUntil && brokenUntil > now) continue

    // Language support check (skip silently if model list unknown)
    const supported = models.get(model)
    if (supported && supported.size > 0 && !supported.has(lang)) {
      const key = `${tier}:${model}:${lang}`
      if (!_skippedLog.has(key)) { _skippedLog.add(key); console.log(`[TTS] skip tier=${tier} model=${model} lang=${lang}: unsupported`) }
      continue
    }

    const cacheKey = `${text}|${voice}|${model}|${lang}`
    const cached = _cache.get(cacheKey)
    if (cached) {
      res.writeHead(200, { 'Content-Type': 'audio/mpeg', 'Cache-Control': 'private, max-age=3600', 'X-TTS-Tier': String(tier) })
      res.end(Buffer.from(cached))
      return
    }

    const ttsBody = JSON.stringify({
      text: text.trim(),
      model_id: model,
      language_code: lang,
      voice_settings: { stability: 0.5, similarity_boost: 0.75 },
      output_format: 'mp3_44100_128',
    })

    const ctrl = new AbortController()
    const timeout = setTimeout(() => ctrl.abort(), 6_000)

    try {
      const upstream = await fetch(`${EL}/text-to-speech/${voice}/stream`, {
        method: 'POST',
        headers: { 'xi-api-key': apiKey, 'Content-Type': 'application/json', Accept: 'audio/mpeg' },
        body: ttsBody,
        signal: ctrl.signal,
      })
      clearTimeout(timeout)

      if (!upstream.ok) {
        const errBody = await upstream.text().catch(() => '')
        if (errBody.toLowerCase().includes('model does not support this language')) {
          console.log(`[TTS] tier=${tier} lang=${lang}: model unsupported`)
        } else {
          console.log(`[TTS] tier=${tier} lang=${lang}: HTTP ${upstream.status}`)
          _broken.set(tier, now + 60_000)
        }
        upstream.body?.cancel()
        continue
      }

      if (!upstream.body) {
        console.log(`[TTS] tier=${tier} lang=${lang}: no body`)
        _broken.set(tier, now + 60_000)
        continue
      }

      // Buffer response so we can cache and detect empty audio
      const reader = upstream.body.getReader()
      const parts: Uint8Array[] = []
      for (;;) { const { done, value } = await reader.read(); if (done) break; if (value) parts.push(value) }

      const totalLen = parts.reduce((s, p) => s + p.byteLength, 0)
      if (totalLen === 0) {
        console.log(`[TTS] tier=${tier} lang=${lang}: empty audio`)
        _broken.set(tier, now + 60_000)
        continue
      }

      const buf = new Uint8Array(totalLen)
      let off = 0; for (const p of parts) { buf.set(p, off); off += p.byteLength }
      const ab = buf.buffer

      if (_cache.size >= CACHE_MAX) _cache.delete(_cache.keys().next().value!)
      _cache.set(cacheKey, ab)

      console.log(`[TTS] tier=${tier} lang=${lang}`)
      res.writeHead(200, { 'Content-Type': 'audio/mpeg', 'Cache-Control': 'private, max-age=3600', 'X-TTS-Tier': String(tier) })
      res.end(Buffer.from(ab))
      return
    } catch (e) {
      clearTimeout(timeout)
      console.log(`[TTS] tier=${tier} lang=${lang}: ${(e as Error).name === 'AbortError' ? 'timeout' : 'error'}`)
      _broken.set(tier, now + 60_000)
    }
  }

  res.writeHead(503).end(JSON.stringify({ error: 'All TTS tiers failed' }))
}
