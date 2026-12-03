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
