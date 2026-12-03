import type { IncomingMessage, ServerResponse } from 'node:http'

const EL = 'https://api.elevenlabs.io/v1'
const MAX_TEXT = 500

// Monika Sogam → Anika Customer Care (more natural Indian English)
const PRIMARY_VOICE   = 'EaBs7G1VibMrNAuz2Na7'
const FALLBACK_VOICE  = process.env.ELEVENLABS_FALLBACK_VOICE_ID ?? '90ipbRoKi4CpHXvKVtl0'

// Cached voice_id — survives warm starts, re-resolves on cold starts
let _voiceId: string | null = null

interface ELVoice {
  voice_id: string
  name: string
  labels?: Record<string, string>
}

async function resolveVoiceId(apiKey: string): Promise<string> {
  // Explicit env var always wins
  if (process.env.ELEVENLABS_VOICE_ID) return process.env.ELEVENLABS_VOICE_ID
  if (_voiceId) return _voiceId

  const h = { 'xi-api-key': apiKey }

  try {
    const r = await fetch(`${EL}/voices`, { headers: h })
    if (!r.ok) throw new Error(`voices ${r.status}`)
    const { voices } = (await r.json()) as { voices: ELVoice[] }
    const sorted = [...voices].sort((a, b) => a.voice_id.localeCompare(b.voice_id))

    // 1. Account voice with Indian-accented English label
    const indian = sorted.find(v =>
      v.labels?.accent?.toLowerCase().includes('indian') &&
      (!v.labels?.language || v.labels.language === 'en'),
    )
    if (indian) { _voiceId = indian.voice_id; console.log(`EL voice: "${indian.name}" ${indian.voice_id}`); return _voiceId }

    // 2. Any English account voice (more natural than unknown)
    const eng = sorted.find(v => !v.labels?.language || v.labels.language === 'en')
    if (eng) { _voiceId = eng.voice_id; console.log(`EL voice fallback: "${eng.name}" ${eng.voice_id}`); return _voiceId }

    // 3. Any account voice
    if (sorted.length) { _voiceId = sorted[0].voice_id; return _voiceId }
  } catch (e) {
    console.error('Voice resolution error:', e instanceof Error ? e.message : e)
  }

  // Hard-coded last resort: Monika Sogam (Indian English)
  return PRIMARY_VOICE
}

export default async function handler(req: IncomingMessage, res: ServerResponse) {
  if (req.method !== 'POST') { res.writeHead(405).end(); return }

  // Basic allowed-origin check (optional — set ALLOWED_ORIGIN to enforce)
  const origin = (req.headers['origin'] ?? req.headers['referer'] ?? '') as string
  const allowed = process.env.ALLOWED_ORIGIN
  if (allowed && !origin.startsWith(allowed)) { res.writeHead(403).end(); return }

  const apiKey = process.env.ELEVENLABS_API_KEY
  if (!apiKey) { res.writeHead(500).end(JSON.stringify({ error: 'TTS not configured' })); return }

  // Parse JSON body
  const chunks: Buffer[] = []
  for await (const chunk of req as AsyncIterable<Buffer>) chunks.push(chunk)
  let body: { text?: string; voiceId?: string; lang?: string }
  try { body = JSON.parse(Buffer.concat(chunks).toString()) } catch { res.writeHead(400).end(); return }

  const { text, voiceId, lang } = body
  if (!text || typeof text !== 'string' || !text.trim()) {
    res.writeHead(400).end(JSON.stringify({ error: 'text required' })); return
  }
  if (text.length > MAX_TEXT) {
    res.writeHead(400).end(JSON.stringify({ error: 'text too long' })); return
  }

  const model = process.env.ELEVENLABS_TTS_MODEL ?? 'eleven_flash_v2_5'
  const ttsBody = JSON.stringify({
    text: text.trim(),
    model_id: model,
    language_code: lang ?? 'en',
    voice_settings: { stability: 0.5, similarity_boost: 0.75 },
    output_format: 'mp3_44100_128',
  })

  async function tryVoice(vid: string) {
    return fetch(`${EL}/text-to-speech/${vid}/stream`, {
      method: 'POST',
      headers: { 'xi-api-key': apiKey!, 'Content-Type': 'application/json', Accept: 'audio/mpeg' },
      body: ttsBody,
    })
  }

  try {
    const primaryVid = voiceId ?? await resolveVoiceId(apiKey)
    let upstream = await tryVoice(primaryVid)

    // If primary voice fails (wrong plan / voice not found) retry with Anika
    if (!upstream.ok && primaryVid !== FALLBACK_VOICE) {
      console.warn(`TTS: primary voice ${primaryVid} returned ${upstream.status}, trying fallback ${FALLBACK_VOICE}`)
      upstream.body?.cancel()
      upstream = await tryVoice(FALLBACK_VOICE)
    }

    if (!upstream.ok) {
      const errText = await upstream.text()
      _voiceId = null  // reset so next cold start re-resolves
      res.writeHead(upstream.status, { 'Content-Type': 'application/json' })
        .end(JSON.stringify({ error: errText.slice(0, 200) }))
      return
    }

    res.writeHead(200, { 'Content-Type': 'audio/mpeg', 'Cache-Control': 'private, max-age=3600' })
    if (upstream.body) {
      const reader = upstream.body.getReader()
      for (;;) { const { done, value } = await reader.read(); if (done) break; res.write(Buffer.from(value)) }
    }
    res.end()
  } catch (e) {
    _voiceId = null
    console.error('TTS error:', e instanceof Error ? e.message : e)
    res.writeHead(500).end(JSON.stringify({ error: 'TTS failed' }))
  }
}
