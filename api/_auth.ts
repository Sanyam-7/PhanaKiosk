import type { IncomingMessage, ServerResponse } from 'node:http'

// ponytail: simple Map, TTL-based — session count on a kiosk is small, no LRU needed
const cache = new Map<string, { ok: boolean; until: number }>()

/**
 * Two-layer gate:
 *   B) KIOSK_TTS_SECRET header check   — blocks cold endpoint abuse
 *   A) Conversive session validation   — ensures an active flow session exists
 *
 * Returns true if the request is allowed, false if it wrote a 4xx/5xx response.
 */
export async function authenticate(req: IncomingMessage, res: ServerResponse): Promise<boolean> {
  // ── Option B: shared secret ──────────────────────────────────────────────
  const secret = process.env.KIOSK_TTS_SECRET
  if (secret && req.headers['x-kiosk-token'] !== secret) {
    res.writeHead(403).end(JSON.stringify({ error: 'forbidden' }))
    return false
  }

  // ── Option A: Conversive session validation ──────────────────────────────
  const sid = req.headers['x-session-id'] as string | undefined
  const key = req.headers['x-api-key']   as string | undefined
  if (!sid || !key) {
    res.writeHead(403).end(JSON.stringify({ error: 'session required' }))
    return false
  }

  const ck  = `${sid}:${key}`
  const hit = cache.get(ck)
  if (hit && Date.now() < hit.until) {
    if (!hit.ok) { res.writeHead(403).end(JSON.stringify({ error: 'invalid session' })); return false }
    return true
  }

  const base = process.env.CONV_API_BASE ?? 'https://qa-api.txtbox.in'
  try {
    const r = await fetch(`${base}/v2/guided-conv/flow-session/${sid}`, {
      headers: { apiKey: key },
    })

    // Evict stale entries if the cache grows (shouldn't happen on a kiosk)
    if (cache.size > 500) {
      const now = Date.now()
      for (const [k, v] of cache) if (v.until < now) cache.delete(k)
    }
    cache.set(ck, { ok: r.ok, until: Date.now() + 60_000 })

    if (!r.ok) { res.writeHead(403).end(JSON.stringify({ error: 'invalid session' })); return false }
    return true
  } catch {
    // Conversive unreachable — fail open in dev so local testing isn't blocked
    if (process.env.NODE_ENV !== 'production') return true
    res.writeHead(503).end(JSON.stringify({ error: 'auth unavailable' }))
    return false
  }
}
