import { useState, useEffect, useRef, useCallback } from 'react'

import * as api from '../../api'
import { storage } from '../../storage'
import { getActiveEnv } from '../../config'
import type { SessionNode, SessionEnvelope, RequestLog } from '../../types'
import NodeRenderer, { FaceScanLoader, type AnswerPayload } from './NodeRenderer'
import './Kiosk.css'

// ── Script detection — mirrors api/tts.ts detectLang ─────────────────────────
// Used for browser speechSynthesis fallback lang (en-IN / hi-IN / kn-IN)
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

// ── ElevenLabs TTS (server-proxied) ──────────────────────────────────────────
// ponytail: ArrayBuffer cache, capped at 50 entries — covers repeated messages, clears on reload
const _ttsCache = new Map<string, ArrayBuffer>()

function stripForTTS(text: string): string {
  return text
    .replace(/\*\*(.+?)\*\*/gs, '$1')
    .replace(/\*(.+?)\*/gs, '$1')
    .replace(/`(.+?)`/gs, '$1')
    .replace(/#{1,6} /g, '')
    .replace(/\[(.+?)\]\([^)]+\)/g, '$1')
    .replace(/[_~>]/g, '')
    .replace(/[\u{1F300}-\u{1FFFF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}]/gu, '')
    .trim()
}

// Split long text at sentence boundaries for sequential TTS chunks
function ttsChunks(text: string, maxLen = 400): string[] {
  if (text.length <= maxLen) return [text]
  const sentences = text.match(/[^.!?\n]+[.!?\n]*/g) ?? [text]
  const out: string[] = []
  let cur = ''
  for (const s of sentences) {
    if (cur.length + s.length > maxLen && cur) { out.push(cur.trim()); cur = s }
    else cur += s
  }
  if (cur.trim()) out.push(cur.trim())
  return out.length ? out : [text.slice(0, maxLen)]
}

// Debug helper: open DevTools console on the device and call window.__ttsDebug()
;(window as typeof window & { __ttsDebug?: () => void }).__ttsDebug = () => {
  const s = window.speechSynthesis
  console.log('voices:', s?.getVoices().length, '| speaking:', s?.speaking, '| paused:', s?.paused)
}

// iOS unlocks playback per <audio> element, only inside a user gesture. A fresh
// `new Audio()` created after an async fetch is NOT unlocked, so we keep one shared
// element, unlock it on the first tap, and reuse it for every TTS chunk.
const _ttsAudio: HTMLAudioElement | null = typeof Audio !== 'undefined' ? new Audio() : null
_ttsAudio?.setAttribute('playsinline', '')

function unlockAudio() {
  try {
    if (_ttsAudio) {
      _ttsAudio.onended = null
      _ttsAudio.onerror = null
      _ttsAudio.src = 'data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA'
      _ttsAudio.play().catch(() => {})
    }
  } catch { /* ignore */ }
  try {
    if (window.speechSynthesis) {
      const u = new SpeechSynthesisUtterance(' ')
      u.volume = 0
      window.speechSynthesis.speak(u)
    }
  } catch { /* ignore */ }
}

type Screen = 'welcome' | 'loading' | 'flow' | 'ended' | 'error'
type HistoryItem = { role: 'bot' | 'user'; text: string; imageUrl?: string; fileMime?: string; fileName?: string }

const IDLE_TIMEOUT_MS  = 150_000
const COUNTDOWN_START  = 30
const SCAN_FINISH_MS   = 1000
const ARC_CIRCUMFERENCE = 2 * Math.PI * 24

function answerText(a: AnswerPayload): string {
  if (a.type === 'text')   return a.value
  if (a.type === 'option') return a.label ?? '✓ Selected'
  return '📷 Photo captured'
}

export default function KioskScreen({ logs: _logs }: { logs: RequestLog[] }) {
  const [screen, setScreen]             = useState<Screen>('welcome')
  const [nodes, setNodes]               = useState<SessionNode[]>([])
  const [errorMsg, setErrorMsg]         = useState('')
  const [countdown, setCountdown]       = useState<number | null>(null)
  const [submitting, setSubmitting]     = useState(false)

  // typewriter + history
  const [history, setHistory]             = useState<HistoryItem[]>([])
  const [currentBotText, setCurrentBotText] = useState('')
  const [wordsShown, setWordsShown]       = useState(0)
  const [typewriterDone, setTypewriterDone] = useState(true)
  const [pendingFinal, setPendingFinal]   = useState(false)
  const [scanPhotoUrl, setScanPhotoUrl]   = useState<string | null>(null)
  const [scanDone, setScanDone]           = useState(false)
  const [endText, setEndText]             = useState('')
  const lastBotTextRef                    = useRef('')
  useEffect(() => { if (currentBotText) lastBotTextRef.current = currentBotText }, [currentBotText])
  const scanRef                           = useRef<string | null>(null)
  const scanFinishTimer                   = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => { scanRef.current = scanPhotoUrl }, [scanPhotoUrl])
  const clearScan = useCallback(() => {
    clearTimeout(scanFinishTimer.current)
    setScanPhotoUrl(null)
    setScanDone(false)
  }, [])

  const nodesGenRef      = useRef(0)
  const processedGenRef  = useRef(0)
  const historyEndRef    = useRef<HTMLDivElement>(null)
  const idempotencyKey   = useRef('')
  const pendingAnswer    = useRef<AnswerPayload | null>(null)

  const idleTimer           = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const countdownInterval   = useRef<ReturnType<typeof setInterval> | undefined>(undefined)
  const endResetTimer       = useRef<ReturnType<typeof setInterval> | undefined>(undefined)
  const countdownRef        = useRef(0)

  // TTS control refs — written by the TTS effect, read by stopTTS()
  const ttsAbortRef = useRef<AbortController | null>(null)
  const ttsAudioRef = useRef<HTMLAudioElement | null>(null)

  const stopTTS = useCallback(() => {
    ttsAbortRef.current?.abort()
    ttsAbortRef.current = null
    if (ttsAudioRef.current) {
      ttsAudioRef.current.pause()
      ttsAudioRef.current = null
    }
    window.speechSynthesis?.cancel()
  }, [])

  // ── Idle timer ───────────────────────────────────────────────────────────
  const clearCountdown = useCallback(() => {
    clearInterval(countdownInterval.current)
    setCountdown(null)
  }, [])

  const resetToWelcome = useCallback(async () => {
    clearInterval(endResetTimer.current)
    clearScan()
    clearCountdown()
    clearTimeout(idleTimer.current)
    stopTTS()
    const sess = storage.getSession()
    if (sess) {
      try { await api.deleteSession(sess.session_id, sess.api_key) } catch { /* best-effort */ }
      storage.clearSession()
    }
    setNodes([])
    setHistory(h => { h.forEach(i => i.imageUrl && URL.revokeObjectURL(i.imageUrl)); return [] })
    storage.clearHistory()
    setCurrentBotText('')
    setWordsShown(0)
    setTypewriterDone(true)
    setPendingFinal(false)
    setEndText('')
    setScreen('welcome')
  }, [clearCountdown, clearScan, stopTTS])

  const startCountdown = useCallback(() => {
    countdownRef.current = COUNTDOWN_START
    setCountdown(COUNTDOWN_START)
    countdownInterval.current = setInterval(() => {
      countdownRef.current -= 1
      setCountdown(countdownRef.current)
      if (countdownRef.current <= 0) {
        clearInterval(countdownInterval.current)
        resetToWelcome()
      }
    }, 1_000)
  }, [resetToWelcome])

  const resetIdleTimer = useCallback(() => {
    clearTimeout(idleTimer.current)
    clearCountdown()
    idleTimer.current = setTimeout(startCountdown, IDLE_TIMEOUT_MS - COUNTDOWN_START * 1_000)
  }, [clearCountdown, startCountdown])

  useEffect(() => {
    if (screen !== 'flow') {
      clearTimeout(idleTimer.current)
      clearCountdown()
      return
    }
    const events = ['pointerdown', 'keydown', 'touchstart']
    const handler = () => resetIdleTimer()
    events.forEach(e => window.addEventListener(e, handler, { passive: true }))
    resetIdleTimer()
    return () => {
      events.forEach(e => window.removeEventListener(e, handler))
      clearTimeout(idleTimer.current)
      clearCountdown()
    }
  }, [screen, resetIdleTimer, clearCountdown])

  // ── Unlock audio on first user gesture (iOS/iPad autoplay policy) ───────
  useEffect(() => {
    const events = ['touchend', 'pointerup', 'click'] as const
    events.forEach(e => window.addEventListener(e, unlockAudio, { once: true, passive: true }))
    return () => events.forEach(e => window.removeEventListener(e, unlockAudio))
  }, [])

  // ── Detect new bot messages when nodes change ────────────────────────────
  useEffect(() => {
    if (processedGenRef.current >= nodesGenRef.current) return
    processedGenRef.current = nodesGenRef.current
    const showNext = () => {
      if (!nodes.length) return
      const botText = nodes.flatMap(n => n.messages.map(m => m.text)).filter(Boolean).join('\n')
      if (botText) setCurrentBotText(botText)
      else setTypewriterDone(true)
      if (nodes.some(n => n.type === 'end')) setPendingFinal(true)
    }
    if (scanRef.current) {
      setScanDone(true)
      clearTimeout(scanFinishTimer.current)
      scanFinishTimer.current = setTimeout(() => {
        setScanPhotoUrl(null)
        setScanDone(false)
        showNext()
      }, SCAN_FINISH_MS)
      return
    }
    showNext()
  }, [nodes])
  useEffect(() => () => clearTimeout(scanFinishTimer.current), [])

  // ── Word-by-word reveal + ElevenLabs TTS (synced) ────────────────────────
  useEffect(() => {
    if (!currentBotText) return
    setWordsShown(0)
    setTypewriterDone(false)

    let cancelled = false
    let twTimer: ReturnType<typeof setTimeout> | null = null
    let started = false

    const words = splitWords(currentBotText)
    const startTypewriter = () => {
      if (started || cancelled) return
      started = true
      let i = 0
      const next = () => {
        if (cancelled) return
        i++
        setWordsShown(i)
        if (i >= words.length) { setTypewriterDone(true); return }
        twTimer = setTimeout(next, wordDelay(words[i - 1]))
      }
      next()
    }

    const speakWithBrowser = (text: string) => {
      if (cancelled) return
      if (!window.speechSynthesis) { startTypewriter(); return }
      const synth = window.speechSynthesis
      synth.cancel()
      // iOS drops an utterance spoken immediately after cancel() — wait 100ms
      setTimeout(() => {
        if (cancelled) return
        const voices = synth.getVoices()
        const script = detectLang(text)
        const langTag = script === 'hi' ? 'hi-IN' : script === 'kn' ? 'kn-IN' : 'en-IN'
        const best = script === 'en'
          ? (voices.find(v => /samantha/i.test(v.name))
              ?? voices.find(v => v.localService && /en[-_](IN|US)/i.test(v.lang))
              ?? voices.find(v => /en/i.test(v.lang)))
          : (voices.find(v => v.lang.startsWith(langTag.split('-')[0]))
              ?? voices.find(v => /en/i.test(v.lang)))
        const utt = new SpeechSynthesisUtterance(text)
        utt.rate = 0.95
        utt.lang = langTag
        if (best) utt.voice = best
        synth.speak(utt)
        if (synth.paused) synth.resume()
      }, 100)
      startTypewriter()
    }

    const stripped = stripForTTS(currentBotText)
    const chunks = ttsChunks(stripped)

    const ctrl = new AbortController()
    ttsAbortRef.current = ctrl
    // 15s fetch timeout — ElevenLabs cold-start can be slow; 6s caused false aborts
    const fetchTimeout = setTimeout(() => { console.warn('[TTS] fetch timeout'); ctrl.abort() }, 15_000)

    /**
     * Play a blob URL and resolve when audio FINISHES (for sequential chunks).
     * onStart fires as soon as playback begins — used to kick off the typewriter in sync.
     */
    const playUrl = (url: string, onStart?: () => void): Promise<boolean> =>
      new Promise(resolve => {
        if (cancelled || ctrl.signal.aborted) { URL.revokeObjectURL(url); resolve(false); return }
        // Reuse the gesture-unlocked shared element (required on iOS/Safari)
        const audio = _ttsAudio ?? new Audio()
        audio.src = url
        ttsAudioRef.current = audio
        const done = (ok: boolean) => {
          URL.revokeObjectURL(url)
          if (ttsAudioRef.current === audio) ttsAudioRef.current = null
          resolve(ok)
        }
        audio.onended = () => done(true)
        audio.onerror  = () => { console.warn('[TTS] audio element error', audio.error?.code, audio.error?.message); done(false) }
        audio.play()
          .then(() => onStart?.())   // typewriter fires the moment audio starts
          .catch(e => { console.warn('[TTS] play() rejected:', (e as Error).name, (e as Error).message); done(false) })
      })

    const playChunk = async (text: string, onStart?: () => void): Promise<boolean> => {
      if (cancelled || ctrl.signal.aborted) return false

      const cached = _ttsCache.get(text)
      if (cached) {
        const url = URL.createObjectURL(new Blob([cached], { type: 'audio/mpeg' }))
        return playUrl(url, onStart)
      }

      try {
        const sess = storage.getSession()
        const ttsHeaders: Record<string, string> = { 'Content-Type': 'application/json' }
        if (sess) {
          ttsHeaders['X-Session-Id'] = sess.session_id
          ttsHeaders['X-Api-Key'] = sess.api_key
          ttsHeaders['X-User-Id'] = sess.user_id || storage.getUserId()
          ttsHeaders['X-Env'] = getActiveEnv()
        }
        const kioskToken = import.meta.env.VITE_KIOSK_TTS_SECRET as string | undefined
        if (kioskToken) ttsHeaders['X-Kiosk-Token'] = kioskToken
        const r = await fetch('/api/tts', {
          method: 'POST',
          headers: ttsHeaders,
          body: JSON.stringify({ text }),
          signal: ctrl.signal,
        })
        clearTimeout(fetchTimeout)
        if (cancelled) return false
        if (!r.ok) {
          console.warn('[TTS] /api/tts', r.status, await r.text().catch(() => ''))
          return false
        }
        const buf = await r.arrayBuffer()
        if (cancelled || ctrl.signal.aborted) return false

        if (_ttsCache.size >= 50) { const k = _ttsCache.keys().next().value!; _ttsCache.delete(k) }
        _ttsCache.set(text, buf)

        const url = URL.createObjectURL(new Blob([buf], { type: 'audio/mpeg' }))
        return playUrl(url, onStart)
      } catch (e) {
        clearTimeout(fetchTimeout)
        if ((e as Error).name !== 'AbortError') console.error('[TTS]', e)
        return false
      }
    }

    ;(async () => {
      // Pass startTypewriter as onStart → fires the instant audio begins, keeping voice+text in sync
      const ok = await playChunk(chunks[0], startTypewriter)
      if (!ok && !cancelled) { console.warn('[TTS] ElevenLabs failed → browser voice fallback'); speakWithBrowser(stripped); return }
      if (!ok) return
      // Remaining chunks play sequentially (each awaits previous chunk's onended)
      for (let i = 1; i < chunks.length && !cancelled; i++) {
        await playChunk(chunks[i])
      }
    })()

    return () => {
      cancelled = true
      clearTimeout(fetchTimeout)
      ctrl.abort()
      ttsAbortRef.current = null
      if (twTimer) clearTimeout(twTimer)
      if (ttsAudioRef.current) {
        ttsAudioRef.current.pause()
        ttsAudioRef.current.onended = null
        ttsAudioRef.current.onerror = null
        ttsAudioRef.current = null
      }
      window.speechSynthesis?.cancel()
    }
  }, [currentBotText])

  // ── Scroll history panel to bottom ──────────────────────────────────────
  useEffect(() => {
    const t = setTimeout(() => historyEndRef.current?.scrollIntoView({ behavior: 'smooth' }), 50)
    return () => clearTimeout(t)
  }, [history, currentBotText])

  // ── Trigger end after typewriter finishes ────────────────────────────────
  const triggerEnded = useCallback(() => {
    setEndText(lastBotTextRef.current)
    setScreen('ended')
    let n = COUNTDOWN_START
    setCountdown(n)
    endResetTimer.current = setInterval(() => {
      n -= 1
      setCountdown(n)
      if (n <= 0) {
        clearInterval(endResetTimer.current)
        storage.clearSession()
        setNodes([])
        setHistory(h => { h.forEach(i => i.imageUrl && URL.revokeObjectURL(i.imageUrl)); return [] })
        storage.clearHistory()
        setCurrentBotText('')
        setWordsShown(0)
        setCountdown(null)
        setScreen('welcome')
      }
    }, 1_000)
  }, [])

  useEffect(() => () => clearInterval(endResetTimer.current), [])

  const END_MESSAGE_DELAY_MS = 1200

  useEffect(() => {
    if (typewriterDone && pendingFinal) {
      const t = setTimeout(() => {
        setPendingFinal(false)
        triggerEnded()
      }, END_MESSAGE_DELAY_MS)
      return () => clearTimeout(t)
    }
  }, [typewriterDone, pendingFinal, triggerEnded])

  // ── On mount: restore session ────────────────────────────────────────────
  useEffect(() => {
    const sess = storage.getSession()
    if (!sess) return
    ;(async () => {
      setScreen('loading')
      try {
        const envelope = await api.getSession(sess.session_id, sess.api_key)
        nodesGenRef.current++
        setNodes(envelope.nodes)
        setHistory(storage.getHistory())
        setScreen('flow')
      } catch (err: unknown) {
        storage.clearSession()
        const code = (err as { error_code?: string }).error_code
        if (code !== 'session_expired') { /* fall through */ }
        setScreen('welcome')
      }
    })()
  }, [])

  // ── Start flow ───────────────────────────────────────────────────────────
  const startFlow = useCallback(async () => {
    const apiKey = storage.getApiKey()
    const flowId = storage.getFlowId()
    if (!apiKey || !flowId) {
      setErrorMsg('Missing API key or flow ID. Configure them in the Admin panel.')
      setScreen('error')
      return
    }
    clearScan()
    lastBotTextRef.current = ''
    setEndText('')
    setScreen('loading')
    setHistory([])
    storage.clearHistory()
    setCurrentBotText('')
    setWordsShown(0)
    setTypewriterDone(true)
    setPendingFinal(false)
    try {
      const envelope = await api.startFlow(flowId, apiKey)
      storage.setSession({
        session_id: envelope.session_id,
        api_key: apiKey,
        user_id: storage.getUserId(),
        flow_id: flowId,
        expires_at: envelope.expires_at,
      })
      nodesGenRef.current++
      setNodes(envelope.nodes)
      setScreen('flow')
      if (envelope.is_final) setPendingFinal(true)
    } catch (err: unknown) {
      setErrorMsg(extractMessage(err))
      setScreen('error')
    }
  }, [clearScan])

  // ── Send answer ──────────────────────────────────────────────────────────
  const sendAnswer = useCallback(async (answer: AnswerPayload, key: string, retry = 0) => {
    const sess = storage.getSession()
    if (!sess) { setScreen('welcome'); return }

    setSubmitting(true)
    try {
      let envelope
      if (answer.type === 'file') {
        envelope = await api.uploadFile(sess.session_id, sess.api_key, answer.file, key)
      } else {
        const input =
          answer.type === 'option'
            ? { type: 'option' as const, option_id: answer.option_id }
            : { type: 'text' as const, value: answer.value }
        envelope = await api.sendMessage(sess.session_id, sess.api_key, input, key)
      }

      nodesGenRef.current++
      setNodes(envelope.nodes)
      if (envelope.is_final) setPendingFinal(true)
    } catch (err: unknown) {
      const code   = (err as { error_code?: string }).error_code
      const status = (err as { status?: number }).status

      if ((status === 409 || code === 'duplicate_request') && retry < 2) {
        setTimeout(() => sendAnswer(answer, key, retry + 1), 500)
        return
      }
      clearScan()
      if (code === 'file_too_large' || code === 'invalid_file') {
        setNodes(prev => {
          if (!prev.length) return prev
          const last = prev[prev.length - 1]
          return [...prev.slice(0, -1), { ...last, error: { code: code ?? 'file_too_large', message: extractMessage(err) } }]
        })
        setTypewriterDone(true)
        clearScan()
        return
      }
      if (code === 'invalid_option_id') {
        setErrorMsg("Invalid option — please restart.")
        setHistory(h => { h.forEach(i => i.imageUrl && URL.revokeObjectURL(i.imageUrl)); return [] })
        setScreen('error')
        return
      }
      if (code === 'session_expired' || code === 'session_ended' || status === 404) {
        storage.clearSession()
        setHistory(h => { h.forEach(i => i.imageUrl && URL.revokeObjectURL(i.imageUrl)); return [] })
        setScreen('welcome')
        return
      }
      if (code === 'engine_error') {
        storage.clearSession()
        triggerEnded()
        return
      }
      setErrorMsg(extractMessage(err))
      setHistory(h => { h.forEach(i => i.imageUrl && URL.revokeObjectURL(i.imageUrl)); return [] })
      setScreen('error')
    } finally {
      setSubmitting(false)
    }
  }, [triggerEnded, clearScan])

  // ── Session moved on without a tap here (file uploaded from the phone) ─────
  const onAdvance = useCallback((env: SessionEnvelope) => {
    const botEntry = currentBotText ? { role: 'bot' as const, text: currentBotText } : null
    setHistory(h => {
      const updated = [...h, ...(botEntry ? [botEntry] : []), { role: 'user' as const, text: 'File uploaded from phone' }]
      storage.setHistory(updated)
      return updated
    })
    setCurrentBotText('')
    setWordsShown(0)
    setTypewriterDone(false)
    nodesGenRef.current++
    setNodes(env.nodes)
    if (env.is_final) setPendingFinal(true)
  }, [currentBotText])

  // ── Active input node ────────────────────────────────────────────────────
  const activeInputNode = nodes
    .slice()
    .reverse()
    .find(n => ['question_text', 'question_options', 'question_capture'].includes(n.type)) ?? null

  const onAnswer = useCallback((answer: AnswerPayload) => {
    stopTTS()
    const botEntry = currentBotText ? { role: 'bot' as const, text: currentBotText } : null
    const fileUrl  = answer.type === 'file' ? (answer.previewUrl ?? URL.createObjectURL(answer.file)) : undefined
    const fileMime = answer.type === 'file' ? answer.file.type : undefined
    const fileName = answer.type === 'file' ? answer.file.name : undefined
    const userEntry = { role: 'user' as const, text: answerText(answer), imageUrl: fileUrl, fileMime, fileName }
    setHistory(h => {
      const updated = [...h, ...(botEntry ? [botEntry] : []), userEntry]
      storage.setHistory(updated)
      return updated
    })
    const ct = activeInputNode?.input?.capture_type
    const isFaceCapture = activeInputNode?.type === 'question_capture' && !!ct && ct !== 'file' && ct !== 'id'
    setScanPhotoUrl(answer.type === 'file' && isFaceCapture ? (fileUrl ?? null) : null)
    setCurrentBotText('')
    setWordsShown(0)
    setTypewriterDone(false)
    idempotencyKey.current = crypto.randomUUID()
    pendingAnswer.current = answer
    sendAnswer(answer, idempotencyKey.current)
  }, [currentBotText, sendAnswer, activeInputNode, stopTTS])

  const isIdle = countdown !== null && screen === 'flow'

  // ── Render ───────────────────────────────────────────────────────────────
  return (
    <div className={`kiosk-screen${isIdle ? ' is-idle' : ''}`} role="main">

      {/* progress bar */}
      {(screen === 'loading' || submitting) && <div className="kiosk-progress" />}

      {/* Start new session — visible mid-flow so staff can reset for next user */}
      {(screen === 'flow' || screen === 'ended' || screen === 'error') && (
        <button className="kiosk-reset-btn" onClick={resetToWelcome} title="Start new session">
          <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14">
            <path fillRule="evenodd" d="M15.312 11.424a5.5 5.5 0 0 1-9.201 2.466l-.312-.311h2.433a.75.75 0 0 0 0-1.5H5.05a.75.75 0 0 0-.75.75v3.182a.75.75 0 0 0 1.5 0v-1.59l.311.311a7 7 0 0 0 11.712-3.138.75.75 0 0 0-1.511-.37Zm-9.624-6.848a5.5 5.5 0 0 1 9.2-2.466l.313.311h-2.433a.75.75 0 0 0 0 1.5h3.182a.75.75 0 0 0 .75-.75V.75a.75.75 0 0 0-1.5 0v1.59l-.311-.311A7 7 0 0 0 4.177 5.166a.75.75 0 0 0 1.511.41Z" clipRule="evenodd" />
          </svg>
          New Session
        </button>
      )}

      {/* ── screens ── */}

      {screen === 'welcome' && (
        <div className="kiosk-welcome">
          {/* Bilingual: Kannada primary, English secondary under each line */}
          <div className="welcome-card">
            <h1 className="welcome-headline" lang="kn">ಸರ್ಕಾರಿ ವೈದ್ಯಕೀಯ<br />ಆಸ್ಪತ್ರೆಗೆ ಸ್ವಾಗತ.</h1>
            <p className="welcome-headline-en" lang="en">Welcome to the Government Medical Hospital.</p>
            <button className="kiosk-begin-btn" onClick={() => { unlockAudio(); startFlow() }} aria-label="ಚೆಕ್-ಇನ್ ಪ್ರಾರಂಭಿಸಿ / Start check-in">
              <TouchIcon />
            </button>
          </div>
        </div>
      )}

      {screen === 'loading' && (
        <div className="kiosk-loading">
          <div className="kiosk-dots">
            <span /><span /><span />
          </div>
        </div>
      )}

      {screen === 'flow' && (
        <div className="kiosk-flow">
          {/* ── main content ── */}
          <div className="kiosk-main">
            <div className="kiosk-stage">
              {currentBotText && (
                <div className="typewriter-wrap">
                  <p className="typewriter-text" aria-label={currentBotText}>
                    {splitWords(currentBotText).map((w, i) =>
                      w === '\n'
                        ? <br key={i} aria-hidden="true" />
                        : <span key={i} aria-hidden="true">
                            <span className={`tw-word${i < wordsShown ? ' is-in' : ''}`}>{w}</span>{' '}
                          </span>
                    )}
                  </p>
                </div>
              )}
              {!currentBotText && scanPhotoUrl && <FaceScanLoader photoUrl={scanPhotoUrl} done={scanDone} />}
              {submitting && !currentBotText && !scanPhotoUrl && (
                <div className="kiosk-dots">
                  <span /><span /><span />
                </div>
              )}
            </div>

            {typewriterDone && activeInputNode && !pendingFinal && (
              <NodeRenderer
                node={activeInputNode}
                onAnswer={onAnswer}
                onAdvance={onAdvance}
                onMicStart={stopTTS}
                disabled={submitting}
                lang={detectLang(currentBotText)}
              />
            )}
          </div>

          {/* ── history panel (right side, always visible) ── */}
          <aside className="kiosk-hist-panel" aria-label="Conversation history">
            <div className="hist-panel-header">History</div>
            {history.length === 0 && !currentBotText && (
              <p className="hist-panel-empty">Your conversation will appear here.</p>
            )}
            {history.map((item, i) => (
              <div key={i} className={`h-item h-${item.role}${item.imageUrl ? ' h-has-photo' : ''}`}>
                {item.imageUrl && item.fileMime?.startsWith('image/')
                  ? <div className="h-photo-wrap">
                      <img className="h-photo" src={item.imageUrl} alt="" />
                      <a className="h-photo-download" href={item.imageUrl}
                        download={item.fileName ?? 'capture.jpg'} aria-label="Download photo">
                        <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16">
                          <path d="M10 3a.75.75 0 0 1 .75.75v7.19l2.47-2.47a.75.75 0 1 1 1.06 1.06l-3.75 3.75a.75.75 0 0 1-1.06 0L5.72 9.53a.75.75 0 0 1 1.06-1.06l2.47 2.47V3.75A.75.75 0 0 1 10 3ZM3.75 15a.75.75 0 0 0 0 1.5h12.5a.75.75 0 0 0 0-1.5H3.75Z"/>
                        </svg>
                      </a>
                    </div>
                  : item.imageUrl && item.fileMime?.startsWith('video/')
                    ? <video className="h-video" src={item.imageUrl} controls playsInline />
                    : item.imageUrl && item.fileMime?.startsWith('audio/')
                      ? <audio className="h-audio" src={item.imageUrl} controls />
                      : item.imageUrl && item.fileMime === 'application/pdf'
                        ? <iframe className="h-pdf" src={item.imageUrl} title="PDF preview" />
                        : item.fileMime
                          ? <span className="h-file-badge">📎 {item.fileName || item.text}</span>
                          : item.text}
              </div>
            ))}
            {/* Live bot message — appears word-by-word as it's spoken */}
            {currentBotText && (
              <div className="h-item h-bot h-live" aria-live="polite">
                {splitWords(currentBotText)
                  .slice(0, wordsShown)
                  .filter(w => w !== '\n')
                  .join(' ')}
              </div>
            )}
            <div ref={historyEndRef} />
          </aside>
        </div>
      )}

      {screen === 'ended' && (
        <div className="kiosk-end">
          <svg className="end-check-svg" viewBox="0 0 52 52">
            <circle className="end-check-circle" cx="26" cy="26" r="25" />
            <path className="end-check-path" d="M14 27 L22 35 L38 17" />
          </svg>
          <p className="end-headline">Thank you!</p>
          {endText
            ? <p className="end-message">{endText}</p>
            : <p className="end-sub">Your check-in is complete.</p>}
          {countdown !== null && (
            <div className="end-arc-wrap" aria-label={`Resetting in ${countdown}s`}>
              <svg className="end-arc-svg" viewBox="0 0 56 56">
                <circle className="end-arc-track" cx="28" cy="28" r="24" />
                <circle
                  className="end-arc-fill"
                  cx="28" cy="28" r="24"
                  strokeDasharray={ARC_CIRCUMFERENCE}
                  strokeDashoffset={ARC_CIRCUMFERENCE * (1 - countdown / COUNTDOWN_START)}
                />
              </svg>
              <span className="end-arc-num">{countdown}</span>
            </div>
          )}
          <button type="button" className="end-session-btn" onClick={resetToWelcome}>
            End session
          </button>
        </div>
      )}

      {screen === 'error' && (
        <div className="kiosk-error">
          <span className="error-icon" aria-hidden="true">⚠</span>
          <p className="error-message">{errorMsg}</p>
          <div className="k-error-actions">
            <button className="k-primary-btn" onClick={startFlow}>Try Again</button>
            <button className="k-ghost-btn"   onClick={resetToWelcome}>Start Over</button>
          </div>
        </div>
      )}

      {/* idle overlay — full screen */}
      {isIdle && (
        <div className="kiosk-idle-overlay" role="alertdialog" aria-live="assertive">
          <p className="kiosk-idle-title">Still there?</p>
          <p className="kiosk-idle-sub">Your session will reset in</p>
          <div className="kiosk-idle-count">{countdown}</div>
          <button className="kiosk-idle-btn" onClick={resetIdleTimer}>
            I'm here
          </button>
        </div>
      )}
    </div>
  )
}

function extractMessage(err: unknown): string {
  if (err && typeof err === 'object') {
    const e = err as Record<string, unknown>
    if (typeof e.message === 'string') return e.message
  }
  return 'An unexpected error occurred. Please try again.'
}

// ── Word-by-word helpers ─────────────────────────────────────────────────────
function splitWords(text: string): string[] {
  const tokens: string[] = []
  for (const line of text.split('\n')) {
    if (tokens.length) tokens.push('\n')
    tokens.push(...line.trim().split(/\s+/).filter(Boolean))
  }
  return tokens
}

function wordDelay(word: string): number {
  return Math.min(420, Math.max(170, (word.length + 1) * 45))
}

// ── Touch icon ───────────────────────────────────────────────────────────────
function TouchIcon() {
  return (
    <span className="touch-icon" aria-hidden="true">
      <svg viewBox="30 30 132 158" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path className="touch-arc touch-arc-in" fill="#7AD7F0" d="M109.399 77.0547L101.019 78.8736C99.733 72.9481 96.2924 67.7443 91.4542 64.4071C86.6161 61.0698 80.7768 59.8725 75.2209 61.0785C69.6651 62.2845 64.8477 65.7951 61.8286 70.8378C58.8095 75.8806 57.836 82.0425 59.1222 87.9681L50.7428 89.787C48.9421 81.4912 50.305 72.8645 54.5317 65.8046C58.7585 58.7448 65.5028 53.83 73.281 52.1416C81.0593 50.4532 89.2343 52.1294 96.0076 56.8016C102.781 61.4737 107.598 68.7589 109.399 77.0547Z" />
        <path className="touch-arc touch-arc-out" fill="#ADE9FF" d="M126.601 73.3205L113.307 76.2063C111.263 66.7927 105.802 58.5247 98.1239 53.2212C90.446 47.9178 81.1805 46.0133 72.3656 47.9267C63.5508 49.8401 55.9088 55.4147 51.1206 63.4241C46.3325 71.4336 44.7906 81.2217 46.834 90.6354L33.5394 93.5212C30.6787 80.3421 32.8374 66.6386 39.5408 55.4254C46.2442 44.2122 56.943 36.4078 69.2838 33.729C81.6245 31.0502 94.5963 33.7165 105.345 41.1414C116.094 48.5662 123.74 60.1414 126.601 73.3205Z" />
        <path className="touch-hand" fill="#014073" d="M137.246 104.067C135.081 104.545 133.089 105.626 131.471 107.2C129.924 105.526 128.015 104.284 125.922 103.588C123.828 102.892 121.618 102.766 119.497 103.22C117.332 103.699 115.34 104.779 113.722 106.353C111.638 104.115 108.923 102.673 106.018 102.263C103.114 101.852 100.192 102.496 97.7292 104.092L92.6828 80.8439C91.9077 77.2731 89.8388 74.1362 86.9313 72.1234C84.0237 70.1106 80.5157 69.3867 77.1789 70.111C73.8421 70.8353 70.9499 72.9485 69.1385 75.9856C67.3272 79.0228 66.745 82.7351 67.5201 86.3059L78.3336 136.122L67.5007 131.331C64.9859 130.087 62.1815 129.739 59.5127 130.339C57.0159 130.874 54.746 132.192 52.9916 134.124C51.2373 136.056 50.0777 138.516 49.6604 141.191C49.243 143.866 49.5868 146.635 50.6479 149.146C51.709 151.657 53.4395 153.796 55.6195 155.292L96.2814 180.772C102.019 184.29 108.718 185.464 115.089 184.067L136.058 179.515C143.844 177.825 150.593 172.895 154.819 165.808C159.046 158.721 160.404 150.059 158.595 141.727L152.75 114.8C151.975 111.229 149.906 108.092 146.999 106.079C144.091 104.066 140.583 103.342 137.246 104.067ZM150.208 143.548C151.5 149.499 150.529 155.687 147.51 160.748C144.491 165.81 139.671 169.332 134.11 170.539L113.141 175.091C108.914 176.066 104.454 175.364 100.592 173.116L60.1396 147.591C59.1834 146.923 58.5017 145.89 58.2415 144.713C58.0605 143.88 58.1001 143.016 58.3556 142.218C58.6112 141.42 59.0727 140.72 59.6884 140.196C60.3041 139.672 61.0497 139.345 61.8416 139.251C62.6336 139.158 63.4406 139.301 64.1722 139.666L90.4231 151.356L75.9077 84.4853C75.6493 83.295 75.8434 82.0575 76.4472 81.0452C77.051 80.0328 78.015 79.3284 79.1273 79.087C80.2395 78.8455 81.4089 79.0868 82.3781 79.7577C83.3473 80.4287 84.0369 81.4743 84.2953 82.6646L95.0114 132.032L103.399 130.211L100.476 116.748C100.218 115.557 100.412 114.32 101.016 113.308C101.62 112.295 102.584 111.591 103.696 111.349C104.808 111.108 105.978 111.349 106.947 112.02C107.916 112.691 108.606 113.737 108.864 114.927L111.787 128.391L120.174 126.57L118.226 117.594C117.967 116.404 118.161 115.167 118.765 114.154C119.369 113.142 120.333 112.437 121.445 112.196C122.558 111.954 123.727 112.196 124.696 112.867C125.665 113.538 126.355 114.583 126.613 115.774L128.562 124.749L136.949 122.929L135.975 118.441C135.717 117.251 135.911 116.013 136.515 115.001C137.118 113.988 138.082 113.284 139.195 113.043C140.307 112.801 141.476 113.042 142.445 113.713C143.415 114.384 144.104 115.43 144.363 116.62L150.208 143.548Z" />
      </svg>
    </span>
  )
}
