# Phana Kiosk

Hospital check-in kiosk built with React + TypeScript + Vite.

## ElevenLabs TTS / STT

Copy `.env.example` to `.env` and fill in your key:

```
ELEVENLABS_API_KEY=your_key_here
```

**Language detection** — the server (`/api/tts`) auto-detects the script from the text:
- Kannada characters (U+0C80–U+0CFF) → `kn`, lang tag `kn-IN`
- Devanagari characters (U+0900–U+097F) → `hi`, lang tag `hi-IN`
- Otherwise → `en`, lang tag `en-IN`

**TTS fallback chain** (server-side tiers 0–2, client-side tiers 3–4):

| Tier | Voice | Model | Env var |
|------|-------|-------|---------|
| 0 | `ELEVENLABS_VOICE_ID` (Monika) | `ELEVENLABS_TTS_MODEL` | primary |
| 1 | `ELEVENLABS_VOICE_ID` (Monika) | `ELEVENLABS_TTS_MODEL_FALLBACK` | — |
| 2 | `ELEVENLABS_VOICE_ID_FALLBACK` (Anika) | `ELEVENLABS_TTS_MODEL` | — |
| 3 | — | browser `speechSynthesis` (en-IN / hi-IN / kn-IN) | — |
| 4 | — | typewriter only | — |

A tier is skipped if its ElevenLabs model doesn't list the detected language (checked once at cold start). Failed tiers are circuit-broken for 60 s. The response header `X-TTS-Tier` shows which tier served the audio.

**STT** — ElevenLabs Scribe auto-detects the language. No language code is sent. If Scribe returns an error the mic shows "Voice isn't available, please type" and the text field remains active.

## Development

```
npm run dev    # Vite dev server + local TTS/STT middleware (uses .env)
npm run build  # TypeScript check + Vite build
npm run demo   # Demo mode — no API key required
```

---

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the Oxlint configuration

If you are developing a production application, we recommend enabling type-aware lint rules by installing `oxlint-tsgolint` and editing `.oxlintrc.json`:

```json
{
  "$schema": "./node_modules/oxlint/configuration_schema.json",
  "plugins": ["react", "typescript", "oxc"],
  "options": {
    "typeAware": true
  },
  "rules": {
    "react/rules-of-hooks": "error",
    "react/only-export-components": ["warn", { "allowConstantExport": true }]
  }
}
```

See the [Oxlint rules documentation](https://oxc.rs/docs/guide/usage/linter/rules) for the full list of rules and categories.
