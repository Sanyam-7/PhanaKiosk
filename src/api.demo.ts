// DEMO MODE ONLY (npm run demo) — stands in for Conversive's API with a sample
// check-in conversation so the UI can be clicked through without an API key.
// `npm run dev` does not use this file; it still talks to the real API.
import type { SessionEnvelope, SessionNode, ApiChannel, RequestLog } from './types'

type LogCallback = (log: RequestLog) => void
let _logCallback: LogCallback = () => {}
export function setLogCallback(cb: LogCallback) { _logCallback = cb }
void _logCallback

// Demo runs on its own port, so these dummy values never reach the real app's storage.
try {
  if (!localStorage.getItem('api_harness_apikey')) localStorage.setItem('api_harness_apikey', 'demo')
  if (!localStorage.getItem('api_harness_flowid')) localStorage.setItem('api_harness_flowid', 'demo')
} catch { /* storage unavailable */ }

const wait = (ms: number) => new Promise(r => setTimeout(r, ms))

const msg = (id: string, text: string): SessionNode => ({
  schema_version: 1, node_id: id, type: 'message', messages: [{ text }], input: null, is_final: false,
})

const STEPS: SessionNode[][] = [
  [
    msg('m0', 'Hello! I can help you check in today.'),
    {
      schema_version: 1, node_id: 'q_reason', type: 'question_options', is_final: false,
      messages: [{ text: 'What brings you here?' }],
      input: { options: [
        { id: 'consult', label: 'See a doctor', description: 'Book or continue a consultation' },
        { id: 'appt', label: 'I have an appointment', description: null },
        { id: 'visit', label: 'Visit a patient', description: null },
        { id: 'bill', label: 'Billing and payments', description: null },
      ] },
    },
  ],
  [{
    schema_version: 1, node_id: 'q_face', type: 'question_capture', is_final: false,
    messages: [{ text: 'Please look at the camera so I can find your record.' }],
    input: { capture_type: 'face', consent_text: null, instructions: null, max_attempts: 3 },
  }],
  [{
    schema_version: 1, node_id: 'q_otp', type: 'question_text', is_final: false,
    messages: [{ text: 'I need to confirm it is you. Please enter the last 4 digits of your phone number.' }],
    input: { inbound_type: 'otp' },
  }],
  [{
    schema_version: 1, node_id: 'q_id', type: 'question_capture', is_final: false,
    messages: [{ text: 'Thank you. Now please hold your ID card in front of the camera.' }],
    input: { capture_type: 'id', consent_text: null, instructions: null, max_attempts: 3 },
  }],
  [{
    schema_version: 1, node_id: 'q_dept', type: 'question_options', is_final: false,
    messages: [{ text: 'Which department would you like to visit?' }],
    input: { options: [
      'General Medicine', 'Orthopaedics', 'Cardiology', 'Paediatrics', 'Gynaecology',
      'ENT', 'Dermatology', 'Ophthalmology', 'Neurology', 'Dental',
    ].map((label, i) => ({ id: `d${i}`, label, description: null as string | null }))
      .concat({ id: 'help', label: 'Help me decide', description: 'Not sure? Tell me what is wrong and I will suggest one' }) },
  }],
  [{
    schema_version: 1, node_id: 'q_symptoms', type: 'question_text', is_final: false,
    messages: [{ text: 'In a few words, what problem are you facing today?' }],
    input: { inbound_type: 'text', validation: { min_length: 3, max_length: 200 } },
  }],
  [{
    schema_version: 1, node_id: 'q_file', type: 'question_capture', is_final: false,
    messages: [{ text: 'If you have a referral letter or an old prescription, please upload it.' }],
    input: { capture_type: 'file', accepted_types: ['image/*', 'application/pdf'], max_file_size_mb: 10 },
  }],
  [{
    schema_version: 1, node_id: 'end', type: 'end', is_final: true,
    messages: [{ text: 'You are all set. Your token number is A-24. Please wait near Counter 3.' }],
    input: null,
  }],
]

let step = 0
const envelope = (nodes: SessionNode[], final = false): SessionEnvelope => ({
  schema_version: 1, session_id: 'demo-session', session_status: final ? 'ended' : 'active',
  language: 'en', expires_at: new Date(Date.now() + 3600_000).toISOString(), nodes, is_final: final,
})
const current = () => envelope(STEPS[step], step === STEPS.length - 1)

export async function startFlow(_flowId: string, _apiKey: string, _opts: unknown = {}) {
  await wait(600); step = 0; started = true; uploadChecks = 0; return current()
}
export async function sendMessage(_s: string, _k: string, _input: unknown, _i: string) {
  await wait(700); step = Math.min(step + 1, STEPS.length - 1); return current()
}
export async function uploadFile(_s: string, _k: string, _f: File, _i: string) {
  // face check takes a moment on the real server too; long enough here to see the scanning loader
  await wait(STEPS[step][0]?.node_id === 'q_face' ? 4500 : 900)
  step = Math.min(step + 1, STEPS.length - 1); return current()
}
// getSession is used in two ways:
//  - right after the page opens, to resume a half-finished session: the sample can't do that,
//    so it reports the session as expired and the kiosk starts at the welcome screen;
//  - while the file step waits for an upload from the phone: the sample pretends the phone
//    upload arrives on the 2nd check (about 6 seconds).
let started = false
let uploadChecks = 0
export async function getSession(_s: string, _k: string): Promise<SessionEnvelope> {
  await wait(100)
  if (!started) throw Object.assign(new Error('Session expired'), { status: 404, error_code: 'session_expired' })
  if (STEPS[step][0]?.node_id === 'q_file') {
    uploadChecks++
    if (uploadChecks >= 2) { uploadChecks = 0; step = Math.min(step + 1, STEPS.length - 1) }
  }
  return current()
}
export async function deleteSession(_s: string, _k: string) { step = 0 }
export async function listChannels(_apiKey: string, _flowId?: string): Promise<{ channels: ApiChannel[] }> {
  return { channels: [] }
}
export async function createChannel(_apiKey: string, flowId: string): Promise<ApiChannel> {
  const now = new Date().toISOString()
  return { _id: 'demo', flow_id: flowId, web_id: 'demo', rate_limit_rpm: 60, session_ttl_seconds: 3600, created_at: now, updated_at: now }
}
