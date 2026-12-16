const API = Deno.env.get("SUPABASE_URL")!;
const SERVER_KEY = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
const TRAIN_CONSENT = "zomi-speech-training-v1";
const EVAL_CONSENT = "zomi-speech-evaluation-v1";
const pilotPattern = /^pilot-s(?:0[1-9]|1[0-2])-0[1-5]$/;
const MAX_AUDIO_BYTES = 4 * 1024 * 1024;
const MAX_REQUEST_BYTES = MAX_AUDIO_BYTES + 16384;
const BUCKET = "zomi-speech-intake";
const origins = new Set([
  "https://disciplesian.github.io",
  "https://zomilanguage-zomi-speech.static.hf.space",
  "https://zomilanguage-zomi-speech.hf.space",
]);
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const service = { apikey: SERVER_KEY, Authorization: `Bearer ${SERVER_KEY}` };

async function formWithinLimit(request: Request): Promise<FormData> {
  const reader = request.body?.getReader();
  if (!reader) throw new Error("Missing body");
  const parts: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MAX_REQUEST_BYTES) {
        await reader.cancel();
        throw new RangeError("Request too large");
      }
      parts.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const body = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    body.set(part, offset);
    offset += part.byteLength;
  }
  return new Response(body, {
    headers: { "Content-Type": request.headers.get("content-type") ?? "" },
  }).formData();
}

function audioExtension(mime: string, data: Uint8Array): string | undefined {
  const text = (start: number, end: number) =>
    String.fromCharCode(...data.subarray(start, end));
  if (mime === "audio/mp4" && text(4, 8) === "ftyp") return "m4a";
  if (mime === "audio/webm" && data[0] === 0x1a && data[1] === 0x45 &&
      data[2] === 0xdf && data[3] === 0xa3) return "webm";
  if (mime === "audio/ogg" && text(0, 4) === "OggS") return "ogg";
  if (mime === "audio/aac" && data[0] === 0xff && (data[1] & 0xf6) === 0xf0) return "aac";
  if (mime === "audio/wav" && text(0, 4) === "RIFF" && text(8, 12) === "WAVE") return "wav";
}

Deno.serve(async (request) => {
  const origin = request.headers.get("origin") ?? "";
  const cors = origins.has(origin) ? {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "authorization, apikey, content-type",
  } : {};
  const headers = { ...cors, "Cache-Control": "no-store", Vary: "Origin" };
  const reply = (status: number, body: Record<string, string>) =>
    Response.json(body, { status, headers });

  if (!origins.has(origin)) return reply(403, { error: "Unsupported origin" });
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers });
  if (request.method !== "POST") return reply(405, { error: "Use POST" });
  if (!request.headers.get("content-type")?.startsWith("multipart/form-data;")) {
    return reply(415, { error: "Expected a recording form" });
  }

  let form: FormData;
  try {
    form = await formWithinLimit(request);
  } catch (error) {
    return reply(error instanceof RangeError ? 413 : 400, { error: "Invalid recording form" });
  }
  const clip = form.get("audio");
  const id = form.get("id");
  const consent = form.get("consent");
  const pilot = form.get("pilot_clip_id");
  const fields = [...form.keys()];
  const training = consent === TRAIN_CONSENT && pilot === null && fields.length === 3;
  const evaluation = consent === EVAL_CONSENT && typeof pilot === "string" &&
    pilotPattern.test(pilot) && fields.length === 4;
  if ((!training && !evaluation) || typeof id !== "string" || !uuid.test(id) ||
      !(clip instanceof File) ||
      clip.size < 24 || clip.size > MAX_AUDIO_BYTES) {
    return reply(400, { error: "Invalid recording or consent" });
  }
  const type = clip.type.toLowerCase().split(";")[0];
  const bytes = await clip.arrayBuffer();
  const extension = audioExtension(type, new Uint8Array(bytes, 0, 24));
  if (!extension) return reply(415, { error: "Unsupported audio format" });
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hash = Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("");
  const objectPath = `${id}.${extension}`;

  try {
    const reservation = await fetch(`${API}/rest/v1/rpc/reserve_zomi_speech_submission`, {
      method: "POST",
      headers: { ...service, "Content-Type": "application/json" },
      body: JSON.stringify({
        p_id: id, p_audio_sha256: hash, p_object_path: objectPath,
        p_mime_type: type, p_audio_bytes: clip.size,
        p_consent_version: consent, p_pilot_clip_id: pilot,
      }),
    });
    if (!reservation.ok) return reply(503, { error: "Intake is unavailable" });
    const state = await reservation.json();
    if (state === "received") return reply(200, { receipt: id });
    if (state === "limited") return reply(429, { error: "Try again later" });
    if (state === "conflict") return reply(409, { error: "Recording ID already in use" });
    if (state !== "reserved") return reply(503, { error: "Intake is unavailable" });

    // A retry can only resume the same content and object path.
    const stored = await fetch(`${API}/storage/v1/object/${BUCKET}/${objectPath}`, {
      method: "POST",
      headers: { ...service, "Content-Type": type, "x-upsert": "true" },
      body: bytes,
    });
    if (!stored.ok) return reply(503, { error: "Recording could not be stored" });
    const receipt = await fetch(
      `${API}/rest/v1/zomi_speech_submissions?id=eq.${id}&received_at=is.null`,
      {
        method: "PATCH",
        headers: { ...service, "Content-Type": "application/json" },
        body: JSON.stringify({ received_at: new Date().toISOString() }),
      },
    );
    if (!receipt.ok) return reply(503, { error: "Recording receipt could not be saved" });
    return reply(201, { receipt: id });
  } catch {
    return reply(503, { error: "Intake is unavailable" });
  }
});
