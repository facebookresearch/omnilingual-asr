"use strict";

const studio = document.querySelector("#recording-studio");
const record = studio.querySelector("#record-voice");
const stop = studio.querySelector("#stop-voice");
const reset = studio.querySelector("#redo-voice");
const playback = studio.querySelector("#voice-playback");
const timer = studio.querySelector("#voice-timer");
const status = studio.querySelector("#voice-status");
const download = studio.querySelector("#save-voice");
const send = studio.querySelector("#send-voice");
const consent = studio.querySelector("#voice-consent");
const form = studio.querySelector("#voice-form");
const settings = studio.querySelector("#voice-permissions");
const prompt = studio.querySelector("#voice-prompt");
const offlineNotice = studio.querySelector("#voice-offline");
const receipt = studio.querySelector("#voice-receipt");
const trainingConsent = studio.querySelector("#training-consent-text");
const evaluationConsent = studio.querySelector("#evaluation-consent-text");
const pilotReceiptNote = studio.querySelector("#pilot-receipt-note");
const receiptCode = studio.querySelector("#voice-receipt-code");
const copyReceipt = studio.querySelector("#copy-voice-receipt");
const pilotCard = studio.querySelector("#pilot-clip");
const pilotTitle = studio.querySelector("#pilot-clip-title");
const leavePilot = studio.querySelector("#leave-pilot");
const promptPicker = studio.querySelector(".prompt-mode");
const promptOptions = studio.querySelectorAll('[name="prompt-mode"]');
const endpoint = studio.dataset.submissionUrl;
const publicKey = studio.dataset.submissionKey;
const prompts = {
  read: "Tuni-in huih a nung a, khua a vot hi.",
  speak: "In Zomi, describe one thing you did today.",
};
const maximumSeconds = 20;
let media;
let recorder;
let segments = [];
let previewUrl;
let recording;
let recordingId;
let started;
let recordingTimer;
let state = "ready";
let permissionRequest = 0;
let pilotPrompt;
let pilotSaveRequested = false;

function updateAvailability() {
  const offline = navigator.onLine === false;
  offlineNotice.hidden = !offline;
  send.disabled = offline || !consent.checked || state !== "review";
}

function showState(next) {
  state = next;
  record.hidden = next !== "ready";
  stop.hidden = next !== "recording";
  reset.hidden = !["review", "sent"].includes(next);
  form.hidden = !endpoint || next !== "review";
  settings.hidden = form.hidden;
  download.hidden = !["review", "sent"].includes(next);
  receipt.hidden = next !== "sent";
  pilotReceiptNote.hidden = !pilotPrompt;
  trainingConsent.hidden = Boolean(pilotPrompt);
  evaluationConsent.hidden = !pilotPrompt;
  pilotCard.hidden = !pilotPrompt;
  promptPicker.hidden = Boolean(pilotPrompt);
  leavePilot.hidden = !pilotPrompt || next !== "ready";
  promptOptions.forEach(option => { option.disabled = next !== "ready"; });
  studio.dataset.state = next;
  updateAvailability();
}

function releaseMicrophone() {
  media?.getTracks().forEach(track => track.stop());
  media = undefined;
  clearInterval(recordingTimer);
}

function clearRecording() {
  permissionRequest++;
  releaseMicrophone();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  recording = undefined;
  recordingId = undefined;
  pilotSaveRequested = false;
  playback.removeAttribute("src");
  playback.hidden = true;
  playback.load();
  download.removeAttribute("href");
  form.reset();
  receiptCode.value = "";
  timer.textContent = "0:00 / 0:20";
  showState("ready");
}

download.addEventListener("click", () => {
  if (pilotPrompt && state === "review") {
    pilotSaveRequested = true;
    status.textContent = "Check that your file was saved, then open the next assigned prompt.";
    return;
  }
  status.textContent = "Your browser is saving this recording to your device.";
});

function stopRecording() {
  if (state !== "recording") return;
  showState("stopping");
  clearInterval(recordingTimer);
  if (recorder.state !== "inactive") recorder.stop();
}

function acceptRecording() {
  releaseMicrophone();
  const type = recorder.mimeType || segments[0]?.type;
  const extension = {
    "audio/webm": "webm", "audio/mp4": "m4a", "audio/ogg": "ogg",
    "audio/aac": "aac", "audio/wav": "wav",
  }[(type || "").split(";")[0].toLowerCase()];
  const clip = new Blob(segments, { type });
  segments = [];
  if (!clip.size || clip.size > 4 * 1024 * 1024 || !extension) {
    showState("ready");
    status.textContent = "We couldn’t prepare this clip. Try recording again in a supported browser.";
    return;
  }
  recording = clip;
  recordingId = crypto.randomUUID();
  previewUrl = URL.createObjectURL(recording);
  playback.src = previewUrl;
  playback.hidden = false;
  download.href = previewUrl;
  const clipName = pilotPrompt?.clip_id || `zomi-${recordingId.slice(0, 8)}`;
  download.download = `${clipName}.${extension}`;
  status.textContent = pilotPrompt
    ? "Listen to your pilot recording. You can send it for evaluation or save a copy."
    : endpoint
    ? "Play your recording. When it sounds right, review the permission below and send it."
    : "Play your recording. Save a copy to keep it on your device.";
  showState("review");
  reset.focus();
}

record.addEventListener("click", async () => {
  if (state !== "ready") return;
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !window.crypto?.randomUUID) {
    status.textContent = "Open this guide in a current browser over HTTPS to use the microphone.";
    return;
  }
  const request = ++permissionRequest;
  showState("requesting");
  status.textContent = "Allow microphone access when your browser asks.";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    if (request !== permissionRequest) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    media = stream;
    const formats = ["audio/mp4", "audio/webm;codecs=opus", "audio/ogg;codecs=opus"];
    const mimeType = formats.find(type => MediaRecorder.isTypeSupported(type));
    recorder = new MediaRecorder(media, mimeType ? { mimeType } : undefined);
    segments = [];
    recorder.addEventListener("dataavailable", event => {
      if (request === permissionRequest && event.data.size) segments.push(event.data);
    });
    recorder.addEventListener("stop", () => {
      if (request === permissionRequest && ["recording", "stopping"].includes(state)) acceptRecording();
    }, { once: true });
    recorder.addEventListener("error", () => {
      if (request !== permissionRequest) return;
      clearRecording();
      status.textContent = "Recording stopped unexpectedly. Tap Record again to retry.";
    }, { once: true });
    recorder.start();
    started = performance.now();
    showState("recording");
    stop.focus();
    status.textContent = "Recording. Speak in Zomi, then tap Stop.";
    recordingTimer = setInterval(() => {
      const seconds = Math.min(maximumSeconds, Math.floor((performance.now() - started) / 1000));
      timer.textContent = `0:${String(seconds).padStart(2, "0")} / 0:20`;
      if (seconds === maximumSeconds) stopRecording();
    }, 120);
  } catch (error) {
    if (request !== permissionRequest) return;
    clearRecording();
    status.textContent = error.name === "NotAllowedError"
      ? "Microphone access was denied. Check your browser permissions or open the guide directly."
      : "We couldn’t start the microphone. Check that it is connected and try again.";
    record.focus();
  }
});

stop.addEventListener("click", stopRecording);
reset.addEventListener("click", () => {
  clearRecording();
  status.textContent = "Ready for a new recording.";
  record.focus();
});
promptOptions.forEach(button => {
  button.addEventListener("change", () => {
    prompt.textContent = prompts[button.value];
    prompt.lang = button.value === "read" ? "ctd" : "en";
  });
});
studio.addEventListener("pilot-prompt", event => {
  const next = event.detail;
  if (!/^pilot-s(?:0[1-9]|1[0-2])-0[1-5]$/.test(next?.clip_id) ||
      !["read", "speak"].includes(next.mode) || typeof next.prompt !== "string") return;
  const canChange = state === "ready" || state === "sent" || (state === "review" && pilotSaveRequested);
  if (canChange) {
    pilotPrompt = next;
    clearRecording();
    pilotTitle.textContent = `Pilot clip ${next.clip_id}`;
    prompt.textContent = next.prompt;
    prompt.lang = next.mode === "read" ? "ctd" : "en";
    status.textContent = "Pilot prompt ready. Tap Record when you’re ready to speak.";
    record.focus();
  } else {
    status.textContent = "Save or finish the current clip. Tap Record again to start a different prompt.";
    status.focus();
  }
  studio.scrollIntoView();
});
leavePilot.addEventListener("click", () => {
  if (state !== "ready") return;
  pilotPrompt = undefined;
  const mode = studio.querySelector('[name="prompt-mode"]:checked').value;
  prompt.textContent = prompts[mode];
  prompt.lang = mode === "read" ? "ctd" : "en";
  showState("ready");
  status.textContent = "Ready for a general recording.";
  record.focus();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopRecording();
});
window.addEventListener("pagehide", () => {
  if (state === "requesting" || state === "recording" || state === "stopping") {
    clearRecording();
    status.textContent = "Ready for a new recording.";
  }
});
window.addEventListener("online", updateAvailability);
window.addEventListener("offline", updateAvailability);
consent.addEventListener("change", updateAvailability);
copyReceipt.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(receiptCode.value);
    status.textContent = "Receipt copied.";
  } catch {
    receiptCode.focus();
    receiptCode.select();
    status.textContent = "Receipt selected. Copy it from the field.";
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!endpoint || !recording || state !== "review" || !consent.checked || navigator.onLine === false) return;
  showState("sending");
  status.textContent = "Sending your recording…";
  const request = new FormData();
  request.append("audio", recording, download.download);
  request.append("id", recordingId);
  request.append("consent", pilotPrompt ? "zomi-speech-evaluation-v1" : "zomi-speech-training-v1");
  if (pilotPrompt) request.append("pilot_clip_id", pilotPrompt.clip_id);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30000);
  try {
    const headers = publicKey ? {
      apikey: publicKey,
      Authorization: `Bearer ${publicKey}`,
    } : {};
    const response = await fetch(endpoint, {
      method: "POST", body: request, headers, signal: controller.signal,
    });
    if (!response.ok) {
      if (response.status === 429) {
        showState("review");
        status.textContent = "The studio is receiving many clips. Save yours or try again later.";
        send.focus();
        return;
      }
      throw new Error("Submission failed");
    }
    const reply = await response.json();
    if (reply.receipt !== recordingId) throw new Error("Receipt could not be verified");
    receiptCode.value = reply.receipt;
    showState("sent");
    status.textContent = "Recording received for review.";
    copyReceipt.focus();
  } catch {
    showState("review");
    status.textContent = "We couldn’t confirm delivery. Try again or save a copy to your device.";
    send.focus();
  } finally {
    clearTimeout(timeout);
  }
});

if (location.hostname.endsWith(".hf.space") && window.top !== window.self) {
  const standalone = studio.querySelector("#open-direct");
  standalone.href = new URL(location.pathname + location.search + location.hash, location.origin).href;
  standalone.hidden = false;
}
showState("ready");

// The same service worker can run at the Pages project path or the Space root.
if (window.top === window.self && navigator.serviceWorker) {
  navigator.serviceWorker.register("./studio-worker.js").catch(() => {
    // Recording and sending also work without offline caching.
  });
}
