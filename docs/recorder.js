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

function showState(next) {
  state = next;
  record.hidden = next !== "ready";
  stop.hidden = next !== "recording";
  reset.hidden = !["review", "sent"].includes(next);
  form.hidden = !endpoint || next !== "review";
  settings.hidden = form.hidden;
  download.hidden = !["review", "sent"].includes(next);
  studio.dataset.state = next;
}

function releaseMicrophone() {
  media?.getTracks().forEach(track => track.stop());
  media = undefined;
  clearInterval(recordingTimer);
}

function clearRecording() {
  releaseMicrophone();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  recording = undefined;
  recordingId = undefined;
  playback.removeAttribute("src");
  playback.hidden = true;
  playback.load();
  download.removeAttribute("href");
  form.reset();
  timer.textContent = "0:00 / 0:20";
  showState("ready");
}

download.addEventListener("click", () => {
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
  download.download = `zomi-${recordingId.slice(0, 8)}.${extension}`;
  status.textContent = endpoint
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
  showState("requesting");
  status.textContent = "Allow microphone access when your browser asks.";
  try {
    media = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    if (state !== "requesting") {
      releaseMicrophone();
      return;
    }
    const formats = ["audio/mp4", "audio/webm;codecs=opus", "audio/ogg;codecs=opus"];
    const mimeType = formats.find(type => MediaRecorder.isTypeSupported(type));
    recorder = new MediaRecorder(media, mimeType ? { mimeType } : undefined);
    segments = [];
    recorder.addEventListener("dataavailable", event => {
      if (event.data.size) segments.push(event.data);
    });
    recorder.addEventListener("stop", () => {
      if (["recording", "stopping"].includes(state)) acceptRecording();
    }, { once: true });
    recorder.addEventListener("error", () => {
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
studio.querySelectorAll('[name="prompt-mode"]').forEach(button => {
  button.addEventListener("change", () => {
    prompt.textContent = prompts[button.value];
    prompt.lang = button.value === "read" ? "ctd" : "en";
  });
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopRecording();
});
window.addEventListener("pagehide", () => {
  state = "ready";
  releaseMicrophone();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!endpoint || !recording || state !== "review" || !consent.checked) return;
  showState("sending");
  status.textContent = "Sending your recording…";
  const request = new FormData();
  request.append("audio", recording, download.download);
  request.append("id", recordingId);
  request.append("consent", "zomi-speech-training-v1");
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
    if (!response.ok) throw new Error("Submission failed");
    const reply = await response.json();
    if (reply.receipt !== recordingId) throw new Error("Receipt could not be verified");
    showState("sent");
    status.textContent = `Recording received for review. Keep this receipt: ${reply.receipt}`;
    reset.focus();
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
  standalone.href = new URL(location.pathname, location.origin).href;
  standalone.hidden = false;
}
showState("ready");
