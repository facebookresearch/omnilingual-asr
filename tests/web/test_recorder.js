"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");

const script = fs.readFileSync(
  require("node:path").join(__dirname, "../../docs/recorder.js"),
  "utf8"
);

class Element extends EventTarget {
  constructor() {
    super();
    this.dataset = {};
  }
  scrollIntoView() {}
  focus() {}
  load() {}
  reset() {}
  removeAttribute(name) { delete this[name]; }
}

function fixture({ denied = false, onSend, online = true } = {}) {
  const elements = new Map();
  const get = name => {
    if (!elements.has(name)) elements.set(name, new Element());
    return elements.get(name);
  };
  const studio = get("#recording-studio");
  studio.querySelector = get;
  studio.querySelectorAll = () => [];
  if (onSend) studio.dataset.submissionUrl = "https://example.org/intake";
  let stopped = 0;
  class Recorder extends EventTarget {
    static isTypeSupported(type) { return type === "audio/mp4"; }
    mimeType = "audio/mp4";
    start() { this.state = "recording"; }
    stop() {
      this.state = "inactive";
      const event = new Event("dataavailable");
      event.data = new Blob(["test clip"], { type: this.mimeType });
      this.dispatchEvent(event);
      this.dispatchEvent(new Event("stop"));
    }
  }
  const page = new Element();
  page.querySelector = get;
  const window = new Element();
  window.top = window.self = window;
  window.MediaRecorder = Recorder;
  window.crypto = { randomUUID: () => "a12be6c5-fd10-4980-bfef-65816d4355a1" };
  vm.runInNewContext(script, {
    document: page, window, navigator: { onLine: online, mediaDevices: { async getUserMedia() {
      if (denied) throw Object.assign(new Error(), { name: "NotAllowedError" });
      return { getTracks: () => [{ stop() { stopped++; } }] };
    } } },
    MediaRecorder: Recorder, Blob, URL, performance, crypto: window.crypto,
    FormData, AbortController, fetch: onSend, setInterval, clearInterval,
    setTimeout, clearTimeout, location: { hostname: "guide.example.org" },
  });
  return { get, countStopped: () => stopped };
}

async function click(node, event = "click") {
  node.dispatchEvent(new Event(event, { cancelable: true }));
  await new Promise(resolve => setImmediate(resolve));
}

test("records, releases the microphone, plays and saves locally, then resets", async () => {
  const { get, countStopped } = fixture();
  assert.equal(get("#voice-form").hidden, true);
  await click(get("#record-voice"));
  assert.equal(get("#stop-voice").hidden, false);
  await click(get("#stop-voice"));
  assert.equal(countStopped(), 1);
  assert.equal(get("#voice-playback").hidden, false);
  assert.match(get("#save-voice").download, /^zomi-.*\.m4a$/);
  assert.equal(get("#voice-form").hidden, true);
  await click(get("#redo-voice"));
  assert.equal(get("#voice-playback").hidden, true);
  assert.equal(get("#record-voice").hidden, false);
});

test("permission denial returns to Record with an explanation", async () => {
  const { get } = fixture({ denied: true });
  await click(get("#record-voice"));
  assert.equal(get("#record-voice").hidden, false);
  assert.match(get("#voice-status").textContent, /permission|denied/i);
});

test("configured intake requires consent and a verifiable receipt", async () => {
  let sends = 0;
  const { get } = fixture({ onSend: async (_endpoint, options) => {
    sends++;
    assert.equal(options.body.get("consent"), "zomi-speech-training-v1");
    assert.equal(options.body.get("audio").type, "audio/mp4");
    return { ok: true, json: async () => ({ receipt: options.body.get("id") }) };
  } });
  await click(get("#record-voice"));
  await click(get("#stop-voice"));
  assert.equal(get("#voice-form").hidden, false);
  await click(get("#voice-form"), "submit");
  assert.equal(sends, 0);
  get("#voice-consent").checked = true;
  await click(get("#voice-form"), "submit");
  assert.equal(sends, 1);
  assert.match(get("#voice-status").textContent, /Recording received/);
  assert.equal(get("#voice-form").hidden, true);
  assert.equal(get("#voice-receipt").hidden, false);
  assert.equal(get("#voice-receipt-code").value, "a12be6c5-fd10-4980-bfef-65816d4355a1");
  await click(get("#redo-voice"));
});

test("offline recording can be saved and will not attempt an upload", async () => {
  const { get } = fixture({ online: false, onSend: () => assert.fail("uploaded offline") });
  await click(get("#record-voice"));
  await click(get("#stop-voice"));
  assert.equal(get("#save-voice").hidden, false);
  assert.equal(get("#voice-offline").hidden, false);
  get("#voice-consent").checked = true;
  await click(get("#voice-consent"), "change");
  assert.equal(get("#send-voice").disabled, true);
  await click(get("#voice-form"), "submit");
  assert.equal(get("#voice-receipt").hidden, true);
});

test("an unverified receipt keeps playback and lets the speaker retry", async () => {
  const { get } = fixture({ onSend: async () => ({
    ok: true, json: async () => ({ receipt: "wrong-receipt" }),
  }) });
  await click(get("#record-voice"));
  await click(get("#stop-voice"));
  get("#voice-consent").checked = true;
  await click(get("#voice-form"), "submit");
  assert.equal(get("#voice-receipt").hidden, true);
  assert.equal(get("#voice-form").hidden, false);
  assert.equal(get("#save-voice").hidden, false);
  assert.match(get("#voice-status").textContent, /confirm delivery/);
});

test("evaluation prompts require evaluation consent and send their clip code", async () => {
  let submissions = 0;
  const { get } = fixture({ onSend: async (_endpoint, options) => {
    submissions++;
    assert.equal(options.body.get("consent"), "zomi-speech-evaluation-v1");
    assert.equal(options.body.get("pilot_clip_id"), "pilot-s01-01");
    return {ok: true, json: async () => ({receipt: options.body.get("id")})};
  } });
  const select = clip => get("#recording-studio").dispatchEvent(new CustomEvent("pilot-prompt", {
    detail: {clip_id: clip, mode: "read", prompt: "Ka lawm hi."},
  }));
  select("pilot-s01-01");
  assert.equal(get("#voice-prompt").textContent, "Ka lawm hi.");
  assert.equal(get("#voice-prompt").lang, "ctd");
  await click(get("#record-voice"));
  await click(get("#stop-voice"));
  assert.equal(get("#save-voice").download, "pilot-s01-01.m4a");
  assert.equal(get("#voice-form").hidden, false);
  assert.equal(get("#evaluation-consent-text").hidden, false);
  assert.equal(get("#training-consent-text").hidden, true);
  await click(get("#voice-form"), "submit");
  assert.equal(submissions, 0);
  select("pilot-s01-02");
  assert.equal(get("#pilot-clip-title").textContent, "Pilot clip pilot-s01-01");
  get("#voice-consent").checked = true;
  await click(get("#voice-form"), "submit");
  assert.equal(submissions, 1);
  assert.equal(get("#pilot-receipt-note").hidden, false);
  select("pilot-s01-02");
  assert.equal(get("#pilot-clip-title").textContent, "Pilot clip pilot-s01-02");
  assert.equal(get("#record-voice").hidden, false);
  assert.equal(get("#voice-playback").hidden, true);
});
