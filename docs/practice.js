"use strict";

function makePracticeWav(index) {
  const rate = 16000;
  const seconds = 4 + index % 4;
  const frequency = 300 + index * 27;
  const frames = rate * seconds;
  const buffer = new ArrayBuffer(44 + frames * 2);
  const wav = new DataView(buffer);
  function textAt(offset, text) {
    for (let i = 0; i < text.length; i++) wav.setUint8(offset + i, text.charCodeAt(i));
  }
  textAt(0, "RIFF");
  wav.setUint32(4, buffer.byteLength - 8, true);
  textAt(8, "WAVEfmt ");
  wav.setUint32(16, 16, true);
  wav.setUint16(20, 1, true);
  wav.setUint16(22, 1, true);
  wav.setUint32(24, rate, true);
  wav.setUint32(28, rate * 2, true);
  wav.setUint16(32, 2, true);
  wav.setUint16(34, 16, true);
  textAt(36, "data");
  wav.setUint32(40, frames * 2, true);
  const fade = rate / 50;
  for (let frame = 0; frame < frames; frame++) {
    const phase = frame % rate - rate / 4;
    const envelope = Math.max(0, Math.min(phase, rate * 3 / 8 - phase, fade)) / fade;
    const level = Math.round(3500 * envelope * Math.sin(2 * Math.PI * frequency * phase / rate));
    wav.setInt16(44 + frame * 2, level, true);
  }
  return {wav: new Blob([buffer], {type: "audio/wav"}), seconds};
}

const selector = document.querySelector("#sample-clip");
const prepareSample = document.querySelector("#prepare-sample");
const sampleAudio = document.querySelector("#sample-audio");
const saveSample = document.querySelector("#save-sample");
const sampleReady = document.querySelector("#sample-ready");
const sampleStatus = document.querySelector("#sample-status");
let sampleUrl;

for (let index = 0; index < 10; index++) {
  const id = `pilot-s0${Math.floor(index / 5) + 1}-0${index % 5 + 1}`;
  selector.add(new Option(id, id));
}

function clearSample() {
  sampleAudio.pause();
  sampleAudio.removeAttribute("src");
  sampleAudio.load();
  saveSample.removeAttribute("href");
  if (sampleUrl) URL.revokeObjectURL(sampleUrl);
  sampleUrl = undefined;
  sampleReady.hidden = true;
}

selector.addEventListener("change", () => {
  clearSample();
  sampleStatus.textContent = "Load this sample to play it or save a WAV file.";
});

prepareSample.addEventListener("click", () => {
  clearSample();
  const {wav, seconds} = makePracticeWav(selector.selectedIndex);
  sampleUrl = URL.createObjectURL(wav);
  sampleAudio.src = sampleUrl;
  saveSample.href = sampleUrl;
  saveSample.download = `DEMO-${selector.value}.wav`;
  sampleReady.hidden = false;
  sampleStatus.textContent = `${selector.value} loaded. Synthetic test tone, ${seconds} seconds.`;
});
