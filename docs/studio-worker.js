"use strict";

const scope = new URL(self.registration.scope);
const cachePrefix = `zomi-speech:${scope.pathname}:`;
const cacheName = `${cachePrefix}studio-v2`;
const pageUrl = new URL("index.html", scope);
const resources = [
  "index.html",
  "manifest.webmanifest",
  "site.css",
  "site.js",
  "recorder.js",
  "assets/pilot-prompts.json",
  "assets/training-steps.svg",
  "assets/zogam.webp",
  "assets/zri-logo.webp",
  "assets/zomi-speech-192.png",
  "assets/zomi-speech-512.png",
].map(path => new URL(path, scope).href);
const publicFiles = new Set(resources);

self.addEventListener("install", event => {
  event.waitUntil(caches.open(cacheName).then(cache => cache.addAll(
    resources.map(url => new Request(url, { cache: "reload" })),
  )));
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const oldCaches = (await caches.keys()).filter(name =>
      name.startsWith(cachePrefix) && name !== cacheName);
    await Promise.all(oldCaches.map(name => caches.delete(name)));
    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== scope.origin) return;
  const mainPage = request.mode === "navigate" &&
    (url.pathname === scope.pathname || url.pathname === pageUrl.pathname);
  if (!mainPage && !publicFiles.has(url.href)) return;

  // Fetch releases as usual online. Keep one matching public shell for offline use.
  // Audio, credentials, receipts and upload requests never enter this cache.
  event.respondWith(fetch(request).catch(async error => {
    const cache = await caches.open(cacheName);
    const cached = await cache.match(mainPage ? pageUrl.href : request);
    if (!cached) throw error;
    return cached;
  }));
});
