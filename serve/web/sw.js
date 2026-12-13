"use strict";

const CACHE = "baro-shell-v8";  // v8: Fuse + Settings/Agent + Lab panels (web/feat/) and app.js events; a new name drops the cached older shell
const DATA = "/web/settings-data.json";  // network-first: a new server binary must not show an old settings list
const SHELL = [
  "/",
  "/web/index.html",
  "/web/app.js",
  "/web/app.css",
  "/web/settings.js",
  "/web/settings.css",
  "/web/agent.js",
  "/web/agent.css",
  "/web/manifest.webmanifest",
  "/web/icons/icon.svg",
  "/web/feat/boot.js",
  "/web/feat/heatmap.js",
  "/web/feat/compare.js",
  "/web/feat/steer.js",
  "/web/feat/confidence.js",
  "/web/feat/feat.css",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE).then((cache) => cache.addAll(SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

// Cache-first for the app shell itself; everything else (the API) goes to
// the network, since it is per-server and per-request state, not shell.
self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname === DATA) {
    event.respondWith(
      fetch(req).then((res) => {
        if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((cache) => cache.put(DATA, copy)); }
        return res;
      }).catch(() => caches.match(DATA).then((cached) => cached || Response.error()))
    );
    return;
  }
  if (!SHELL.includes(url.pathname)) return;

  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((res) => {
        const copy = res.clone();
        caches.open(CACHE).then((cache) => cache.put(req, copy));
        return res;
      });
    })
  );
});
