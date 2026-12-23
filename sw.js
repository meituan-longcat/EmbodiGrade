// Limit interception to this version of the public launch film. All other
// resources (including user-selected clips) use their normal browser path.
const filmURL = "https://pub-f668514292e448cd991d8b223aa87d26.r2.dev/assets/launch.mp4?v=ae24fe65";
const filmLength = 45447854;
const modified = "Sat, 19 Dec 2026 02:22:16 GMT";
const cacheName = "embodigrade-film-ae24fe651f20-v1";
const block = 1024 * 1024;
const parallel = 5;

self.addEventListener("activate", event => event.waitUntil((async () => {
  await self.clients.claim();
  await caches.delete("embodigrade-film-4069cd86a331-v1").catch(() => {});
})()));
self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET" || request.url !== filmURL || request.destination !== "video") return;
  const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.get("Range"));
  if (!range) return;
  const start = Number(range[1]);
  const end = range[2] ? Math.min(Number(range[2]), filmLength - 1) : filmLength - 1;
  if (end - start < 4096) return; // Includes Safari's initial two-byte probe.
  event.respondWith(streamFilm(request, start, end));
});

async function readBlock(cache, offset, size, signal) {
  const key = filmURL + "&part=" + offset;
  const hit = cache && await cache.match(key).catch(() => null);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(filmURL, {
    signal, credentials: "omit",
    headers: { Range: "bytes=" + offset + "-" + (offset + size - 1) }
  });
  if (res.status !== 206 || res.headers.get("Last-Modified") !== modified) {
    throw Error("Film changed or range unavailable");
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes.length !== size) throw Error("Incomplete range");
  // Quota exhaustion and private browsing must not prevent playback.
  if (cache) cache.put(key, new Response(bytes)).catch(() => {});
  return bytes;
}

// Deliver aligned blocks in order even when one connection is slow. Limit
// queued data to 10 MiB and stop prefetching immediately on cancellation.
async function streamFilm(request, start, end) {
  const cache = await caches.open(cacheName).catch(() => null);
  const abort = new AbortController();
  const queue = [];
  let offset = start - start % block;
  let pending = 0;
  function fill() {
    while (!abort.signal.aborted && pending < parallel && queue.length < 10 && offset <= end) {
      const pos = offset;
      // Use smaller blocks during the more demanding first part of the film.
      const size = Math.min(pos < 30 * block ? block / 2 : block, filmLength - pos);
      offset += size;
      if (offset <= start) continue;
      pending++;
      queue.push(readBlock(cache, pos, size, abort.signal)
        .then(bytes => ({pos, bytes}), error => ({error}))
        .finally(() => { pending--; fill(); }));
    }
  }
  fill();
  // A short head start smooths bursts without delaying slow connections indefinitely.
  if (!start) await Promise.race([queue[1], new Promise(resolve => setTimeout(resolve, 1400))]);
  if ((await queue[0]).error) {
    abort.abort();
    return fetch(request);
  }
  const body = new ReadableStream({
    async pull(controller) {
      const {pos, bytes, error} = await queue.shift();
      if (error) {
        abort.abort();
        controller.error(error);
        return;
      }
      controller.enqueue(bytes.subarray(Math.max(0, start - pos), end - pos + 1));
      fill();
      if (!queue.length) controller.close();
    },
    cancel() { abort.abort(); }
  });
  return new Response(body, {status: 206, headers: {
    "Content-Type": "video/mp4",
    "Accept-Ranges": "bytes",
    "Content-Range": "bytes " + start + "-" + end + "/" + filmLength,
    "Content-Length": String(end - start + 1)
  }});
}
