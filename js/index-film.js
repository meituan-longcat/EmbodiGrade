"use strict";

const formatVideoTime = sec => {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const s = Math.floor(sec);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
};

async function registerFilmWorker() {
  if (!("serviceWorker" in navigator) || navigator.connection?.saveData) return;
  await navigator.serviceWorker.register("./sw.js");
  if (!navigator.serviceWorker.controller) {
    await new Promise(resolve => navigator.serviceWorker.addEventListener("controllerchange", resolve, {once: true}));
  }
}

// Launch film autoplay + custom seekable playback bar (no native scrim over subtitles)
const filmBox = $("film");
const film = document.querySelector("#film video");
const playFilm = $("play-film");
const unmuteFilm = $("unmute-film");
if (film && filmBox) {
  const toggleBtn = $("film-toggle");
  const curEl = $("film-cur");
  const durEl = $("film-dur");
  const scrub = $("film-scrub");
  const fillEl = $("film-fill");
  const bufEl = $("film-buf");
  const muteLabel = $("film-mute-label");
  const fsBtn = $("film-fs");
  let scrubbing = false, rafId = null;
  const directSource = film.querySelector("source[data-direct]");
  const directURL = directSource?.src || film.dataset.src;
  let sourceReady = !!directSource && matchMedia(directSource.media).matches;
  let wantsPlayback = true;
  let filmVisible = true;

  const syncProgress = () => {
    const dur = Number.isFinite(film.duration) && film.duration > 0 ? film.duration : 0;
    const cur = Math.min(dur || film.currentTime, Math.max(0, film.currentTime || 0));
    if (durEl && dur > 0) durEl.textContent = formatVideoTime(dur);
    if (!scrubbing) {
      const pct = dur > 0 ? (cur / dur) * 100 : 0;
      if (fillEl) fillEl.style.width = pct.toFixed(3) + "%";
      if (scrub) {
        scrub.value = String(Math.round(pct * 10));
        scrub.setAttribute("aria-valuetext", formatVideoTime(cur) + " of " + (durEl?.textContent || formatVideoTime(dur)));
      }
      if (curEl) curEl.textContent = formatVideoTime(cur);
    }
    if (bufEl && dur > 0 && film.buffered && film.buffered.length) {
      const end = film.buffered.end(film.buffered.length - 1);
      bufEl.style.width = Math.min(100, (end / dur) * 100).toFixed(2) + "%";
    }
  };

  const tick = () => {
    syncProgress();
    if (!film.paused && !film.ended) rafId = requestAnimationFrame(tick);
    else rafId = null;
  };

  const syncState = () => {
    const playing = !film.paused && !film.ended;
    filmBox.classList.toggle("is-playing", playing);
    if (playFilm) playFilm.hidden = playing;
    if (toggleBtn) toggleBtn.setAttribute("aria-label", playing ? "Pause video" : "Play video");
    if (unmuteFilm) {
      const soundOn = !film.muted && film.volume > 0;
      unmuteFilm.setAttribute("aria-pressed", String(soundOn));
      unmuteFilm.setAttribute("aria-label", soundOn ? "Mute video" : "Unmute video");
      if (muteLabel) muteLabel.textContent = soundOn ? "Mute" : "Unmute";
    }
    syncProgress();
    if (playing && !rafId) rafId = requestAnimationFrame(tick);
    if (!playing && rafId) { cancelAnimationFrame(rafId); rafId = null; }
  };

  const play = () => {
    wantsPlayback = true;
    film.play().catch(syncState);
  };
  const togglePlay = () => {
    if (film.paused || film.ended) return play();
    wantsPlayback = false;
    film.autoplay = false;
    film.pause();
  };

  film.addEventListener("click", togglePlay);
  if (playFilm) playFilm.onclick = play;
  if (toggleBtn) toggleBtn.onclick = togglePlay;
  if (unmuteFilm) {
    unmuteFilm.onclick = () => {
      film.muted = !film.muted;
      if (!film.muted) {
        film.volume = 1;
        if (film.paused) play();
      }
      syncState();
    };
  }
  if (scrub) {
    const applyScrub = () => {
      const dur = Number.isFinite(film.duration) && film.duration > 0 ? film.duration : 0;
      const pct = Number(scrub.value) / 10;
      if (fillEl) fillEl.style.width = pct.toFixed(3) + "%";
      if (dur > 0) {
        const target = (pct / 100) * dur;
        if (curEl) curEl.textContent = formatVideoTime(target);
        film.currentTime = target;
      }
    };
    scrub.addEventListener("pointerdown", () => { scrubbing = true; });
    scrub.addEventListener("input", () => { scrubbing = true; applyScrub(); });
    scrub.addEventListener("change", () => { applyScrub(); scrubbing = false; syncProgress(); });
    window.addEventListener("pointerup", () => { if (scrubbing) { scrubbing = false; syncProgress(); } });
  }
  if (fsBtn) {
    fsBtn.onclick = () => {
      if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
      else if (filmBox.requestFullscreen) filmBox.requestFullscreen().catch(() => {});
      else if (film.requestFullscreen) film.requestFullscreen().catch(() => {});
      else if (film.webkitEnterFullscreen) film.webkitEnterFullscreen();
    };
  }

  for (const ev of ["play", "playing", "pause", "ended", "volumechange"]) film.addEventListener(ev, syncState);
  for (const ev of ["loadedmetadata", "durationchange", "timeupdate", "progress", "seeked"]) film.addEventListener(ev, syncProgress);

  // Safari may defer inline playback until the video is ready and on screen.
  function syncFilmVisibility() {
    if (!sourceReady || !film.muted) return;
    if (document.hidden || !filmVisible) {
      if (!film.paused) film.pause();
    } else if (wantsPlayback && film.paused && !film.ended) {
      play();
    }
  }
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      filmVisible = entry.isIntersecting;
      syncFilmVisibility();
    }).observe(filmBox);
  }
  document.addEventListener("visibilitychange", syncFilmVisibility);
  window.addEventListener("pageshow", syncFilmVisibility);
  film.addEventListener("canplay", syncFilmVisibility, {once: true});
  film.playsInline = true;
  film.muted = film.defaultMuted = true;
  film.addEventListener("error", () => {
    // Recover from a decode error or a failed cached range with the direct AVC file.
    if (!sourceReady || film.src === directURL || film.currentSrc === directURL) return;
    const position = film.currentTime;
    const resume = wantsPlayback && (film.muted || !film.paused);
    film.src = directURL;
    if (position) film.currentTime = position;
    if (resume && filmVisible && !document.hidden) film.play().catch(syncState);
  });
  if (sourceReady) {
    // Let touch browsers keep the native source they started parsing in HTML.
    syncFilmVisibility();
    syncState();
  } else {
    const worker = registerFilmWorker().catch(() => {});
    Promise.race([worker, new Promise(resolve => setTimeout(resolve, 400))]).then(() => {
      film.autoplay = wantsPlayback && filmVisible && !document.hidden;
      film.src = navigator.connection?.saveData ? directURL : film.dataset.src;
      sourceReady = true;
      syncFilmVisibility();
      syncState();
    });
  }
}
