"use strict";

(() => {
  const root = $("icl");
  const options = [...root.querySelectorAll("[data-icl-task]")];
  const sourceButtons = root.querySelectorAll("[data-icl-source]");
  const preview = $("icl-demo");
  const previewImage = preview.querySelector("img");
  const inlinePlayer = $("icl-demo-player");
  const inlineVideo = $("icl-demo-video");
  if (inlineVideo) {
    inlineVideo.muted = inlineVideo.defaultMuted = inlineVideo.loop = inlineVideo.playsInline = true;
  }
  let inlineInView = false;
  let inlineUserPaused = false;
  const syncPausedClass = () => {
    if (inlinePlayer && inlineVideo) {
      inlinePlayer.classList.toggle("is-paused", Boolean(inlineUserPaused && inlineVideo.paused));
    }
  };
  const inlineControls = inlinePlayer && typeof setupSafetyControls === "function"
    ? setupSafetyControls(inlinePlayer, shouldPlay => {
        inlineUserPaused = !shouldPlay;
        syncPausedClass();
      })
    : null;
  const sources = {robot: "Robot skill", human: "First-person human"};
  let source = "human";
  let selected = 0;

  function clipFor(option, kind) {
    const other = kind === "robot" ? "human" : "robot";
    const number = option.dataset.iclTask + "-" + kind;
    return {
      title: option.dataset.title,
      source: sources[kind],
      scene: sources[kind],
      info: option.dataset[kind] + "\n\n" + option.dataset.summary,
      folder: "icl-lab",
      number,
      poster: "assets/icl-lab/" + number + ".jpg",
      alternate: {
        src: "assets/icl-lab/" + option.dataset.iclTask + "-" + other + ".mp4",
        caption: sources[other],
        info: option.dataset[other] + "\n\n" + option.dataset.summary,
        label: "Watch " + sources[other].toLowerCase() + " →",
        returnLabel: "Watch " + sources[kind].toLowerCase() + " →"
      }
    };
  }

  function loadInlineTask(task) {
    if (!inlinePlayer || !inlineVideo) return;
    const nextSrc = videoUrl("assets/icl-lab/" + task.number + ".mp4");
    inlineVideo.poster = task.poster;
    if (inlineVideo.getAttribute("src") !== nextSrc && inlineVideo.src !== nextSrc) {
      inlineVideo.src = nextSrc;
      inlineVideo.currentTime = 0;
    }
    inlineVideo.setAttribute("aria-label", task.title + " · " + task.source);
    preview.hidden = true;
    inlinePlayer.hidden = false;
  }

  function playInline(task) {
    if (!inlinePlayer || !inlineVideo) return;
    if (typeof film !== "undefined" && film) film.pause();
    loadInlineTask(task);
    if (inlineControls) inlineControls.play();
    else inlineVideo.play().catch(() => {});
  }

  function syncInlinePlayback() {
    if (!inlinePlayer || !inlineVideo) return;
    if (!inlineInView || document.hidden || dialog.open || inlineUserPaused) {
      inlineVideo.pause();
      inlineControls?.syncPlayback();
      return;
    }
    loadInlineTask(clipFor(options[selected], source));
    if (inlineControls) inlineControls.play();
    else inlineVideo.play().catch(() => {});
  }

  function select(index, kind) {
    selected = index;
    source = kind;
    const option = options[selected];
    options.forEach((button, i) => mark(button, i === selected));
    const task = clipFor(option, source);
    sourceButtons.forEach(button => mark(button, button.dataset.iclSource === source));
    previewImage.src = task.poster;
    previewImage.dataset.src = task.poster;
    preview.setAttribute("aria-label", "Play " + task.source.toLowerCase() + " demonstration");
    $("icl-demo-note").textContent = option.dataset[source];
    $("icl-task-title").textContent = task.title;
    $("icl-instruction").textContent = option.dataset.summary;
    const scene = $("icl-scene");
    scene.src = "assets/icl-lab/" + option.dataset.iclTask + "-scene.jpg";
    scene.alt = "Starting scene for " + task.title;
    const scenePrompt = $("icl-scene-prompt-text");
    if (scenePrompt) scenePrompt.textContent = option.dataset.summary;
    inlineUserPaused = false;
    syncPausedClass();
    playInline(task);
  }

  sourceButtons.forEach(button => {
    button.onclick = () => select(selected, button.dataset.iclSource);
  });
  options.forEach((button, i) => { button.onclick = () => select(i, source); });
  preview.onclick = () => {
    inlineUserPaused = false;
    playInline(clipFor(options[selected], source));
  };
  if (inlineVideo) {
    inlineVideo.addEventListener("play", syncPausedClass);
    inlineVideo.addEventListener("pause", syncPausedClass);
    inlineVideo.addEventListener("ended", syncPausedClass);
    inlineVideo.onclick = () => {
      if (inlineVideo.paused || inlineVideo.ended) {
        inlineUserPaused = false;
        if (inlineControls) inlineControls.play();
        else inlineVideo.play().catch(() => {});
      } else {
        inlineUserPaused = true;
        inlineVideo.pause();
        inlineControls?.syncPlayback();
      }
      syncPausedClass();
    };
  }
  previewImage.dataset.src = previewImage.getAttribute("src");

  if (inlinePlayer && inlineVideo) {
    loadInlineTask(clipFor(options[selected], source));
    const rect = inlinePlayer.getBoundingClientRect();
    inlineInView = rect.bottom > 0 && rect.top < window.innerHeight;
    new IntersectionObserver(([entry]) => {
      inlineInView = entry.isIntersecting;
      syncInlinePlayback();
    }, {threshold: 0.1}).observe(inlinePlayer);
    document.addEventListener("visibilitychange", syncInlinePlayback);
    syncInlinePlayback();
  }

  const grid = $("icl-grid");
  const viewport = grid.closest(".wall-viewport");
  const scroller = viewport.querySelector(".wall-scroller");
  const clone = viewport.querySelector(".wall-clone");
  const clone2 = clone.cloneNode(false);
  clone.after(clone2);
  const movie = document.createElement("video");
  movie.autoplay = movie.muted = movie.defaultMuted = movie.loop = movie.playsInline = true;
  movie.preload = "auto";
  movie.src = assetRoot + "icl-lab/wall.mp4";
  movie.setAttribute("aria-hidden", "true");
  movie.tabIndex = -1;
  movie.style.cssText = "position:absolute;width:1px;height:1px;opacity:0;pointer-events:none;left:0;top:0";
  viewport.append(movie);

  // The supplied atlas holds one column per task, with robot and human clips in two rows.
  const tiles = [grid, clone, clone2].flatMap(parent => options.flatMap((option, col) =>
    Object.keys(sources).map((kind, row) => {
      const task = clipFor(option, kind);
      const button = makeTile(task);
      button.querySelector("img").src = task.poster;
      button.title = task.title + " · " + task.source;
      button.setAttribute("aria-label", button.title);
      if (parent !== grid) button.tabIndex = -1;
      button.onclick = () => {
        select(col, kind);
        $("icl-example")?.scrollIntoView({behavior: "smooth", block: "nearest"});
      };

      const canvas = document.createElement("canvas");
      canvas.width = 240;
      canvas.height = 180;
      canvas.setAttribute("aria-hidden", "true");
      button.querySelector(".thumbnail").append(canvas);
      parent.append(button);
      return {ctx: canvas.getContext("2d", {alpha: false}), col, row};
    })
  ));

  const vpRect = viewport.getBoundingClientRect();
  let visible = vpRect.bottom > 0 && vpRect.top < window.innerHeight;
  let enabled = true;
  let frame = null;
  let unlockBound = false;
  const nativeFrames = Boolean(movie.requestVideoFrameCallback);

  function draw() {
    frame = null;
    if (movie.readyState >= 2 && movie.videoWidth > 0 && movie.videoHeight > 0) {
      const width = movie.videoWidth / options.length;
      const height = movie.videoHeight / 2;
      for (const {ctx, col, row} of tiles) {
        ctx.drawImage(movie, col * width, row * height, width, height, 0, 0, 240, 180);
      }
      grid.classList.add("is-playing");
      clone.classList.add("is-playing");
      clone2.classList.add("is-playing");
    }
    if (movie.paused) return;
    frame = nativeFrames ? movie.requestVideoFrameCallback(draw) : requestAnimationFrame(draw);
  }

  function tryPlayMovie() {
    if (!enabled || !visible || document.hidden || dialog.open) return;
    const p = movie.play();
    if (p && typeof p.catch === "function") {
      p.catch(err => {
        if (err && err.name === "NotAllowedError" && !unlockBound) {
          unlockBound = true;
          const resume = () => {
            unlockBound = false;
            tryPlayMovie();
          };
          window.addEventListener("pointerup", resume, {once: true});
          window.addEventListener("keydown", resume, {once: true});
        }
      });
    }
  }

  let drift = null;
  let lastFrame = 0;
  let left = 0;
  let holdUntil = 0;
  let drag = null;
  let moved = false;
  let wrapping = false;
  const span = () => Math.max(0, clone.offsetLeft - grid.offsetLeft);
  const wrap = position => {
    const width = span();
    return width > 0 ? (position % width + width) % width : 0;
  };

  function advance(now) {
    if (now >= holdUntil && !drag && !viewport.matches(":focus-within")) {
      if (Math.abs(left - scroller.scrollLeft) > 1) left = scroller.scrollLeft;
      const speed = viewport.matches(":hover") ? 8 : 32;
      left = wrap(left + Math.min(50, now - lastFrame) * speed / 1000);
      wrapping = true;
      scroller.scrollLeft = left;
      wrapping = false;
    }
    lastFrame = now;
    drift = requestAnimationFrame(advance);
  }

  function sync() {
    if (visible && !document.hidden && !dialog.open) {
      if (span() > 0 && scroller.scrollLeft === 0) {
        wrapping = true;
        left = 2;
        scroller.scrollLeft = 2;
        wrapping = false;
      }
      if (enabled) {
        if (!movie.hasAttribute("src")) movie.src = assetRoot + "icl-lab/wall.mp4";
        tryPlayMovie();
      } else {
        movie.pause();
      }
      if (drift === null) {
        lastFrame = performance.now();
        drift = requestAnimationFrame(advance);
      }
      return;
    }
    movie.pause();
    cancelAnimationFrame(drift);
    drift = null;
    if (frame === null) return;
    if (nativeFrames) movie.cancelVideoFrameCallback(frame);
    else cancelAnimationFrame(frame);
    frame = null;
  }

  const startDraw = () => { if (frame === null) draw(); };
  movie.addEventListener("playing", startDraw);
  movie.addEventListener("loadeddata", startDraw);
  movie.addEventListener("canplay", () => {
    startDraw();
    if (movie.paused) tryPlayMovie();
  });
  document.addEventListener("visibilitychange", sync);
  new MutationObserver(sync).observe(dialog, {attributes: true, attributeFilter: ["open"]});
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; sync(); }).observe(viewport);

  scroller.addEventListener("scroll", () => {
    if (wrapping || drag) return;
    const w = span();
    if (w <= 0) return;
    if (scroller.scrollLeft >= w - 1) {
      wrapping = true;
      left = scroller.scrollLeft - w;
      scroller.scrollLeft = left;
      wrapping = false;
    } else if (scroller.scrollLeft <= 1) {
      wrapping = true;
      left = scroller.scrollLeft + w;
      scroller.scrollLeft = left;
      wrapping = false;
    }
  }, {passive: true});

  scroller.addEventListener("wheel", () => { holdUntil = performance.now() + 2400; }, {passive: true});
  scroller.addEventListener("touchstart", () => { holdUntil = performance.now() + 3600; }, {passive: true});
  scroller.addEventListener("pointerdown", event => {
    if (event.pointerType !== "mouse" || event.button !== 0) return;
    drag = {x: event.clientX, left: scroller.scrollLeft};
    moved = false;
  });
  window.addEventListener("pointermove", event => {
    if (!drag) return;
    const offset = drag.x - event.clientX;
    if (!moved && Math.abs(offset) < 6) return;
    moved = true;
    scroller.classList.add("dragging");
    scroller.scrollLeft = wrap(drag.left + offset);
  });
  window.addEventListener("pointerup", () => {
    if (!drag) return;
    drag = null;
    scroller.classList.remove("dragging");
    holdUntil = performance.now() + 2400;
    setTimeout(() => { moved = false; }, 0);
  });
  scroller.addEventListener("click", event => {
    if (moved) {
      event.preventDefault();
      event.stopPropagation();
    }
  }, true);
  sync();
})();
