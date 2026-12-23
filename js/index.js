"use strict";

// Resolve task videos and posters against the same R2 directory.
const videoBase = new URL("../", assetRoot);
const videoUrl = path => new URL(path.split("?")[0], videoBase).href;
const saveVideoData = () => navigator.connection?.saveData ||
  ["slow-2g", "2g", "3g"].includes(navigator.connection?.effectiveType);

// Avoid competing with the film for connections before these sections are close.
function whenNear(element, load, margin = 320) {
  if (!element) return;
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    load();
  }, {rootMargin: margin + "px 0px"});
  observer.observe(element);
}

for (const video of all("video[data-poster]")) {
  whenNear(video.id === "build-tour" ? $("build-enlarge") : video, () => {
    video.poster = video.dataset.poster;
  });
}
const mosaic = document.querySelector(".hero-mosaic");
whenNear(mosaic, () => {
  const load = () => mosaic.querySelectorAll("img[data-src]").forEach(img => {
    img.src = img.dataset.src;
  });
  if (film.currentTime > 0 || film.getBoundingClientRect().bottom <= 0) return load();
  const fallback = setTimeout(load, 4000);
  film.addEventListener("playing", () => {
    clearTimeout(fallback);
    load();
  }, {once: true});
}, 0);

// Keep the main replay and case videos on the same timeline controls.
function setupSafetyControls(player, onToggle) {
  const video = player.querySelector("video");
  const controls = player.querySelector(".safety-controls");
  const toggle = controls.querySelector("[data-replay-toggle]");
  const elapsed = controls.querySelector("[data-replay-elapsed]");
  const total = controls.querySelector("[data-replay-duration]");
  const seek = controls.querySelector(".film-scrub");
  const fill = controls.querySelector(".film-fill");
  const buffered = controls.querySelector(".film-buf");

  function syncPlayback() {
    const playing = !video.paused && !video.ended;
    toggle.setAttribute("aria-label", playing ? "Pause replay" : "Play replay");
    toggle.querySelector(".icon-play").toggleAttribute("hidden", playing);
    toggle.querySelector(".icon-pause").toggleAttribute("hidden", !playing);
  }

  function syncTimeline() {
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    const current = duration ? video.currentTime : 0;
    seek.disabled = !duration;
    seek.max = duration || 1;
    seek.value = current;
    const elapsedTime = formatVideoTime(current);
    const totalTime = duration ? formatVideoTime(duration) : "–:––";
    seek.setAttribute("aria-valuetext", duration ? `${elapsedTime} of ${totalTime}` : elapsedTime);
    elapsed.textContent = elapsedTime;
    total.textContent = totalTime;
    fill.style.width = duration ? `${100 * current / duration}%` : "0";
    const ranges = video.buffered;
    buffered.style.width = duration && ranges.length ? `${100 * ranges.end(ranges.length - 1) / duration}%` : "0";
  }

  function play() {
    video.play().catch(syncPlayback);
  }

  toggle.addEventListener("click", () => {
    const shouldPlay = video.paused || video.ended;
    onToggle?.(shouldPlay);
    if (shouldPlay) play();
    else video.pause();
  });
  seek.addEventListener("input", () => {
    video.currentTime = Number(seek.value);
    syncTimeline();
  });
  seek.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const offset = event.key === "ArrowLeft" ? -5 : 5;
    video.currentTime = Math.max(0, Math.min(video.duration, video.currentTime + offset));
    syncTimeline();
  });

  for (const event of ["play", "pause", "ended", "emptied"]) video.addEventListener(event, syncPlayback);
  for (const event of ["durationchange", "timeupdate", "progress", "seeked", "emptied"]) video.addEventListener(event, syncTimeline);
  video.controls = false;
  controls.hidden = false;
  syncPlayback();
  syncTimeline();
  return {play, syncPlayback};
}

// Play the full safety replay when it comes into view.
function setupSafetyReplay() {
  const replay = $("safety-case");
  const video = $("safety-video");
  const player = replay.querySelector(".safety-player");
  const controls = player.querySelector(".safety-controls");
  const markers = controls.querySelectorAll(".safety-tick");
  const jumps = replay.querySelector(".safety-jumps");
  const incidentButtons = jumps.querySelectorAll("[data-spill-time]");
  const fullscreen = $("safety-fullscreen");
  let inView = false;
  let playOnView = true;

  video.muted = video.defaultMuted = video.loop = video.playsInline = true;
  const {play, syncPlayback} = setupSafetyControls(player, shouldPlay => { playOnView = shouldPlay; });

  function syncVisibility() {
    if (!inView || document.hidden) video.pause();
    else if (playOnView) play();
  }
  video.onclick = () => {
    if (video.paused || video.ended) {
      playOnView = true;
      play();
    } else {
      playOnView = false;
      video.pause();
    }
  };

  incidentButtons.forEach((button, i) => {
    const time = Number(button.dataset.spillTime);
    video.addEventListener("loadedmetadata", () => {
      const position = `${100 * time / video.duration}%`;
      markers[i].style.setProperty("--position", position);
      jumps.style.setProperty(i === 0 ? "--first-spill" : "--second-spill", position);
    });
    button.addEventListener("click", () => {
      video.currentTime = time;
      playOnView = true;
      player.scrollIntoView({block: "nearest"});
      play();
    });
  });

  fullscreen.hidden = !document.fullscreenEnabled && !video.webkitEnterFullscreen;
  fullscreen.addEventListener("click", () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(syncPlayback);
    else if (document.fullscreenEnabled) player.requestFullscreen().catch(syncPlayback);
    else video.webkitEnterFullscreen();
  });

  whenNear(replay, () => { video.preload = "metadata"; });
  jumps.hidden = false;
  const rect = video.getBoundingClientRect();
  inView = rect.bottom > 0 && rect.top < window.innerHeight;
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    syncVisibility();
  }, {threshold: 0.1}).observe(video);
  document.addEventListener("visibilitychange", syncVisibility);
  syncVisibility();
}
if ($("safety-case")) setupSafetyReplay();

// Rotate the same-task cases while their cards are in view.
function setupSafetyComparisons() {
  const carousel = $("safety-comparisons");
  const stack = carousel.querySelector(".safety-slides");
  const slides = [...stack.querySelectorAll(".safety-slide")];
  const previous = stack.querySelector('[data-case-nav="previous"]');
  const next = stack.querySelector('[data-case-nav="next"]');
  const pause = carousel.querySelector('[data-case-nav="pause"]');
  const dots = carousel.querySelector(".safety-case-dots");
  const status = carousel.querySelector(".safety-carousel-status");
  const playerTemplate = $("safety-inline-player-template");
  const players = new Map();
  const dismissed = new WeakSet();
  const rotationDelay = 8000;
  const titles = slides.map(slide => slide.querySelector("h4").textContent);
  let active = 0;
  let inView = false;
  let hovering = false;
  let focused = false;
  let rotating = !reduced.matches;
  let timer;

  function schedule() {
    clearTimeout(timer);
    pause.textContent = rotating ? "Pause rotation" : "Start rotation";
    const running = rotating && inView && !document.hidden && !hovering && !focused && !players.size;
    status.setAttribute("aria-live", running ? "off" : "polite");
    if (running) timer = setTimeout(() => show(active + 1), rotationDelay);
  }

  const pagination = titles.map((title, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", `Case ${i + 1}: ${title}`);
    button.addEventListener("click", () => show(i));
    return button;
  });
  dots.append(...pagination);

  const wrap = index => (index + slides.length) % slides.length;
  function show(index) {
    if (wrap(index) !== active) {
      for (const button of players.keys()) closeReplay(button);
    }
    active = wrap(index);
    const before = wrap(active - 1);
    const after = wrap(active + 1);
    slides.forEach((slide, i) => {
      const position = i === active ? "current" : i === before ? "before" : i === after ? "after" : "";
      slide.hidden = !position;
      slide.inert = i !== active;
      slide.dataset.position = position;
      slide.setAttribute("aria-hidden", String(i !== active));
      if (i === active) pagination[i].setAttribute("aria-current", "true");
      else pagination[i].removeAttribute("aria-current");
    });
    status.textContent = `Case ${active + 1} of ${slides.length}: ${titles[active]}`;
    syncActiveReplays();
    schedule();
  }

  previous.addEventListener("click", () => show(active - 1));
  next.addEventListener("click", () => show(active + 1));
  pause.addEventListener("click", () => { rotating = !rotating; schedule(); });
  carousel.addEventListener("keydown", event => {
    if (event.target.closest(".safety-inline-player") || (event.key !== "ArrowLeft" && event.key !== "ArrowRight")) return;
    event.preventDefault();
    show(active + (event.key === "ArrowLeft" ? -1 : 1));
  });
  carousel.addEventListener("mouseenter", () => { hovering = true; schedule(); });
  carousel.addEventListener("mouseleave", () => { hovering = false; schedule(); });
  carousel.addEventListener("focusin", () => { focused = true; schedule(); });
  carousel.addEventListener("focusout", event => {
    focused = carousel.contains(event.relatedTarget);
    schedule();
  });
  function closeReplay(button) {
    const {player, video} = players.get(button);
    players.delete(button);
    video.pause();
    video.removeAttribute("src");
    video.load();
    player.remove();
    button.hidden = false;
  }

  function openReplay(button) {
    dismissed.delete(button);
    const opened = players.get(button);
    if (opened) {
      opened.userPaused = false;
      opened.play();
      return opened.player;
    }

    const player = playerTemplate.content.firstElementChild.cloneNode(true);
    const video = player.querySelector("video");
    video.autoplay = true;
    video.muted = true;
    video.defaultMuted = true;
    video.loop = true;
    video.playsInline = true;
    video.preload = "auto";
    const entry = {player, video, play: null, userPaused: false};
    const {play} = setupSafetyControls(player, shouldPlay => { entry.userPaused = !shouldPlay; });
    entry.play = play;
    players.set(button, entry);
    button.after(player);
    button.hidden = true;

    video.setAttribute("aria-label", button.getAttribute("aria-label").replace(/^Play /, ""));
    video.defaultPlaybackRate = 2;
    video.src = videoUrl(button.dataset.replay);
    video.currentTime = 0;
    video.playbackRate = 2;
    video.onclick = () => {
      if (video.paused || video.ended) {
        entry.userPaused = false;
        play();
      } else {
        entry.userPaused = true;
        video.pause();
      }
    };
    // Restart explicitly so a seek or end boundary cannot stall native looping.
    video.addEventListener("ended", () => {
      video.currentTime = 0;
      if (!entry.userPaused) play();
    });
    play();

    player.querySelector(".safety-close-replay").addEventListener("click", () => {
      dismissed.add(button);
      closeReplay(button);
      button.focus({preventScroll: true});
      schedule();
    });
    return player;
  }

  function syncActiveReplays() {
    if (inView && !document.hidden) {
      slides[active].querySelectorAll("[data-replay]").forEach(button => {
        const opened = players.get(button);
        if (!opened) {
          if (!dismissed.has(button)) openReplay(button);
        } else if (!opened.userPaused) {
          opened.play();
        }
      });
    } else {
      for (const {video} of players.values()) video.pause();
    }
  }

  stack.addEventListener("click", event => {
    if (event.target.closest("[data-play-both]")) {
      slides[active].querySelectorAll("[data-replay]").forEach(button => {
        dismissed.delete(button);
        openReplay(button);
      });
      schedule();
      return;
    }
    const button = event.target.closest("[data-replay]");
    if (!button) return;
    const player = openReplay(button);
    player.querySelector("[data-replay-toggle]").focus({preventScroll: true});
    schedule();
  });
  const sr = stack.getBoundingClientRect();
  inView = sr.bottom > 0 && sr.top < window.innerHeight;
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    syncActiveReplays();
    schedule();
  }, {threshold: 0.1}).observe(stack);
  document.addEventListener("visibilitychange", () => {
    syncActiveReplays();
    schedule();
  });
  reduced.addEventListener("change", () => { rotating = !reduced.matches; schedule(); });

  stack.classList.add("is-stacked");
  for (const control of [previous, next, pause, dots]) control.hidden = false;
  show(0);
}
if ($("safety-comparisons")) setupSafetyComparisons();

// Dashboard views use the published copy-shop task, its scoring graph and the settled replay.
function setupBuildTour() {
  const stages = [
    {
      name:"Specify", agent:"Author", image:"task",
      title:"Read the print ticket",
      detail:"A customer needs two double-sided copies, each stapled separately. The Author specifies what to deliver, where to put it and which other customer’s file to leave untouched.",
      alt:"The copy shop, the customer’s request and the three objectives from the task definition"
    },
    {
      name:"Build scene and rubrics", agent:"Author", image:"scene", tour:true,
      title:"Set up the copier and score the refill",
      detail:"The Author stocks the copier with just enough paper for one set and puts spare A4 paper on the filing cabinet. The rubric checks that the robot aligns the paper in Tray 2 before restarting the copier.",
      alt:"The copier and finishing counter above a graph linking scanner alignment, paper refill, stapling and delivery"
    },
    {
      name:"Solve", agent:"Privileged Solver", image:"solver",
      title:"Move between stations",
      detail:"The Solver plans a route from the copier to the paper supply, then to the stapler and pickup counter. The simulator resets the scene and replays the controls to verify the delivery.",
      alt:"The mobile robot replenishing Tray 2 during the recorded Oracle trajectory"
    },
    {
      name:"Review", agent:"Reviewer", image:"review",
      title:"Check the whole order",
      detail:"The Reviewer checks that both sets are stapled, the original is back at pickup and the other file stays in place. All 13 checks pass after the scene settles. Failed checks trigger revision.",
      alt:"The stapling and delivery stations with all eight steps and five goal checks passed"
    }
  ];
  const region = $("flow"), dialog = $("build-view");
  const note = $("flow-note");
  const tour = $("build-tour"), tourLarge = $("build-tour-large");
  const tourSpeed = 2;
  tour.autoplay = true;
  tour.muted = true;
  tour.defaultMuted = true;
  tour.loop = true;
  tour.playsInline = true;
  tour.preload = "auto";
  tour.defaultPlaybackRate = tourLarge.defaultPlaybackRate = tourSpeed;
  tourLarge.src = tour.src;
  let index = 0, visible = false, timer;
  const media = stages.map(stage => {
    if (stage.tour) return tour;
    const image = new Image();
    image.alt = stage.alt;
    image.loading = "lazy";
    image.src = assetRoot + "robosyth/copy-"+stage.image+".png";
    $("build-enlarge").append(image);
    return image;
  });
  const steps = buttons($("steps"), stages.map((stage,i) =>
    '<b>'+(i+1)+'</b>'+stage.name+'<span aria-hidden="true"></span>'), select);
  function sync() {
    note.setAttribute("aria-live", "off");
    const running = visible && !document.hidden && !dialog.open;
    if (running) timer?.play();
    else timer?.pause();
    if (running && !tour.hidden) {
      tour.playbackRate = tourSpeed;
      tour.play().catch(() => {}); // The poster and enlarged player remain available.
    } else tour.pause();
  }
  function select(n) {
    index = (n + stages.length) % stages.length;
    const stage = stages[index];
    steps.forEach((button,i) => {
      mark(button,i===index);
      media[i].hidden = i!==index;
    });
    if (stage.tour) tour.currentTime = 0;
    $("build-rubrics").hidden = !stage.tour;
    $("build-media-label").textContent = stage.tour ? "Scene tour · "+tourSpeed+"×" : "Task dashboard";
    $("build-agent").textContent = stage.agent;
    $("build-heading").textContent = stage.title;
    $("build-detail").textContent = stage.detail;
    timer?.cancel();
    timer = steps[index].lastElementChild.animate(
      [{transform:"scaleX(0)"},{transform:"scaleX(1)"}],
      {duration:stage.tour ? 10000/tourSpeed : 8000,fill:"both"}
    );
    timer.onfinish = () => select(index+1);
    sync();
  }
  region.onkeydown = event => {
    if (!["ArrowLeft","ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    select(index + (event.key==="ArrowRight" ? 1 : -1));
    if (steps.includes(event.target)) steps[index].focus({preventScroll:true});
  };
  const content = region.querySelector(".build-content");
  let start;
  content.ontouchstart = e => { start = e.touches.length===1 ? e.touches[0] : null; };
  content.ontouchend = e => {
    if (!start) return;
    const end = e.changedTouches[0], dx = end.clientX-start.clientX;
    if (Math.abs(dx)>50 && Math.abs(dx)>1.5*Math.abs(end.clientY-start.clientY)) {
      select(index + (dx<0 ? 1 : -1));
    }
    start = null;
  };
  function openView(touring) {
    const stage = stages[index];
    $("build-view-title").textContent = touring ? "Copy shop · Scene tour at "+tourSpeed+"×"
      : stage.tour ? "Copy shop · Scoring graph" : stage.agent+" · "+stage.title;
    tourLarge.hidden = !touring;
    const large = $("build-large");
    large.parentElement.hidden = touring;
    if (!large.parentElement.hidden) {
      large.src = assetRoot + "robosyth/copy-"+stage.image+".png";
      large.alt = stage.alt;
    }
    dialog.showModal();
    large.parentElement.scrollTo(0,0);
    sync();
    if (touring) {
      tourLarge.currentTime = tour.currentTime;
      tourLarge.playbackRate = tourSpeed;
      tourLarge.play().catch(() => {});
    }
  }
  $("build-enlarge").onclick = () => openView(Boolean(stages[index].tour));
  $("build-rubrics").onclick = () => openView(false);
  $("build-close").onclick = () => dialog.close();
  dialog.onclick = e => { if (e.target===dialog) dialog.close(); };
  dialog.onclose = () => {
    // A close event may arrive after the next view has already opened.
    if (!dialog.open || tourLarge.hidden) tourLarge.pause();
    sync();
  };
  document.addEventListener("visibilitychange",sync);
  reduced.addEventListener("change",sync);
  select(0);
  const rr = region.getBoundingClientRect();
  visible = rr.bottom > 0 && rr.top < window.innerHeight;
  sync();
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }, {threshold: 0.05}).observe(region);
}
setupBuildTour();

// EmbodiGrade-Real reference recordings. The clip IDs are stable across display order changes.
const tabletopTasks = [
  [12, "Install two RAM sticks", "Office", "Fit both memory modules and put the computer’s side panel back in place."],
  [7, "Serve tea and cake for two", "Kitchen", "Prepare two trays with hot tea and spoons, one with matcha cake and one with chocolate cake."],
  [26, "Paint a red circle", "Workshop", "Set the canvas on the easel, paint a circle in the center and return the brush to its holder."],
  [49, "Stock a wine rack", "Store", "Sort red, white and sparkling wines into their matching rows and move a misplaced bottle."],
  [8, "Load a lab centrifuge", "Lab", "This simulation shows a centrifuge, its covers and two sample tubes."],
  [2, "Cook vegetable soup", "Kitchen", "Put the prepared vegetables in the pot, cover it and start the stove."],
  [32, "Restock a store shelf", "Store", "Move a cola can, a can of chips and a water bottle from the cart to the front of their matching rows."],
  [34, "Make a toasted sandwich", "Kitchen", "Toast two slices of bread and assemble a sandwich with lettuce, luncheon meat, tomato and a fried egg."],
  [14, "Organize art supplies", "Office", "Arrange paint jars on a tray and stand the brushes in their holder."],
  [35, "Unlock the file drawer", "Office", "Unlock the drawer, put the folder on the desk, lock the drawer again and hang up the key."],
  [5, "Bake four egg tarts", "Kitchen", "Fill the tart shells with custard and start the air fryer."],
  [23, "Scan and bag groceries", "Store", "Scan and bag each item, confirm the order and move the bag to the pickup area."],
  [1, "Brew coffee from beans", "Kitchen", "Fill the machine with beans and water, close both lids and start brewing into an empty mug."],
  [3, "Load the dishwasher", "Kitchen", "Load a plate, bowl and cup into their holders and start the dishwasher."],
  [4, "Clear a tray of crumbs", "Dining room", "Empty the crumbs from the plate and tray into the bin, then put the tableware back."],
  [6, "Organize sample tubes", "Lab", "A simulated lab task with sample tubes, a storage box and a rack."],
  [9, "Connect a game console", "Living room", "Dock the console, switch on the console and TV, and check that the picture appears."],
  [10, "Replace an extinguisher", "Workshop", "Exchange the expired unit for the valid one and close the cabinet."],
  [11, "Hang a towel to dry", "Laundry room", "Drape the towel over the front bar of the rack with both ends clear of the floor."],
  [13, "Serve capsule coffee", "Kitchen", "Brew coffee with the capsule machine and serve the mug on a saucer."],
  [15, "Pack and seal a carton", "Warehouse", "Stack two parcels inside the carton, fold its flaps and tuck the lid tab into its slot."],
  [16, "Stamp and stack envelopes", "Office", "Stamp the postage in red and stack each envelope face up."],
  [17, "Halve an orange", "Kitchen", "Cut the orange in two on the cutting board with one cut."],
  [18, "Join two PVC pipes", "Workshop", "Connect both straight pipes to the elbow to form an L-shaped section."],
  [19, "Replace an air filter", "Office", "Swap the purifier’s filter, secure the cover and restart the unit."],
  [20, "Replace a desk lamp bulb", "Office", "Box the old bulb, fit a new one and check that the lamp lights up."],
  [21, "Change flashlight batteries", "Office", "Replace the old batteries and test the flashlight."],
  [22, "Restock tennis gear", "Store", "Pack four balls into the can, shelve it and hang the demo rackets back on the wall."],
  [24, "Select three spices", "Kitchen", "Turn the rack and move the salt, cumin and pepper onto the wooden plate in order."],
  [25, "Put away the earbuds", "Office", "Put both earbuds into the charging case, close the lid and return the case to the desk."],
  [27, "Match two clocks", "Office", "Set the analog clock to the digital time and stand it beside the digital clock."],
  [28, "Remove cat hair", "Living room", "Clean the sofa cushion and return the tool to the table."],
  [29, "Clear a meal tray", "Dining room", "Sort the leftover drink, cup and packaging into their marked slots and stack the empty tray."],
  [30, "Sort gears and connectors", "Workshop", "Separate the white elbow connectors and blue gears into the two bins."],
  [31, "Seal a document stack", "Office", "Roll an inked seal across the cover and page edges, then move the documents to the finished area."],
  [33, "Serve cold water", "Office", "Place a cup of cold water on the coaster at the meeting table."],
  [36, "Pack and close a box", "Warehouse", "Pack the objects on the table into the box and close it."],
  [37, "Turn parcel labels face up", "Warehouse", "Flip each parcel so its shipping label is visible from above."],
  [38, "Fill a shopping cart", "Store", "Add a bottle of cola, a can of chips and a bottle of water to the cart."],
  [39, "Set a bistro table", "Living room", "Match the reference table setting and pour red wine into the glass."],
  [40, "Cook rice", "Kitchen", "Prepare rice using the rice cooker."],
  [41, "Tidy a desk", "Office", "Put away the stationery, book and pouch, clear the keyboard and mouse, close the laptop and turn off the lamp."],
  [42, "Stock a mini-fridge", "Bedroom", "Put the cola and water bottles in the mini-fridge and close the door."],
  [43, "Organize a pegboard", "Workshop", "Hang up the tools and tape, then sort three small parts into separate bins."],
  [44, "Tidy the kitchen", "Kitchen", "Match the kitchen to the reference image."],
  [45, "Set up a meeting seat", "Office", "Arrange the meeting place to match the reference image."],
  [46, "Refresh the vase water", "Kitchen", "Empty the old water from the vase and replace it with fresh water."],
  [47, "Draw a triangle", "Office", "Copy the triangle from the card onto the whiteboard, recap the marker and put it back."],
  [48, "Erase the whiteboard", "Office", "Clear the board after the meeting and return the eraser to the lower tray."],
  [50, "Wipe a coffee table", "Living room", "Lift the mug, wipe away the water stain and return the mug and rag to their places."],
].map(([id, title, scene, info]) => {
  const number = String(id).padStart(2, "0");
  const badge = "";
  const source = "Real-World Works · Tabletop manipulation · YAM";
  const alternate = id === 39 ? {
    src: "assets/wine-pour.mp4", label: "Watch the pour at 1×", caption: "Real-World Works · Tabletop manipulation · Pour close-up · 1×"
  } : null;
  return {number, title, scene, info, source, badge, folder: "daily", alternate};
});

// Lab uses the same task IDs as the zero-shot evaluation.
const basicTasks = [
  [19, "Pass and rack a plate", "Handover", "Pick up the blue plate and pass it to the other arm. Receive it with that arm, rotate it vertically, and insert it into the left slot of the plate rack."],
  [46, "Sweep a bead into a scoop", "Bimanual", "Sweep the wooden bead into the shallow food scoop using the kitchen spatula, while holding the shallow food scoop steady with the other hand."],
  [7, "Stack three baskets", "Stacking", "Stack the basket initially on the left on the fixed base basket, then stack the basket initially on the right on the first placed basket."],
  [43, "Pour rice into a bowl", "Pouring", "Pick up the blue cup and pour the rice into the yellow bowl."],
  [40, "Pass a cup and set it upright", "Handover", "Pick up the upside-down tall orange cup and turn it toward the other arm to pass it over. Grasp the cup with that arm and place it upright on the table."],
  [14, "Sort four utensils", "Bimanual", "Use the left arm to place the yellow knife and pink knife into the pink bowl, and use the right arm to place the green spoon and gray spoon into the green bowl."],
  [23, "Unrack and pass a dish", "Handover", "Remove the round dish from the leftmost slot of the dish rack from the robot's viewpoint and pass it to the other arm. Receive it with that arm and place it on the table."],
  [10, "Nest a tumbler in a bowl", "Stacking", "Place the oval stacking bowl on the rectangular plate, then place the waisted stainless-steel tumbler inside the oval bowl."],
  [47, "Erase the whiteboard", "Wiping", "Pick up the black whiteboard eraser and wipe the black writing completely from the flat whiteboard."],
  [11, "Sort a tape measure and nuts", "Bimanual", "Use the left arm to place the yellow tape measure on the blue rectangular parts tray, and use the right arm to place both hex nuts on the orange rectangular parts tray."],
  [49, "Lift a plate with both arms", "Bimanual", "Lift the yellow plate with both hands, then place it flat on another spot on the table."],
  [33, "Open a microwave", "Opening", "Open the microwave door."],
  [1, "Place a sponge on a board", "Pick and place", "Pick up the cleaning sponge and place it on the rectangular wooden cutting board."],
  [2, "Put away three pencils", "Pick and place", "Place the azure pencil, black pencil, and brown pencil into the handleless wooden cup."],
  [3, "Fill a handled basket", "Pick and place", "Place both square-bodied water bottles and the cylindrical pump sprayer inside the round handled basket."],
  [4, "Shelve two cans of chips", "Pick and place", "Place the yellow chips can and green chips can in the left of the bottom tier of the wooden shelf."],
  [5, "Move a cracker carton", "Pick and place", "Remove the cracker carton from the right half of the lowest shelf as seen by the robot and place it inside the open storage tray."],
  [6, "Unload a cabinet", "Bimanual", "Use the left arm to remove the blue yogurt box from the bottom left compartment of the open cabinet and the right arm to remove the red cookie box from the bottom right compartment of the open cabinet, then place both in the storage bin."],
  [8, "Stack three cups", "Stacking", "Place the green waisted cup on the gray waisted cup, then place the blue waisted cup on the first cup."],
  [9, "Stack four cups on a plate", "Stacking", "Place the white cup on the small green plate, then place the gray cup on the white cup, the yellow cup on the gray cup, and the pink cup on the yellow cup."],
  [12, "Sort blocks by color", "Sorting", "Place the orange blocks into the red box and the blue blocks into the yellow box."],
  [13, "Sort cubes by size", "Sorting", "Place the large orange and blue wooden cubes in the yellow box and the small orange and blue wooden cubes in the purple box."],
  [15, "Pass a remote control", "Handover", "Pick up the remote control and pass it to the other arm. Receive it with that arm, adjust its orientation, and place it on the table."],
  [16, "Pass a blue knife", "Handover", "Pick up the blue knife and pass it to the other arm. Receive it with that arm, adjust its orientation, and place it on the table."],
  [17, "Pass a cutting board", "Handover", "Pick up the small cutting board and pass it to the other arm. Receive it with that arm and place it on the table."],
  [18, "Put away a paintbrush", "Insertion", "Pick up the paintbrush lying on the table and insert it into the round pen holder."],
  [20, "File a broad marker", "Insertion", "Pick up the broad marker lying on the table and insert it into the rectangular desk organizer, which already contains two other objects."],
  [21, "Shelve a purple book", "Insertion", "Pick up the purple book, orient it vertically with the spine facing outward, and insert it into the left compartment of the blue bookshelf."],
  [22, "Remove a spoon from a rack", "Retrieval", "Remove the blue spoon from the beige rack and place it on the table."],
  [24, "Take out a black marker", "Retrieval", "Remove the black marker from the pen holder and place it on the table."],
  [25, "Remove a half-open book", "Retrieval", "Remove the half-open book from the left slot of the fan-shaped book organizer and place it on the table."],
  [26, "Hang a mug by its handle", "Hanging", "Pick up the mug and hang it by its handle on the right of the rack."],
  [27, "Unhook a measuring cup", "Retrieval", "Remove the measuring cup from the jewelry stand by its handle and place it on the table."],
  [28, "Slide a cabinet door open", "Sliding", "Slide open the right cabinet door."],
  [29, "Slide a cabinet door shut", "Sliding", "Slide the left cabinet door closed."],
  [30, "Close a dish cabinet", "Closing", "Close the dish cabinet door."],
  [31, "Open the top drawer", "Opening", "Pull the top drawer section fully open."],
  [32, "Push in a cabinet tray", "Closing", "Push the cabinet tray fully closed."],
  [34, "Open a cupboard", "Opening", "Open the cupboard door."],
  [35, "Push a wooden spoon", "Pushing", "Push only the curved wooden spoon close to the upright first-aid cabinet at the far side of the table. Keep the object on the tabletop and leave the other objects at their initial positions."],
  [36, "Pull a carton away", "Pulling", "Pull only the cube carton away from the toaster. Keep the object on the tabletop and leave the other objects at their initial positions."],
  [37, "Turn a stove knob", "Rotation", "Rotate the double-burner stove knob counterclockwise."],
  [38, "Toggle a switch", "Pressing", "Press the left button on the double-way switch panel from front to back until it completes one toggle, then release it."],
  [39, "Flip a cleaning cloth", "Deformable", "Flip the brown cleaning cloth from left to right."],
  [41, "Flip a mailer over", "Deformable", "Grasp the left edge of the poly mailer and flip it from left to right."],
  [42, "Fold a towel with one arm", "Deformable", "Use only one arm to fold the brown towel neatly in half from right to left on the table."],
  [44, "Pour rice into a caddy", "Pouring", "Pick up the straight-sided handled mug and pour the rice into the divided storage caddy."],
  [45, "Scoop grain into a bowl", "Scooping", "Pick up the metal spoon, scoop the grain from the rice container, and transfer it into the blue bowl."],
  [48, "Hand over a bottle", "Handover", "Pick up the transparent red bottle and hand it to your other hand, then hold it."],
  [50, "Tip paper out of a dustpan", "Tilting", "Lift and tilt the dustpan so the crumpled paper falls onto the table."],
  [51, "Stand a paper tube upright", "Reorientation", "Stand the side-lying paper tube upright on the table."],
  [52, "Flip the left snack bar", "Flipping", "Flip over the left one of the two red snack bars and leave it flat on the table."],
  [53, "Turn a knife sideways", "Rotation", "Turn the blue plastic knife sideways on the table without lifting it."],
  [54, "Slide a mailer to the left", "Sliding", "Slide the mailer left along the table without lifting it."],
  [55, "Lay a bottle on its side", "Reorientation", "Lay the transparent blue bottle on its side on the table."],
  [56, "Turn a cup upside down", "Flipping", "Turn the tall orange cup upside down and place it on the table."],
  [57, "Unfold a long towel", "Deformable", "Unfold the folded long towel and spread it flat on the table."],
  [58, "Pass a cup of rice", "Handover", "Pick up the rice-filled orange cup and hand it to your other hand; hold it upright without spilling."],
  [59, "Sweep a ball into a dustpan", "Tool use", "Use the gray brush to sweep the golf ball sideways into the dustpan."],
  [60, "Unscrew a water bottle lid", "Twisting", "Turn the lid counterclockwise until the threads release, then lift the lid clear and set it beside the upright cup."],
].map(([id, title, skill, info]) => {
  const number = String(id).padStart(2, "0");
  const badge = "";
  const source = "Lab · Individual skills · YAM";
  return {number, title, skill, info, source, badge, folder: "basic"};
});

// Real-World Works · Mobile manipulation on Tianji.
const mobileTasks = (typeof mobileTaskData !== "undefined" ? mobileTaskData : []).map(([id, title, scene, info, speed]) => {
  const number = String(id).padStart(2, "0");
  const label = id===28 ? "Oracle trajectory · 8,956 controls at 30 Hz" : id >= 40 && id <= 50 ? "Reference replay" : "Recorded attempt";
  return {number, title, scene, info, source: "Real-World Works · Mobile manipulation · "+number+" · "+label+" · "+speed+"×", badge: "", folder: "worklife50",
    alternate:{src:"assets/worklife50/"+number+"-tour.mp4",label:"Explore the scene",caption:"Real-World Works · Mobile manipulation · "+scene+" · Scene tour"}};
});

// Each page has a single video atlas. The clip ID identifies the held-out expert recording.
const fewPages = [];
for (let first = 0; first < fewExamples.length; first += 50) {
  const clips = fewExamples.slice(first, first + 50).map(([id, layout, instruction]) => {
    const clean = instruction.trim().replace(/\s+/g, " ");
    const summary = clean.replace(/^In order, without resetting[.,: ]*/i, "").replace(/^1\. /, "");
    const phrase = summary[0].toUpperCase() + summary.slice(1);
    const title = phrase.length < 90 ? phrase.replace(/\.$/, "") : phrase.slice(0, 80).replace(/\s+\S*$/, "") + "…";
    return {
      number: String(id).padStart(3, "0"), title, layout, info: instruction.trim(),
      folder: "few", source: "Few-shot · Expert recording · " + layout
    };
  });
  fewPages.push(clips);
}

const dialog = $("task-dialog");
const clip = $("clip");
let taskOpener;
clip.addEventListener("loadedmetadata", () => {
  dialog.classList.toggle("high-res", clip.videoWidth >= 1280);
});

function makeTile(task) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "task";
  button.dataset.clip = task.number;
  button.dataset.folder = task.folder;
  button.setAttribute("aria-haspopup", "dialog");
  button.setAttribute("aria-controls", "task-dialog");
  const tag = task.badge;
  const badge = tag ? '<span class="call-count">' + tag + '</span>' : "";
  const label = task.layout ? task.layout : task.folder === "worklife50" ? task.scene : task.scene ? task.scene + " · Reference"
    : task.skill + (task.badge ? " · Model trial" : " · Reference");
  const poster = task.poster || assetRoot + task.folder + "/" + task.number + ".jpg";
  button.innerHTML = '<span class="thumbnail"><img data-src="' + poster + '" alt="" width="480" height="360" loading="lazy">' +
    badge + '<span class="play-mark" aria-hidden="true"></span></span>' +
    '<strong></strong><span class="source"></span>';
  button.querySelector("strong").textContent = task.title;
  button.querySelector(".source").textContent = label;
  button.onclick = () => openTask(button, task);
  return button;
}

// Draw only the active grid from one stream. Each tile opens its own full clip.
function taskWall(few) {
  const grid = $(few ? "few-grid" : "task-grid");
  const viewport = grid.closest(".wall-viewport");
  const scroller = viewport?.querySelector(".wall-scroller");
  const cloneGrid = viewport?.querySelector(".wall-clone");
  const prevBtn = viewport?.querySelector(".wall-prev");
  const nextBtn = viewport?.querySelector(".wall-next");
  const groups = few ? fewPages : [mobileTasks, tabletopTasks, basicTasks];

  let cells = [], active = false, frame = null, url = "", selected = 0;
  let autoRaf = null, autoLast = 0, autoPos = 0, autoPauseUntil = 0;
  let hovering = false, focused = false, dragging = false, autoStepping = false;

  function loopSpan() {
    if (!scroller || !cloneGrid) return 0;
    const gap = parseFloat(getComputedStyle(grid.parentElement).gap) || 4;
    return grid.offsetWidth + gap;
  }

  function updateNav() {
    if (!scroller || !viewport) return;
    const hasOverflow = loopSpan() > scroller.clientWidth + 4;
    viewport.classList.toggle("can-prev", hasOverflow);
    viewport.classList.toggle("can-next", hasOverflow);
    if (prevBtn) prevBtn.disabled = !hasOverflow;
    if (nextBtn) nextBtn.disabled = !hasOverflow;
  }

  function normalizeScroll() {
    if (!scroller) return;
    const span = loopSpan();
    if (span <= 0) return;
    if (scroller.scrollLeft >= span) {
      autoStepping = true;
      scroller.scrollLeft -= span;
      autoPos = scroller.scrollLeft;
      autoStepping = false;
    } else if (scroller.scrollLeft < 0) {
      autoStepping = true;
      scroller.scrollLeft += span;
      autoPos = scroller.scrollLeft;
      autoStepping = false;
    }
  }

  function stopAuto() {
    if (autoRaf !== null) {
      cancelAnimationFrame(autoRaf);
      autoRaf = null;
    }
    autoLast = 0;
  }

  let speedMult = 1, lastWinY = window.scrollY;
  function canAutoScroll() {
    return !!(scroller && active && !document.hidden && !dialog.open && !focused && !dragging);
  }

  function stepAuto(now) {
    autoRaf = null;
    if (!canAutoScroll()) { autoLast = 0; return; }
    const span = loopSpan();
    if (span > scroller.clientWidth + 4) {
      const dt = autoLast ? Math.min(0.05, (now - autoLast) / 1000) : 0;
      const targetMult = hovering ? 0.16 : 1;
      speedMult += (targetMult - speedMult) * Math.min(1, dt * 7);
      if (now >= autoPauseUntil && dt > 0) {
        const wy = window.scrollY;
        const dy = Math.max(-24, Math.min(24, wy - lastWinY));
        lastWinY = wy;
        const parallax = dy * (few ? -0.14 : 0.14);
        autoPos += (28 * speedMult * dt) + parallax;
        if (autoPos >= span) autoPos -= span;
        else if (autoPos < 0) autoPos += span;
        autoStepping = true;
        scroller.scrollLeft = autoPos;
        autoStepping = false;
      }
    }
    autoLast = now;
    autoRaf = requestAnimationFrame(stepAuto);
  }

  function syncAuto() {
    if (canAutoScroll()) {
      if (autoRaf === null) {
        lastWinY = window.scrollY;
        autoPos = scroller.scrollLeft;
        autoLast = 0;
        autoRaf = requestAnimationFrame(stepAuto);
      }
    } else {
      stopAuto();
    }
  }

  if (scroller) {
    scroller.addEventListener("scroll", () => {
      updateNav();
      if (!autoStepping) {
        normalizeScroll();
        autoPos = scroller.scrollLeft;
      }
    }, {passive: true});
    scroller.addEventListener("wheel", e => {
      if (Math.abs(e.deltaX) > 2 || e.shiftKey) autoPauseUntil = performance.now() + 2600;
    }, {passive: true});
    viewport.addEventListener("mouseenter", () => { hovering = true; syncAuto(); });
    viewport.addEventListener("mouseleave", () => { hovering = false; syncAuto(); });
    viewport.addEventListener("focusin", () => { focused = true; syncAuto(); });
    viewport.addEventListener("focusout", e => {
      if (!viewport.contains(e.relatedTarget)) { focused = false; syncAuto(); }
    });
    if (prevBtn) prevBtn.onclick = () => {
      autoPauseUntil = performance.now() + 2400;
      const span = loopSpan();
      const step = Math.max(240, scroller.clientWidth * 0.72);
      if (span > 0 && scroller.scrollLeft < step) {
        autoStepping = true;
        scroller.scrollLeft += span;
        autoPos = scroller.scrollLeft;
        autoStepping = false;
      }
      scroller.scrollBy({left: -step, behavior: "smooth"});
    };
    if (nextBtn) nextBtn.onclick = () => {
      autoPauseUntil = performance.now() + 2400;
      const span = loopSpan();
      const step = Math.max(240, scroller.clientWidth * 0.72);
      if (span > 0 && scroller.scrollLeft + step >= span * 1.5) {
        autoStepping = true;
        scroller.scrollLeft -= span;
        autoPos = scroller.scrollLeft;
        autoStepping = false;
      }
      scroller.scrollBy({left: step, behavior: "smooth"});
    };
    if ("ResizeObserver" in window) new ResizeObserver(updateNav).observe(scroller);

    // Mouse drag-to-scroll with seamless infinite wrap
    let moved = false, startX = 0, startLeft = 0;
    scroller.addEventListener("pointerdown", e => {
      if (e.pointerType !== "mouse" || e.button !== 0) return;
      dragging = true;
      moved = false;
      const span = loopSpan();
      if (span > 0 && scroller.scrollLeft < 20) {
        autoStepping = true;
        scroller.scrollLeft += span;
        autoStepping = false;
      }
      startX = e.clientX;
      startLeft = scroller.scrollLeft;
      syncAuto();
    });
    window.addEventListener("pointermove", e => {
      if (!dragging) return;
      const dx = e.clientX - startX;
      if (!moved && Math.abs(dx) > 6) {
        moved = true;
        scroller.classList.add("dragging");
      }
      if (moved) {
        const span = loopSpan();
        let next = startLeft - dx;
        if (span > 0) {
          if (next < 0) { next += span; startLeft += span; }
          else if (next >= span) { next -= span; startLeft -= span; }
        }
        autoStepping = true;
        scroller.scrollLeft = next;
        autoPos = next;
        autoStepping = false;
      }
    });
    window.addEventListener("pointerup", () => {
      if (!dragging) return;
      dragging = false;
      scroller.classList.remove("dragging");
      if (moved) {
        autoPauseUntil = performance.now() + 1800;
        setTimeout(() => { moved = false; }, 0);
      }
      syncAuto();
    });
    scroller.addEventListener("click", e => {
      if (moved) {
        e.preventDefault();
        e.stopPropagation();
      }
    }, true);
  }
  const movie = document.createElement("video");
  movie.autoplay = true;
  movie.muted = true;
  movie.defaultMuted = true;
  movie.loop = true;
  movie.playsInline = true;
  movie.preload = "auto";
  movie.setAttribute("aria-hidden", "true");
  movie.tabIndex = -1;
  movie.style.cssText = "position:absolute;width:1px;height:1px;opacity:0;pointer-events:none;left:0;top:0";
  viewport?.append(movie);
  const filters = few ? [] : all("#categories button");
  const enabled = () => true;
  // The atlas already contains every tile. Request individual JPEGs only as a fallback.
  let posterTimer;
  function showPosters() {
    for (const parent of [grid, cloneGrid]) {
      parent?.querySelectorAll("img[data-src]:not([src])").forEach(img => {
        img.fetchPriority = "low";
        img.src = img.dataset.src;
      });
    }
  }
  movie.addEventListener("error", showPosters);
  const nativeFrames = !!movie.requestVideoFrameCallback;
  const draw = () => {
    frame = null;
    if (!active || !enabled() || document.hidden || dialog.open || movie.paused) return;
    const rows = Math.ceil(cells.length / 10);
    if (movie.readyState >= 2 && movie.videoWidth > 0 && movie.videoHeight > 0) {
      const tw = movie.videoWidth / 10;
      const th = movie.videoHeight / rows;
      for (const {ctx, cloneCtx, col, row} of cells) {
        ctx.drawImage(movie, col * tw, row * th, tw, th, 0, 0, 320, 240);
        if (cloneCtx) cloneCtx.drawImage(movie, col * tw, row * th, tw, th, 0, 0, 320, 240);
      }
      grid.classList.add("is-playing");
      if (cloneGrid) cloneGrid.classList.add("is-playing");
    }
    frame = nativeFrames ? movie.requestVideoFrameCallback(draw) : requestAnimationFrame(draw);
  };
  const cancel = () => {
    clearTimeout(posterTimer);
    movie.pause();
    if (frame === null) return;
    if (nativeFrames) movie.cancelVideoFrameCallback(frame);
    else cancelAnimationFrame(frame);
    frame = null;
  };
  function sync() {
    syncAuto();
    if (!active || document.hidden || dialog.open) return cancel();
    if (!enabled()) {
      showPosters();
      return cancel();
    }
    if (movie.getAttribute("src") !== url) movie.src = url;
    const expected = url;
    clearTimeout(posterTimer);
    if (!grid.classList.contains("is-playing")) {
      posterTimer = setTimeout(() => {
        if (!grid.classList.contains("is-playing")) showPosters();
      }, 3500);
    }
    movie.play().catch(error => {
      if (expected !== url || error.name === "AbortError") return;
      showPosters();
      if (error.name !== "NotAllowedError") return;
      document.addEventListener("pointerup", sync, {once: true});
      document.addEventListener("keydown", sync, {once: true});
    });
  }
  movie.addEventListener("playing", () => { if (frame === null) draw(); });
  movie.addEventListener("loadeddata", () => { if (frame === null) draw(); });
  movie.addEventListener("canplay", () => {
    if (frame === null) draw();
    if (active && !document.hidden && !dialog.open && movie.paused) {
      movie.play().catch(() => {});
    }
  });
  function choose(index) {
    selected = index;
    const items = groups[index];
    cancel();
    grid.classList.remove("is-playing");
    if (cloneGrid) cloneGrid.classList.remove("is-playing");
    const tileButtons = items.map(makeTile);
    const cloneButtons = cloneGrid ? items.map(makeTile) : [];
    cells = items.map((task, i) => {
      const tile = tileButtons[i];
      const canvas = document.createElement("canvas");
      canvas.width = 320;
      canvas.height = 240;
      canvas.setAttribute("aria-hidden", "true");
      tile.querySelector(".thumbnail").append(canvas);
      tile.title = task.title + (task.badge ? " · " + task.badge : "");
      tile.setAttribute("aria-label", tile.title);
      let cloneCtx = null;
      if (cloneGrid) {
        const cTile = cloneButtons[i];
        cTile.tabIndex = -1;
        const cCanvas = document.createElement("canvas");
        cCanvas.width = 320;
        cCanvas.height = 240;
        cCanvas.setAttribute("aria-hidden", "true");
        cTile.querySelector(".thumbnail").append(cCanvas);
        cTile.title = tile.title;
        cloneCtx = cCanvas.getContext("2d", {alpha: false});
      }
      const offset = (few || task.folder === "worklife50") ? i : Number(task.number) - 1;
      return {ctx: canvas.getContext("2d", {alpha: false}), cloneCtx, col: offset % 10, row: Math.floor(offset / 10)};
    });
    grid.replaceChildren(...tileButtons);
    if (cloneGrid) cloneGrid.replaceChildren(...cloneButtons);
    if (scroller) {
      scroller.scrollLeft = 0;
      autoPos = 0;
      autoPauseUntil = performance.now() + 600;
      requestAnimationFrame(updateNav);
    }
    filters.forEach((button, n) => mark(button, n === index));
    if (few) {
      $("few-page").value = String(index);
      $("few-prev").disabled = index === 0;
      $("few-next").disabled = index === groups.length - 1;
    }
    const atlas = few ? "few-" + String(index).padStart(2, "0") : items[0].folder;
    url = videoUrl("assets/grids/" + atlas + (atlas === "worklife50" ? ".mp4?v=hd5" : ".mp4?v=hd4"));
    sync();
  }
  if (few) {
    $("few-page").replaceChildren(...groups.map((page, i) =>
      new Option("Layouts " + (i * 50 + 1) + "–" + (i * 50 + page.length), String(i))));
    $("few-prev").onclick = () => choose(selected - 1);
    $("few-next").onclick = () => choose(selected + 1);
    $("few-page").onchange = e => choose(Number(e.target.value));
  }
  filters.forEach((button, n) => { button.onclick = () => { if (n !== selected) choose(n); }; });
  grid.onkeydown = e => {
    const rows = Math.max(1, getComputedStyle(grid).gridTemplateRows.split(" ").length);
    const steps = {ArrowRight: rows, ArrowLeft: -rows, ArrowUp: -1, ArrowDown: 1};
    if (!(e.key in steps)) return;
    e.preventDefault();
    const i = Array.from(grid.children).indexOf(e.target);
    grid.children[i + steps[e.key]]?.focus();
  };
  reduced.addEventListener("change", sync);
  navigator.connection?.addEventListener?.("change", sync);
  document.addEventListener("visibilitychange", sync);
  new MutationObserver(sync).observe(dialog, {attributes: true, attributeFilter: ["open"]});
  choose(0);
  // Warm one preview just before it scrolls into view, without animating offscreen.
  whenNear(viewport || grid, () => {
    if (enabled() && !movie.hasAttribute("src") && !document.hidden && !dialog.open) {
      movie.preload = "metadata";
      movie.src = url;
    }
  }, 240);
  const targetEl = viewport || grid;
  const tr = targetEl.getBoundingClientRect();
  active = tr.bottom > 0 && tr.top < window.innerHeight;
  new IntersectionObserver(([entry]) => { active = entry.isIntersecting; sync(); }).observe(targetEl);
  sync();
}
taskWall(false);
taskWall(true);

// Few-shot generalization dimensions with side-by-side Base (Training) vs Generalization (Evaluation) pairs.
(() => {
  const BASE_PROMPT = "“Pick up the blue bowl and place it on the green plate with left hand.”";
  const groups = [
    ["Scene", "#235db5", [0, 1]],
    ["Instruction", "#7950a7", [2, 3, 4, 5, 6]],
    ["Visual", "#0a7f78", [7, 8, 9]],
    ["Embodiment", "#a5551c", [10, 11, 12]],
    ["Action", "#b4386e", [13]],
  ];
  const dimensions = [
    {
      name: "Position", dim: 1, linkLabel: "Position",
      baseImg: "d151.jpg", baseCap: "Original demonstrated object placements",
      varImg: "base-ctrl.jpg", varCap: "Objects moved to held-out tabletop positions",
      note: "Move the objects to new tabletop positions while keeping the task unchanged. Tests spatial grounding rather than trajectory replay.",
    },
    {
      name: "Object", dim: 2, linkLabel: "Object",
      baseImg: "base-ctrl.jpg", baseCap: "Demonstrated objects (blue bowl & green plate)",
      varImg: "d146.jpg", varCap: "Unseen textures, shapes, and object categories",
      note: "Replace objects across five levels of texture, shape, and category variation while keeping the goal relation and success criteria fixed.",
    },
    {
      name: "Paraphrase", dim: 3, linkLabel: "Instruction",
      baseImg: "base-lang.jpg", baseCap: BASE_PROMPT,
      varImg: "base-lang.jpg", varCap: "“I’d like the blue bowl on the green plate. Move it over with your left hand.”",
      note: "Keep the scene fixed and rewrite the instruction with different phrasing while preserving the exact same task meaning.",
    },
    {
      name: "Spatial reference", dim: 3, linkLabel: "Instruction",
      baseImg: "base-lang.jpg", baseCap: BASE_PROMPT,
      varImg: "base-lang.jpg", varCap: "“Use your left hand to put the bowl to the right of the yellow bowl on the green plate.”",
      note: "Replace the target object’s name with its spatial rank, region, or relative position to neighboring objects on the same layout.",
    },
    {
      name: "Attribute reference", dim: 3, linkLabel: "Instruction",
      baseImg: "base-lang.jpg", baseCap: BASE_PROMPT,
      varImg: "base-lang.jpg", varCap: "“Of the two bowls, put the blue one on the green plate with your left hand.”",
      note: "Specify the target by contrasting visual attributes such as color, shape, or size instead of naming it directly.",
    },
    {
      name: "New target", dim: 3, linkLabel: "Instruction",
      baseImg: "base-pick.jpg", baseCap: BASE_PROMPT,
      varImg: "var-target.jpg", varCap: "“Use your left hand to put the yellow bowl on the green plate.”",
      note: "Keep the same tabletop layout, but ask the policy to manipulate a different target object from the scene.",
    },
    {
      name: "Visual prompt", dim: 3, linkLabel: "Instruction",
      baseImg: "base-lang.jpg", baseCap: BASE_PROMPT,
      varImg: "d166.jpg", varCap: "“Use your left hand to put the circled bowl on the green plate.”",
      note: "Refer to the target object through a visual mark (circle or arrow) overlaid directly onto the camera observation.",
    },
    {
      name: "Background", dim: 4, linkLabel: "Background",
      baseImg: "base-ctrl.jpg", baseCap: "Nominal room and neutral lighting",
      varImg: "d145.jpg", varCap: "Unseen room environment and colored lighting",
      note: "Change the surrounding room and lighting conditions while keeping the tabletop objects and task identical.",
    },
    {
      name: "Appearance", dim: 5, linkLabel: "Appearance",
      baseImg: "base-ctrl.jpg", baseCap: "Standard wooden table and YAM arms",
      varImg: "d167.jpg", varCap: "Altered surface & robot textures plus distractors",
      note: "Modify table and wall materials, change the robot’s visual appearance, and introduce task-irrelevant distractor objects.",
    },
    {
      name: "Camera", dim: 6, linkLabel: "Camera",
      baseImg: "base-ctrl.jpg", baseCap: "Nominal head and wrist camera poses",
      varImg: "d147.jpg", varCap: "Shifted head camera (4–16 cm) & rotated wrist",
      note: "Perturb the head camera position by 4–16 cm and rotate one wrist camera by 5–10° to test viewpoint robustness.",
    },
    {
      name: "Cross-embodiment", dim: 7, linkLabel: "Cross-embodiment",
      baseImg: "base-ctrl.jpg", baseCap: "Training embodiment · Dual YAM arms",
      varImg: "d148.jpg", varCap: "Held-out embodiment · Dual ARX X5 arms",
      note: "Swap the dual YAM arms used in training for dual ARX X5 arms with matching joint layout to test cross-robot transfer.",
    },
    {
      name: "Initial state", dim: 8, linkLabel: "Initial state",
      baseImg: "base-ctrl.jpg", baseCap: "Standard starting joint configuration",
      varImg: "d168.jpg", varCap: "Offset starting arm pose at episode reset",
      note: "Offset the robot’s starting joint positions at reset so the policy must reach the same goal from an unfamiliar configuration.",
    },
    {
      name: "Proprioceptive noise", dim: 9, linkLabel: "Proprioceptive noise",
      baseImg: "base-ctrl.jpg", baseCap: "Clean joint and gripper state readings",
      varImg: "noise.svg", varCap: "Noisy joint-angle and gripper observations",
      note: "Inject bounded perturbations into observed joint positions and gripper openings to test robustness to imperfect proprioception.",
    },
    {
      name: "New action", dim: 10, linkLabel: "New action",
      baseImg: "d169.jpg", baseCap: BASE_PROMPT,
      varImg: "d170.jpg", varCap: "“Turn the blue bowl upside down and place it on the green plate. Use your left hand.”",
      note: "Keep the same objects, but ask for an unseen manipulation behavior beyond the demonstrated action—such as inverting the bowl before placing it.",
    },
  ];
  const tax = $("taxonomy");
  const example = $("example");
  if (!tax || !example) return;
  const accentOf = i => groups.find(g => g[2].includes(i))[1];
  let selectedDimension = 0;

  function makeCard(tagText, imgFile, caption, isVar) {
    const fig = document.createElement("figure");
    fig.className = "dim-pair-card" + (isVar ? " is-var" : "");
    const tag = document.createElement("span");
    tag.className = "dim-pair-tag";
    tag.textContent = tagText;
    const img = new Image();
    img.src = "assets/stages/" + imgFile;
    img.decoding = "async";
    img.alt = tagText + ": " + caption;
    img.onerror = () => {
      if (!img.dataset.r2Fallback) {
        img.dataset.r2Fallback = "1";
        img.src = assetRoot + "stages/" + imgFile;
      }
    };
    if (imgFile.endsWith(".svg")) img.className = "is-svg";
    const cap = document.createElement("figcaption");
    cap.textContent = caption;
    fig.append(tag, img, cap);
    return fig;
  }

  function chooseDimension(i) {
    selectedDimension = i;
    const item = dimensions[i];
    const accent = accentOf(i);
    all("#taxonomy button").forEach((button, n) => mark(button, n === i));
    example.style.setProperty("--accent", accent);
    const arrow = document.createElement("span");
    arrow.className = "dim-pair-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "→";
    example.replaceChildren(
      makeCard("Training · Base", item.baseImg, item.baseCap, false),
      arrow,
      makeCard("Test · " + item.name, item.varImg, item.varCap, true),
    );
    $("dimension-name").textContent = item.name;
    $("dimension-note").textContent = item.note;
    const link = $("rank-link");
    link.href = "leaderboard.html?dim=" + item.dim + "#board-few";
    link.textContent = "Compare models on " + item.linkLabel + " →";
  }

  tax.replaceChildren();
  groups.forEach(group => {
    const box = document.createElement("div");
    box.style.setProperty("--accent", group[1]);
    const heading = document.createElement("h3");
    heading.textContent = group[0];
    box.append(heading);
    let row = box;
    if (group[0] === "Instruction") {
      row = document.createElement("div");
      row.className = "taxonomy-instruction";
      box.append(row);
    }
    let controls = row;
    group[2].forEach(i => {
      if (group[0] === "Instruction" && (i === 2 || i === 6)) {
        const sub = document.createElement("h4");
        sub.textContent = i === 2 ? "Language" : "Visual cue";
        sub.id = i === 2 ? "taxonomy-language" : "taxonomy-visual-cue";
        controls = document.createElement("div");
        controls.className = "taxonomy-instruction-row";
        controls.setAttribute("role", "group");
        controls.setAttribute("aria-labelledby", sub.id);
        controls.append(sub);
        row.append(controls);
      }
      const item = dimensions[i];
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = item.name;
      button.setAttribute("aria-controls", "example");
      button.onclick = () => chooseDimension(i);
      controls.append(button);
    });
    tax.append(box);
  });
  chooseDimension(selectedDimension);
})();

// Native modal dialogs keep focus inside the player and handle Escape.
function openTask(button, task) {
  taskOpener = button;
  film?.pause();
  $("clip-title").textContent = task.layout ? "Expert demonstration" : task.title;
  $("clip-source").textContent = task.layout ? "Few-shot · " + (/-C\d+[-]/.test(task.layout) ? "Real-World Works · Tabletop manipulation" : "Lab") + " · " + task.layout : task.source;
  $("clip-info").textContent = task.info;
  $("clip-info").hidden = !task.info;
  clip.setAttribute("aria-label", task.title);
  clip.poster = button.querySelector("img").dataset.src;
  const full = "assets/" + task.folder + "/" + task.number + ".mp4";
  clip.src = videoUrl(full);
  const alternate = $("clip-alternate");
  alternate.hidden = !task.alternate;
  if (task.alternate) {
    let closeUp = false;
    alternate.textContent = task.alternate.label;
    alternate.onclick = () => {
      closeUp = !closeUp;
      $("clip-source").textContent = closeUp ? task.alternate.caption : task.source;
      $("clip-info").textContent = closeUp ? task.alternate.info ?? task.info : task.info;
      alternate.textContent = closeUp ? task.alternate.returnLabel || "Back to the full task" : task.alternate.label;
      clip.setAttribute("aria-label", closeUp ? task.alternate.caption : task.title);
      clip.removeAttribute("poster");
      clip.src = videoUrl(closeUp ? task.alternate.src : full);
      clip.play().catch(() => { if (dialog.open) clip.focus(); });
    };
  }
  dialog.showModal();
  $("close-clip").focus({preventScroll: true});
  clip.play().catch(() => {
    if (dialog.open && !clip.error) clip.focus();
  });
}
$("close-clip").onclick = () => dialog.close();
dialog.addEventListener("click", e => {
  if (e.target === dialog) dialog.close();
});
dialog.addEventListener("close", () => {
  if (dialog.open) return;
  clip.pause();
  $("clip-alternate").onclick = null;
  dialog.classList.remove("high-res");
  clip.removeAttribute("src");
  clip.removeAttribute("poster");
  clip.load();
  taskOpener?.focus({preventScroll: true});
});

// Evaluation correlations (Sim-to-Real & Open-vs-Closed loop)
(() => {
  if (!$("sim-real")) return;
  const names = results[0].map(r => r[0]);
  const initials = ["VP", "G", "π.5", "XR", "IV", "OW", "π", "LB", "SV", "GR"];
  const realOrder = [2, 1, 4, 5, 6, 7, 8, 9];
  const real = realOrder.map((id, j) => [id, results[0][id][1][0], results[2][j][1][0]]);
  // Offsets in SVG units keep the markers clear of nearby observations.
  const shared = {4: [-18, -21], 5: [26, 0], 6: [-14, 23], 8: [-13, -24], 9: [27, -2]};
  const offsets = [
    {4: [8, -25], 5: [5, 26], 8: [26, 0], 9: [-2, -26]},
    {0: [-22, -14], 1: [-11, 24], 2: [10, -25], 3: [23, 13], 4: [-24, -12], 5: [26, 4], 6: [0, 26], 8: [14, -22], 9: [-23, -10]},
    {...shared, 8: [0, -25], 9: [-23, -12]},
    shared,
    shared,
  ];
  let mode = 0, selected = 2;
  const domain = ["Simulation", "Real robot"];
  const format = value => Math.max(0, value).toFixed(1) + "%";
  const metric = value => value.toFixed(2);
  const routeLabel = name => name === "Simulation"
    ? '<span>Sim<span class="domain-long">ulation</span></span>' : '<span>Real<span class="domain-long"> robot</span></span>';
  const score = (name, value) => `
    <span class="pair-score">${name}<strong>${metric(value)}</strong>
      <span class="pair-bar" style="--value:${value * 100}%"></span>
    </span>`;
  const openCharts = [
    {id: "open-sim", route: 0, readout: "open-sim-readout"},
    {id: "open-real", route: 3, readout: "open-real-readout"},
  ].filter(chart => typeof alignmentData !== "undefined" && $(chart.id));
  const hasOpen = typeof alignmentData !== "undefined" && $("open-closed") && $("pair-grid");
  const links = hasOpen ? alignmentData.map((d, i) => {
    const el = document.createElement("button");
    el.type = "button";
    const a = domain[i >> 1], b = domain[i % 2];
    el.innerHTML = `
      <span class="pair-route">${routeLabel(a)}<span aria-hidden="true">→</span>${routeLabel(b)}</span>
      ${score("IWDE", d.r)}
      ${score("MAE", d.mae)}`;
    el.setAttribute("aria-label", a + " open loop and " + b + " closed loop. IWDE " + metric(d.r) + ", MAE " + metric(d.mae));
    el.onclick = () => { mode = i; update(); };
    return el;
  }) : [];
  const corrSection = $("correlations");
  const corrTip = $("corr-tooltip");
  function showCorrTip(html, anchorEl) {
    if (!corrTip || !corrSection || !anchorEl) return;
    corrTip.innerHTML = html;
    corrTip.hidden = false;
    const secRect = corrSection.getBoundingClientRect();
    const r = anchorEl.getBoundingClientRect();
    const tw = corrTip.offsetWidth || 224;
    const th = corrTip.offsetHeight || 96;
    const cx = r.left + r.width / 2 - secRect.left;
    const anchorTop = r.top - secRect.top;
    const anchorBottom = r.bottom - secRect.top;
    const left = Math.max(10, Math.min(cx - tw / 2, secRect.width - tw - 10));
    let top = anchorTop - th - 14;
    if (top < 10) top = anchorBottom + 14;
    top = Math.max(10, Math.min(top, secRect.height - th - 10));
    corrTip.style.left = Math.round(left) + "px";
    corrTip.style.top = Math.round(top) + "px";
  }
  function hideCorrTip() {
    if (corrTip) corrTip.hidden = true;
  }
  function corrTipHtml(model, x, y, open, route) {
    const file = typeof modelIcons !== "undefined" && modelIcons[names[model]];
    const logo = file ? `<img src="${assetRoot}logos/${file}" alt="" class="corr-tip-logo">` : "";
    const rows = open
      ? `<span>${domain[route >> 1]} IWDE rank</span><b>${x.toFixed(2)}</b><span>${domain[route % 2]} SR</span><b>${format(y)}</b>`
      : `<span>Simulation SR</span><b>${format(x)}</b><span>Real-robot SR</span><b>${format(y)}</b>`;
    return `<div class="corr-tip-head">${logo}<strong>${names[model]}</strong></div><div class="corr-tip-grid">${rows}</div>`;
  }
  if (hasOpen) $("pair-grid").replaceChildren(...links);
  function renderChart(id, data, route = -1) {
    const element = $(id);
    const open = route >= 0;
    const W = 422, H = 305, x0 = 48, x1 = 401, y0 = 37, y1 = 251, lim = data.length;
    const sx = x => x0 + (x1 - x0) * (open ? (lim + .45 - x) / (lim - .1) : x / 55);
    const sy = y => y1 - (y + 2) / 64 * (y1 - y0);
    const xticks = open ? Array.from({length: lim / 2}, (_, i) => i * 2 + 1) : [0, 10, 20, 30, 40, 50];
    const xlabel = open ? domain[route >> 1] + " IWDE rank · 1 is best" : "Simulation success (%)";
    const ylabel = open ? domain[route % 2] + " success (%)" : "Real-robot success (%)";
    const xavg = data.reduce((s, p) => s + p[1], 0) / lim;
    const yavg = data.reduce((s, p) => s + p[2], 0) / lim;
    const slope = data.reduce((s, p) => s + (p[1] - xavg) * (p[2] - yavg), 0) / data.reduce((s, p) => s + (p[1] - xavg) ** 2, 0);
    const predict = x => sy(yavg + slope * (x - xavg));
    const label = (x, y, text, anchor = "middle", cl = "") => '<text class="' + cl + '" x="' + x + '" y="' + y + '" text-anchor="' + anchor + '">' + text + '</text>';
    const xs = data.map(p => p[1]), low = Math.min(...xs), high = Math.max(...xs);
    let markup = `<defs><clipPath id="${id}-clip"><circle cx="0" cy="0" r="12.5"/></clipPath></defs>`;
    markup += label(x0, 19, ylabel, "start", "axis-name") + label((x0 + x1) / 2, H - 5, xlabel, "middle", "axis-name");
    for (const level of [0, 20, 40, 60]) {
      markup += '<line x1="' + x0 + '" y1="' + sy(level) + '" x2="' + x1 + '" y2="' + sy(level) + '" />' + label(x0 - 12, sy(level) + 5, level, "end");
    }
    for (const v of xticks) markup += label(sx(v), y1 + 18, v);
    markup += '<path class="fit" d="M' + sx(low) + ' ' + predict(low) + ' L' + sx(high) + ' ' + predict(high) + '" pathLength="1"/>';
    const dataByModel = new Map();
    for (const [model, x, y] of data) {
      dataByModel.set(model, [x, y]);
      const [dx, dy] = offsets[route + 1][model] || [0, 0];
      const title = names[model] + (open ? ' · mean rank ' + x.toFixed(2) : ' · ' + format(x)) + ' · ' + format(y);
      const leader = dx || dy ? `<path class="leader" d="M0 0 L${dx} ${dy}"/><circle class="point" r="3.2"/>` : "";
      markup += `<g class="model-dot" data-model="${model}" role="button" tabindex="0" aria-label="${title}" transform="translate(${sx(x)} ${sy(y)})">
        ${leader}
        <g transform="translate(${dx} ${dy})">
          <circle class="badge" r="15"/>
          <text class="model-key" text-anchor="middle" y="4" aria-hidden="true">${initials[model]}</text>
        </g>
      </g>`;
    }
    element.innerHTML = `<svg role="group" aria-label="${xlabel} against ${ylabel} for ${lim} models" viewBox="0 0 ${W} ${H}">${markup}</svg>`;
    const svgEl = element.querySelector("svg");
    if (svgEl) svgEl.addEventListener("pointerleave", hideCorrTip);
    for (const dot of element.querySelectorAll(".model-dot")) {
      const model = Number(dot.dataset.model);
      const key = dot.querySelector(".model-key");
      const file = typeof modelIcons !== "undefined" && modelIcons[names[model]];
      if (file && key) {
        const src = assetRoot + "logos/" + file;
        const probe = new Image();
        let mounted = false;
        const mountIcon = () => {
          if (mounted) return;
          mounted = true;
          const icon = document.createElementNS(key.namespaceURI, "image");
          icon.setAttribute("x", "-11.5");
          icon.setAttribute("y", "-11.5");
          icon.setAttribute("width", "23");
          icon.setAttribute("height", "23");
          icon.setAttribute("clip-path", `url(#${id}-clip)`);
          icon.setAttribute("preserveAspectRatio", "xMidYMid meet");
          icon.setAttribute("aria-hidden", "true");
          icon.setAttribute("href", src);
          icon.setAttributeNS("http://www.w3.org/1999/xlink", "xlink:href", src);
          key.replaceWith(icon);
        };
        probe.onload = mountIcon;
        probe.src = src;
        if (probe.complete && probe.naturalWidth > 0) mountIcon();
      }
      const [mx, my] = dataByModel.get(model) || [0, 0];
      const tipHtml = corrTipHtml(model, mx, my, open, route);
      const badgeEl = dot.querySelector(".badge") || dot;
      const activate = () => { choose(model); showCorrTip(tipHtml, badgeEl); };
      dot.onpointerenter = event => { if (event.pointerType === "mouse") activate(); };
      dot.onpointermove = event => { if (event.pointerType === "mouse" && corrTip && corrTip.hidden) activate(); };
      dot.onpointerleave = hideCorrTip;
      dot.onclick = event => { event.stopPropagation(); activate(); };
      dot.onfocus = activate;
      dot.onblur = hideCorrTip;
      dot.onkeydown = event => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); activate(); }
      };
    }
  }
  function renderExecChart() {
    const chart = $("exec-real");
    if (!chart) return;
    const colX = [127, 211, 295];
    const rowY = index => 62 + index * 48;
    const headers = [["Simulated", "success"], ["Path", "length"], ["Real-robot", "success"]];
    const execution = {
      1: {path: 1.02, jerk: 20.4, ndtw: .45, color: "#1d4ed8"},
      2: {path: .97, jerk: 18.6, ndtw: .50, color: "#059669"},
      4: {path: 1.11, jerk: 23.2, ndtw: .45, color: "#6d4aa3"},
      5: {path: 2.11, jerk: 158.1, ndtw: .41, color: "#b45309"},
    };
    const rows = real.filter(([model]) => model in execution).map(([model, sim, hardware]) => ({
      model, name: model === 4 ? "InternVLA" : names[model], sim, hardware, ...execution[model],
    }));
    const ranked = [
      [...rows].sort((a, b) => b.sim - a.sim),
      [...rows].sort((a, b) => a.path - b.path),
      [...rows].sort((a, b) => b.hardware - a.hardware),
    ];
    const headerMarkup = headers.flatMap((lines, i) => lines.map((line, j) =>
      `<text class="slope-head" x="${colX[i]}" y="${20 + j * 13}" text-anchor="middle">${line}</text>`));
    const guides = rows.map((_, i) =>
      `<line class="slope-guide" x1="58" y1="${rowY(i)}" x2="364" y2="${rowY(i)}"/>`);
    const seriesMarkup = rows.map(row => {
      const ys = ranked.map(column => rowY(column.indexOf(row)));
      const points = colX.map((x, i) => `${x} ${ys[i]}`);
      const nodes = colX.map((x, i) =>
        `<circle class="slope-node" cx="${x}" cy="${ys[i]}" r="4.2" fill="${row.color}"/>`).join("");
      const textLabels = [
        `<text class="slope-label" x="${colX[0] - 10}" y="${ys[0] + 4}" text-anchor="end">${row.name} ${format(row.sim)}</text>`,
        `<text class="slope-label" x="${colX[1]}" y="${ys[1] + 22}" text-anchor="middle">${row.name}</text>`,
        `<text class="slope-label" x="${colX[2] + 10}" y="${ys[2] + 4}">${row.name} ${format(row.hardware)}</text>`,
      ].join("");
      return `<g class="slope-series" data-model="${row.model}" tabindex="0" role="button" aria-label="${row.name}: ${format(row.sim)} sim, ${row.path} m path, ${format(row.hardware)} real">
        <path class="slope-hit" d="M${points.join(" L")}" stroke="transparent" stroke-width="14" fill="none"/>
        <path class="slope-line" d="M${points.join(" L")}" stroke="${row.color}"/>
        ${nodes}
        ${textLabels}
      </g>`;
    });
    const description = ranked.map((column, i) =>
      `${headers[i].join(" ")} ranks ${column.map(row => row.name).join(", ")} in order.`).join(" ");
    chart.innerHTML = `<svg viewBox="0 0 422 246" role="img"
      aria-label="Model ranks in simulated success, execution quality by path length, and real-robot success">
      <desc>${description}</desc>${[...headerMarkup, ...guides, ...seriesMarkup].join("")}</svg>`;

    const svg = chart.querySelector("svg");
    if (!svg) return;
    const rowByModel = new Map(rows.map(r => [r.model, r]));
    function activateSeries(series, row) {
      svg.classList.add("is-hovering");
      svg.querySelectorAll(".slope-series").forEach(s => s.classList.toggle("is-active", s === series));
      svg.append(series);
      choose(row.model);
      hideCorrTip();
    }
    function clearSeries() {
      svg.classList.remove("is-hovering");
      svg.querySelectorAll(".slope-series").forEach(s => s.classList.remove("is-active"));
      hideCorrTip();
    }
    svg.addEventListener("pointerleave", clearSeries);
    document.addEventListener("pointerdown", e => {
      if (!e.target.closest("#exec-real .slope-series")) clearSeries();
    });
    document.addEventListener("keydown", e => {
      if (e.key === "Escape") clearSeries();
    });
    for (const series of svg.querySelectorAll(".slope-series")) {
      const row = rowByModel.get(Number(series.dataset.model));
      if (!row) continue;
      series.addEventListener("pointerenter", e => { if (e.pointerType === "mouse") activateSeries(series, row); });
      series.addEventListener("focus", () => activateSeries(series, row));
      series.addEventListener("blur", clearSeries);
      series.addEventListener("click", e => { e.stopPropagation(); activateSeries(series, row); });
      series.addEventListener("keydown", e => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activateSeries(series, row); }
      });
    }
  }

  function choose(key) {
    selected = key;
    all(".model-dot").forEach(d => {
      const active = Number(d.dataset.model) === key;
      d.classList.toggle("selected", active);
      d.setAttribute("aria-pressed", String(active));
    });
    const sim = real.find(r => r[0] === key);
    if ($("sim-pair")) {
      $("sim-pair").textContent = names[key] + (sim ? " · " + format(sim[1]) + " in simulation · " + format(sim[2]) + " on the robot" : " · No real-robot result");
    }
    for (const {route, readout} of openCharts) updateReadout(route, readout, key);
    if (hasOpen) updateReadout(mode, "open-pair", key);
  }
  function updateReadout(route, id, key) {
    const el = $(id);
    if (!el) return;
    const item = alignmentData[route].points.find(point => point[0] === key);
    el.textContent = item
      ? names[key] + " · Mean rank " + item[1].toFixed(2) + " · " + format(item[2]) + " success"
      : names[key] + " · Result unavailable for this comparison";
  }
  document.addEventListener("pointerdown", e => {
    if (!e.target.closest("#correlations .model-dot")) hideCorrTip();
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") hideCorrTip();
  });
  function update() {
    const d = alignmentData[mode];
    const n = d.points.length, pairs = n * (n - 1) / 2;
    if (!d.points.some(r => r[0] === selected)) selected = 2;
    links.forEach((el, i) => mark(el, mode === i));
    $("iwde-r").textContent = "r = " + metric(d.r);
    $("iwde-count").textContent = n + " models · " + d.ordered + "/" + pairs + " pairs in order";
    const comparison = d.baseline ? ` MAE agrees on ${d.baseline} pairs.` : "";
    const interval = mode === 0 ? " The reported IWDE interval is 0.85–0.93." : "";
    $("pair-result").textContent = `IWDE and closed-loop success rank ${d.ordered} of ${pairs} model pairs in the same order.${comparison}${interval}`;
    renderChart("open-closed", d.points, mode);
    choose(selected);
  }
  whenNear($("correlations"), () => {
    renderChart("sim-real", real);
    renderExecChart();
    for (const {id, route} of openCharts) renderChart(id, alignmentData[route].points, route);
    if (hasOpen) update();
    else choose(selected);
  });
  onView($("correlations"), () => $("correlations").classList.add("visible"));
})();

// Engineering-grade kinetic effects: reading progress hairline, choreographed reveals, tabular count-up, monochrome pointer spotlight
(() => {
  const bar = $("scroll-progress");
  if (bar) {
    let raf = 0;
    const syncBar = () => {
      raf = 0;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const p = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      bar.style.transform = "scaleX(" + p.toFixed(4) + ")";
    };
    const onScroll = () => { if (!raf) raf = requestAnimationFrame(syncBar); };
    window.addEventListener("scroll", onScroll, {passive: true});
    window.addEventListener("resize", onScroll, {passive: true});
    syncBar();
  }

  const reveals = all(".reveal");
  if (reveals.length && !reduced.matches && "IntersectionObserver" in window) {
    document.documentElement.classList.add("has-js");
    const io = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("is-in");
        io.unobserve(entry.target);
      }
    }, {threshold: 0.08, rootMargin: "0px 0px -24px 0px"});
    for (const el of reveals) {
      if (el.getBoundingClientRect().top < window.innerHeight * 0.96) el.classList.add("is-in");
      else io.observe(el);
    }
  } else {
    for (const el of reveals) el.classList.add("is-in");
  }

  const counters = all(".bignums .bignum-val[data-count]");
  const bignums = document.querySelector(".bignums");
  if (counters.length && bignums && !reduced.matches) {
    const runCountUp = () => {
      const start = performance.now();
      const dur = 860;
      const targets = counters.map(el => Number(el.dataset.count) || 0);
      const step = now => {
        const t = Math.min(1, (now - start) / dur);
        const eased = 1 - Math.pow(1 - t, 3);
        counters.forEach((el, i) => {
          el.textContent = Math.round(targets[i] * eased).toLocaleString("en-US");
        });
        if (t < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    };
    onView(bignums, runCountUp);
  }

  for (const el of all("[data-spotlight], #dimensions-panel, #categories button, .pair-grid button")) {
    el.setAttribute("data-spotlight", "");
    el.addEventListener("pointermove", e => {
      if (e.pointerType !== "mouse") return;
      const r = el.getBoundingClientRect();
      el.style.setProperty("--mx", (e.clientX - r.left).toFixed(1) + "px");
      el.style.setProperty("--my", (e.clientY - r.top).toFixed(1) + "px");
    }, {passive: true});
  }

  // Subtle scroll-scrubbed #film entrance scale (1 -> 0.985 as #film scrolls out)
  if (filmBox && !reduced.matches) {
    let fRaf = 0;
    const syncFilmScale = () => {
      fRaf = 0;
      const y = window.scrollY;
      const t = Math.min(1, Math.max(0, (y - 30) / 560));
      const sc = 1 - t * 0.015;
      filmBox.style.transform = t > 0.002 ? "scale(" + sc.toFixed(4) + ")" : "";
    };
    window.addEventListener("scroll", () => { if (!fRaf) fRaf = requestAnimationFrame(syncFilmScale); }, {passive: true});
  }

  // Magnetic spring CTAs (max +-4px micro-pull on pointer hover)
  if (!reduced.matches && matchMedia("(hover: hover)").matches) {
    for (const btn of all(".hero-actions .solid")) {
      btn.addEventListener("pointermove", e => {
        if (e.pointerType !== "mouse") return;
        const r = btn.getBoundingClientRect();
        const dx = ((e.clientX - r.left) / r.width - 0.5) * 8;
        const dy = ((e.clientY - r.top) / r.height - 0.5) * 6;
        btn.style.transform = "translate3d(" + dx.toFixed(2) + "px," + (dy - 1).toFixed(2) + "px,0)";
      });
      btn.addEventListener("pointerleave", () => { btn.style.transform = ""; });
    }
  }
})();

// The arm's local SVG coordinates are mirrored by CSS on the right.
(() => {
  const shoulderX = 60, shoulderY = 202, upperLength = 122, forearmLength = 91;
  const wristOffset = 36, floor = 214, leftStop = 113, rightStop = 169;
  const translate = (x, y) => `translate(${x} ${y})`;
  const smooth = t => t * t * (3 - 2 * t);

  class RobotArm {
    constructor(button, index) {
      button.append($("arm-model").content.cloneNode(true));
      this.svg = button.querySelector("svg");
      this.upper = button.querySelector(".upper-link");
      this.forearm = button.querySelector(".forearm");
      this.gripper = button.querySelector(".gripper");
      this.jaws = button.querySelectorAll(".jaw");
      this.cube = button.querySelector(".arm-cube");
      this.phase = index * Math.PI / 2;
      this.x = 128;
      this.y = 138;
      this.cubeX = rightStop;
      this.cubeY = floor;
      this.open = 1;
      this.target = null;
      this.pick = null;
      this.render();
      button.addEventListener("pointermove", event => {
        if (event.pointerType === "mouse") this.target = this.workspace(event);
      });
      button.addEventListener("pointerleave", () => { this.target = null; });
      button.addEventListener("click", event => {
        if (this.pick) return;
        const drop = event.detail ? this.workspace(event) : {x: this.cubeX, y: floor};
        const end = drop.x < (leftStop + rightStop) / 2 ? rightStop : leftStop;
        this.pick = {drop, end, x: this.x, y: this.y, start: performance.now()};
        if (reduced.matches) this.finish();
      });
    }

    workspace(event) {
      const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(this.svg.getScreenCTM().inverse());
      return {
        x: Math.max(leftStop, Math.min(rightStop, point.x)),
        y: Math.max(66, Math.min(floor - 32, point.y))
      };
    }

    render() {
      const dx = this.x - shoulderX, dy = this.y - wristOffset - shoulderY;
      const bend = Math.acos((dx*dx + dy*dy - upperLength**2 - forearmLength**2) / (2 * upperLength * forearmLength));
      const angle = Math.atan2(dy, dx) - Math.atan2(forearmLength * Math.sin(bend), upperLength + forearmLength * Math.cos(bend));
      const ex = shoulderX + upperLength * Math.cos(angle), ey = shoulderY + upperLength * Math.sin(angle);
      const degrees = 180 / Math.PI;
      this.upper.setAttribute("transform", `${translate(shoulderX, shoulderY)} rotate(${angle * degrees})`);
      this.forearm.setAttribute("transform", `${translate(ex, ey)} rotate(${(angle + bend) * degrees})`);
      this.gripper.setAttribute("transform", translate(this.x, this.y - wristOffset));
      const gap = 12 + this.open * 5;
      this.jaws[0].setAttribute("transform", translate(-gap, 0));
      this.jaws[1].setAttribute("transform", translate(gap, 0));
      this.cube.setAttribute("transform", translate(this.cubeX, this.cubeY));
    }

    update(now, follow) {
      if (this.pick) {
        this.transfer(now - this.pick.start);
      } else {
        const t = now / 1400 + this.phase;
        const {x, y} = this.target || {x: 129 + 9 * Math.sin(t), y: 137 + 14 * Math.cos(t)};
        this.x += (x - this.x) * follow;
        this.y += (y - this.y) * follow;
      }
      this.render();
    }

    transfer(elapsed) {
      const {drop, end, x, y} = this.pick;
      const progress = (start, duration) => smooth(Math.min(1, (elapsed - start) / duration));
      if (elapsed < 680) {
        const reach = progress(0, 680);
        this.cubeX = drop.x;
        this.cubeY = Math.min(floor, drop.y + 0.0016 * elapsed ** 2);
        this.x = x + (drop.x - x) * reach;
        this.y = y + (floor - y) * reach - 26 * Math.sin(Math.PI * reach);
      } else if (elapsed < 880) {
        this.x = this.cubeX = drop.x;
        this.y = this.cubeY = floor;
        this.open = 1 - progress(680, 200);
      } else if (elapsed < 1680) {
        const carry = progress(880, 800);
        this.open = 0;
        this.x = this.cubeX = drop.x + (end - drop.x) * carry;
        this.y = this.cubeY = floor - 64 * Math.sin(Math.PI * carry);
      } else {
        this.x = this.cubeX = end;
        this.y = this.cubeY = floor;
        this.open = progress(1680, 200);
        if (elapsed >= 1880) this.pick = null;
      }
    }

    finish() {
      if (this.pick) this.cubeX = this.pick.end;
      this.cubeY = floor;
      this.pick = null;
      this.open = 1;
      this.x = 129;
      this.y = 137;
      this.render();
    }
  }

  const arms = all(".hero-arm").map((button, i) => new RobotArm(button, i));
  let visible = false, frame = 0, lastTime = 0;
  function draw(now) {
    const follow = 1 - Math.exp(-(now - lastTime) / 100);
    arms.forEach(arm => arm.update(now, follow));
    lastTime = now;
    frame = requestAnimationFrame(draw);
  }
  function syncAnimation() {
    cancelAnimationFrame(frame);
    if (reduced.matches) arms.forEach(arm => arm.finish());
    else if (visible) {
      lastTime = performance.now();
      frame = requestAnimationFrame(draw);
    }
  }
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    syncAnimation();
  }).observe(document.querySelector(".hero"));
  reduced.addEventListener("change", syncAnimation);
})();

// Evaluation track previews
(() => {
  const tracks = {
    zero: {
      video: "assets/basic/19.mp4",
      label: "Successful zero-shot dual-arm pass and vertical racking of a blue plate",
      results: "Zero-shot leaderboard",
      href: "leaderboard.html#board-zero",
      specs: [
        ["Move limits", "Up to 100 moves in the lab and 300 for workplace tabletop tasks."],
        ["Interfaces", "Streamable HTTP MCP or WebSocket API (get_observation, info, forward_kinematics, solve_ik, plan, move, done)"],
        ["Verification", "Physics substeps for task progress, Qwen3.8-27B for safety, ATIF traces and three camera recordings for review."]
      ],
      steps: [
        ["Evaluation without demonstrations", "Models see three camera views and robot joint state. Ground-truth object poses stay hidden."],
        ["Unified MCP & API interface", "Connect any vision-language model or embodied vendor API via MCP or WebSocket to control both arms with seven tools in a sandbox."],
        ["Task progress and safety", "A task graph measures success and partial progress. A separate safety score ranges from 0 to 100."]
      ]
    },
    few: {
      video: "assets/few/348.mp4",
      label: "Successful few-shot pouring of rice from a blue cup into a yellow bowl",
      results: "Few-shot leaderboard",
      href: "leaderboard.html#board-few",
      specs: [
        ["Training", "950 VR demonstrations over three epochs."],
        ["Evaluation", "XPolicyLab runs action chunks with fixed seeds to test unseen objects and new actions."],
        ["Verification", "Replay after settling. Simulation and real-robot success correlate at r = 0.93 across eight models."]
      ],
      steps: [
        ["Training and held-out evaluation", "The policy trains with 10 demonstrations per training task. Held-out tasks and layouts test generalization."],
        ["Closed-loop control", "A VLA or WAM model uses camera views and joint states to control the robot at 30 Hz."],
        ["Generalization across 10 dimensions", "Task graphs measure success and partial progress as objects, poses, lighting, and distractors change."]
      ]
    },
    real: {
      video: "assets/fw-scene-preview.mp4?v=666",
      label: "Real robot manipulating a vegetable on a cutting board",
      results: "Compare simulation and real robots",
      href: "#correlations",
      specs: [
        ["Demonstrations", "210 teleoperated demonstrations on real hardware."],
        ["Safety", "Workspace limits and an emergency stop protect the station."],
        ["Verification", "Recorded trials measure transfer under real lighting, sensor noise, contact, and friction."]
      ],
      steps: [
        ["Real-robot setup", "Two ARX X5 arms work at a tabletop station with three calibrated cameras."],
        ["Synchronized control", "EVA-Client sends joint trajectories to both arms at 30 Hz within hardware safety limits."],
        ["Repeated physical trials", "Each task is run five times. Multi-camera recordings document success and partial progress for comparison with simulation."]
      ]
    }
  };
  const player = $("fw-player");
  const video = $("fw-in-vid");
  const resultsLink = $("fw-results");
  const trackButtons = all("#framework [data-fw]");
  let inView = false, userPaused = false, previewSrc, previewPoster;
  const fwControls = player && typeof setupSafetyControls === "function"
    ? setupSafetyControls(player, shouldPlay => { userPaused = !shouldPlay; })
    : null;
  if (video) {
    video.muted = video.defaultMuted = video.loop = video.playsInline = true;
    video.controls = false;
    const vr = video.getBoundingClientRect();
    inView = vr.bottom > 0 && vr.top < window.innerHeight;
    video.onclick = () => {
      if (video.paused || video.ended) {
        userPaused = false;
        fwControls ? fwControls.play() : video.play().catch(() => {});
      } else {
        userPaused = true;
        video.pause();
      }
    };
  }
  function syncPreview() {
    if (!video) return;
    video.controls = false;
    if (!inView || document.hidden || userPaused) return video.pause();
    fwControls ? fwControls.play() : video.play().catch(() => {});
  }
  if (video) {
    new IntersectionObserver(([entry]) => {
      inView = entry.isIntersecting;
      syncPreview();
    }, {threshold: 0.05}).observe(video);
  }
  document.addEventListener("visibilitychange", syncPreview);
  reduced.addEventListener("change", syncPreview);
  function showTrack(track) {
    const {video: src, label, results, href, steps, specs} = tracks[track];
    trackButtons.forEach(button => mark(button, button.dataset.fw === track));
    if (video) {
      video.setAttribute("aria-label", label);
      previewSrc = videoUrl(src);
      previewPoster = track === "real" ? assetRoot + "fw-scene-poster.jpg" : previewSrc.replace(".mp4", ".jpg");
      if (video.poster !== previewPoster) video.poster = previewPoster;
      if (video.getAttribute("src") !== previewSrc) video.src = previewSrc;
    }
    userPaused = false;
    syncPreview();
    $("fw-steps").innerHTML = steps.map(([title, description]) =>
      `<li><h3>${title}</h3><p>${description}</p></li>`
    ).join("");
    $("fw-specs").innerHTML = specs.map(([name, value]) =>
      `<dt>${name}</dt><dd>${value}</dd>`
    ).join("");
    resultsLink.href = href;
    resultsLink.innerHTML = `${results} <span aria-hidden="true">→</span>`;
  }
  trackButtons.forEach(button => button.addEventListener("click", () => showTrack(button.dataset.fw)));
  showTrack("zero");
})();

// Interactive Homepage Top-5 Leaderboard Spotlight (#home-standings)
(() => {
  const sec = $("home-standings");
  const zeroBody = $("hs-zero-body");
  const fewBody = $("hs-few-body");
  if (!sec || !zeroBody || !fewBody || typeof results === "undefined") return;

  const makeModelCell = (name, idx) => {
    const rkCls = idx === 0 ? " r1" : idx === 1 ? " r2" : idx === 2 ? " r3" : "";
    const iconFile = (typeof modelIcons !== "undefined" && modelIcons[name]) || "";
    const initials = name.replace(/[^A-Za-z0-9]/g, "").slice(0, 2).toUpperCase() || name[0];
    return `<td class="hs-cell-model"><div class="hs-id"><span class="hs-rk${rkCls}">${idx + 1}</span><span class="hs-logo">${iconFile ? `<img src="${assetRoot}logos/${iconFile}" alt="" loading="lazy" decoding="async">` : initials}</span><span class="hs-name">${name}</span></div></td>`;
  };

  if (results[1] && results[1].length) {
    const zeroMore = $("hs-zero-more");
    if (zeroMore) zeroMore.textContent = `All ${results[1].length} →`;
    const bestSR = Math.max(...results[1].map(r => r[1][0]));
    const bestPS = Math.max(...results[1].map(r => r[2][0]));
    const bestSafe = Math.max(...results[1].map(r => r[3][0]));
    const top5Zero = results[1].slice().sort((a, b) => zeroShotScores(b)[0] - zeroShotScores(a)[0]).slice(0, 5);
    zeroBody.innerHTML = top5Zero.map((row, i) => {
      const [name, srArr, psArr, safeArr] = row;
      const [overall] = zeroShotScores(row);
      const sr = srArr[0];
      const ps = psArr[0];
      const safe = safeArr[0];
      const tip = `Score: ${overall.toFixed(2)} · SR: ${sr.toFixed(1)}% · PS: ${ps.toFixed(1)}% · Safety: ${safe.toFixed(1)}`;
      return `<tr${i === 0 ? ' class="is-lead"' : ""}>${makeModelCell(name, i)}<td class="hs-cell-ov" title="${tip}"><strong class="hs-ov-score">${overall.toFixed(2)}</strong><span class="hs-dual"><span class="hs-m-sr${sr === bestSR ? " is-best" : ""}">${sr.toFixed(1)}%</span><span class="hs-m-sep">/</span><span class="hs-m-ps${ps === bestPS ? " is-best" : ""}">${ps.toFixed(1)}%</span><span class="hs-m-sep">/</span><span class="hs-m-safe${safe === bestSafe ? " is-best" : ""}">${safe.toFixed(1)}</span></span></td></tr>`;
    }).join("");
  }

  if (results[0] && results[0].length) {
    const fewMore = $("hs-few-more");
    if (fewMore) fewMore.textContent = `All ${results[0].length} →`;
    const bestSR = Math.max(...results[0].map(r => r[1][0]));
    const bestPS = Math.max(...results[0].map(r => r[2][0]));
    const top5Few = results[0].slice().sort((a, b) => b[1][0] - a[1][0]).slice(0, 5);
    fewBody.innerHTML = top5Few.map((row, i) => {
      const [name, srArr, psArr] = row;
      const sr = srArr[0];
      const ps = psArr[0];
      const tip = `SR: ${sr.toFixed(1)}% · PS: ${ps.toFixed(1)}`;
      return `<tr${i === 0 ? ' class="is-lead"' : ""}>${makeModelCell(name, i)}<td class="hs-cell-ov" title="${tip}"><span class="hs-dual hs-dual-few"><span class="hs-m-sr${sr === bestSR ? " is-best" : ""}">${sr.toFixed(1)}%</span><span class="hs-m-sep">/</span><span class="hs-m-ps${ps === bestPS ? " is-best" : ""}">${ps.toFixed(1)}</span></span></td></tr>`;
    }).join("");
  }
})();

// Cursor-position hover tracker for Nine safety dimensions (.safety-matrix)
(() => {
  const table = document.querySelector(".safety-matrix");
  if (!table) return;
  table.addEventListener("pointermove", e => {
    const tr = e.target.closest("tbody tr:not(.safety-band)");
    if (!tr) return;
    const rect = tr.getBoundingClientRect();
    tr.style.setProperty("--mx", Math.round(e.clientX - rect.left) + "px");
    const cell = e.target.closest("td, th");
    if (cell && cell.parentElement === tr) {
      table.dataset.hoverCol = String(cell.cellIndex + 1);
    }
  });
  table.addEventListener("pointerleave", () => {
    delete table.dataset.hoverCol;
  });
})();

