"use strict";

(() => {
  const panel = $("panel-map");
  const scene = $("map-scene");
  const route = $("map-route");
  const pins = $("map-pins");
  const popover = $("map-popover");
  const viewport = $("map-window");
  if (!panel || !scene || !route || !pins || typeof results === "undefined") return;

  const toolsEl = panel.querySelector(".map-tools");
  if (toolsEl && !toolsEl.querySelector(".map-swipe-hint")) {
    const hint = document.createElement("span");
    hint.className = "map-swipe-hint";
    hint.setAttribute("aria-hidden", "true");
    hint.textContent = "← Swipe panorama →";
    toolsEl.append(hint);
  }

  const official = results[1].map(row => ({name: row[0], scores: zeroShotScores(row)}));
  const metric = 0; // Locked to safety-adjusted overall score
  let pinnedName = null;

  let markerByName = new Map();
  let stemByName = new Map();
  let rowByName = new Map();

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function vector(tag, attributes, text, parent = route) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }

  function logo(name, size = 18) {
    const file = Object.hasOwn(modelIcons, name) && modelIcons[name];
    if (!file) return element("span", name.slice(0, 2).toUpperCase(), "map-initials");
    const image = new Image(size, size);
    image.src = assetRoot + "logos/" + file;
    image.alt = "";
    return image;
  }

  function formatScore(value) {
    return value.toFixed(2);
  }

  function boxHitsBox(a, b, pad = 6) {
    return !(a.right + pad <= b.left || b.right + pad <= a.left || a.bottom + pad <= b.top || b.bottom + pad <= a.top);
  }

  function clearFocus() {
    panel.classList.remove("has-focus");
    for (const m of markerByName.values()) {
      m.classList.remove("is-active");
      m.setAttribute("aria-expanded", "false");
    }
    for (const s of stemByName.values()) s.classList.remove("is-active");
  }

  function dismiss() {
    pinnedName = null;
    clearFocus();
    if (popover) popover.hidden = true;
  }

  function showPopover(button, row) {
    if (!popover) return;
    const grid = element("div", undefined, "map-score-grid");
    popover.classList.toggle("is-pinned", pinnedName === row.name);
    for (const label of ["Model", "Lab", "Tabletop", "Overall"]) grid.append(element("b", label));
    const identity = element("span", row.name);
    identity.prepend(logo(row.name, 16));
    grid.append(identity);
    for (const index of [1, 2, 0]) {
      grid.append(element("span", formatScore(row.scores[index]), index === metric ? "map-current" : ""));
    }
    popover.replaceChildren(grid);
    popover.hidden = false;
    const anchor = button.getBoundingClientRect();
    const pr = panel.getBoundingClientRect();
    const x = anchor.left + anchor.width / 2 - pr.left - popover.offsetWidth / 2;
    const y = anchor.top - pr.top - popover.offsetHeight - 12;
    popover.style.left = Math.max(8, Math.min(pr.width - popover.offsetWidth - 8, x)) + "px";
    popover.style.top = (y < viewport.offsetTop ? anchor.bottom - pr.top + 14 : y) + "px";
  }

  function focusModel(name, { withPopover = false, scrollInto = false } = {}) {
    clearFocus();
    if (!name) {
      if (popover) popover.hidden = true;
      return;
    }
    finish();
    const m = markerByName.get(name);
    const s = stemByName.get(name);
    const r = rowByName.get(name);
    if (!m || !r) return;
    panel.classList.add("has-focus");
    m.classList.add("is-active");
    if (s) s.classList.add("is-active");
    if (pinnedName === name) {
      m.setAttribute("aria-expanded", "true");
    }
    if (scrollInto && viewport.scrollWidth > viewport.clientWidth + 4) {
      const targetLeft = parseFloat(m.style.left) - viewport.clientWidth / 2;
      viewport.scrollTo({
        left: Math.max(0, Math.min(viewport.scrollWidth - viewport.clientWidth, targetLeft)),
        behavior: reduced.matches ? "instant" : "smooth",
      });
    }
    if (withPopover) showPopover(m, r);
    else if (popover) popover.hidden = true;
  }

  // The rover reveals the existing score axis. It never travels past the best score.
  // A lightweight SVG vehicle with a sprung head, rotating hubs and a swinging tassel.
  function rover() {
    const body = vector("g", {class:"map-rover"});
    body.innerHTML = `
      <ellipse cx="0" cy="0" rx="19" ry="3" fill="#103670" opacity=".2"/>
      <g stroke="#152d50" stroke-width="1.7">
        <rect x="-16" y="-13" width="32" height="10" rx="5" fill="#5687ee"/>
        <path d="M-10 -10h20" stroke="#cceaff" stroke-width="2.5"/>
        <rect x="-19" y="-11" width="4" height="4" rx="1.5" fill="#ff9d3c"/>
        <path d="M14 -10h3" stroke="#fff5ad" stroke-width="3"/>
        <g class="rover-head">
          <rect x="-15" y="-35" width="32" height="24" rx="10" fill="#fbfdff"/>
          <rect x="-11" y="-31" width="26" height="16" rx="7" fill="#102948"/>
          <path d="M-6 -27q4 -3 10 -2" stroke="#315782"/>
          <path class="rover-eyes" d="M0 -25v4m9 -4v4" stroke="#56f6e2" stroke-width="3.2"/>
          <circle cx="-15" cy="-22" r="3" fill="#79a8fb"/>
          <path d="M-10 -35v-6h19v6Q0 -31 -10 -35" fill="#234f95"/>
          <path d="M-19 -42L0 -49l19 7-19 7z" fill="#163669"/>
          <g class="rover-tassel" stroke="#ffaf22" stroke-width="2">
            <path d="M0 -42l-16 1-4 10"/>
            <path d="M-20 -31l-1 3" stroke-width="4"/>
          </g>
        </g>
      </g>`;
    const wheels = [-10,10].map(cx => {
      const hub = vector("g",{transform:"translate("+cx+" -5)"},undefined,body);
      vector("circle",{r:5.5,fill:"#132847",stroke:"#f8fbff","stroke-width":1},undefined,hub);
      vector("circle",{r:2.9,fill:"#93c5fd"},undefined,hub);
      return vector("path",{d:"M0 0v-2",stroke:"#214475","stroke-width":1.8},undefined,hub);
    });
    return {body,wheels,head:body.querySelector(".rover-head"),eyes:body.querySelector(".rover-eyes"),tassel:body.querySelector(".rover-tassel")};
  }

  const journey = 3350, duration = journey + 1250;
  const clamp = t => Math.max(0, Math.min(t, 1));
  const ease = t => 1 - (1 - t) ** 3;
  let elapsed = reduced.matches ? duration : 0;
  let visible = false, frame = 0, last = null, draw;
  function tick(now) {
    frame = 0;
    if (last !== null) elapsed = Math.min(duration, elapsed + now - last);
    last = now;
    draw(elapsed);
    schedule();
  }
  function schedule() {
    if (elapsed >= duration || !visible || document.hidden || !draw) {
      cancelAnimationFrame(frame);
      frame = 0;
      last = null;
    } else if (!frame) frame = requestAnimationFrame(tick);
  }
  function finish() {
    if (elapsed === duration) return;
    elapsed = duration;
    if (draw) draw(elapsed);
    schedule();
  }
  reduced.addEventListener("change", () => { if (reduced.matches) finish(); });
  document.addEventListener("visibilitychange", schedule);
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting && entry.intersectionRatio >= .2;
      schedule();
    }, {threshold:[0,.2]}).observe(viewport);
  } else visible = true;

  function animateRoute(items, best, x, y, mobile) {
    const track = route.querySelector(".map-achieved");
    const length = track.getTotalLength();
    const bot = rover();
    const glow = vector("circle", {cx:x(best),cy:y(best),stroke:"#f59e0b","stroke-width":2});
    const flag = route.querySelector(".map-flag");
    const leader = items.find(it => it.isLeader);
    const flecks = Array.from({length:9}, (_,i) => {
      const angle = i * 2 * Math.PI / 9;
      const ray = vector("path",{stroke:i%2 ? "#ffab20" : "#fff","stroke-width":2.7});
      return {ray, dx:Math.cos(angle),dy:Math.sin(angle)};
    });
    const dots = route.querySelector(".map-dots").children;
    const stops = items.map((it,i) => ({
      ...it, pin:markerByName.get(it.row.name), line:stemByName.get(it.row.name),
      dot:dots[i],
      // Offset the reveal so the wheels clear the stems, even for close scores.
      start:it.isLeader ? journey+210 : Math.min(journey+110, journey*it.val/(best||1)+310)
    }));
    return ms => {
      const end = ms === duration;
      const progress = clamp(ms/journey), val = best*progress;
      const fade = clamp((ms-journey)/240);
      const scale = (mobile ? .69 : 1) * (1 - fade);
      const incline = Math.atan2(y(val+.1)-y(val),x(val+.1)-x(val))*180/Math.PI;
      track.style.strokeDasharray = end ? "" : length+" "+(length+1);
      track.style.strokeDashoffset = end ? "" : length*(1-progress);
      bot.body.setAttribute("transform", "translate("+x(val)+" "+y(val)+") rotate("+incline+") scale("+scale+")");
      bot.head.setAttribute("transform", "translate(0 "+(Math.sin(ms/61)*.85)+")");
      bot.tassel.setAttribute("transform","rotate("+(5+6*Math.sin(ms/124))+" 0 -42)");
      bot.eyes.setAttribute("opacity", ms%1490 > 1380 ? 0 : 1);
      for (const w of bot.wheels) w.setAttribute("transform", "rotate("+ (x(val)-x(0))*12 +")");
      if (flag) {
        const wave = Math.sin(ms/175)*(1-clamp((ms-duration+450)/450));
        flag.setAttribute("d","M"+x(100)+" "+(y(100)-44)+"q13 "+(3+wave*7)+" 26 "+(6-wave*3)+"q-13 "+(4.5+wave*7)+" -26 "+(9+wave*3)+"z");
      }
      for (const it of stops) {
        const t = clamp((ms-it.start)/(it.isLeader ? 520 : 410));
        const rise = ease(t);
        const pop = 1+2.6*(t-1)**3+1.6*(t-1)**2;
        it.pin.style.visibility = t ? "" : "hidden";
        it.pin.style.transform = t === 1 ? "" : "translate(-50%, -50%) translateY("+((it.py-it.cy)*(1-rise))+"px) scale("+pop+")";
        it.line.setAttribute("y2", (it.py+(it.cy-it.py+(it.side==="below"?-1:1)*(it.r+1))*rise).toFixed(1));
        it.line.style.visibility = t ? "" : "hidden";
        it.dot.style.visibility = it.val <= val ? "" : "hidden";
      }
      const ring = clamp((ms-journey)/650);
      glow.setAttribute("r", 5+ease(ring)*26);
      glow.setAttribute("opacity", ring ? 1-ring : 0);
      const burst = clamp((ms-journey-440)/710);
      for (const {ray,dx,dy} of flecks) {
        const radius = leader.r + 4 + 17*ease(burst);
        const inner = radius - 7*Math.sin(Math.PI*burst);
        ray.setAttribute("d", "M"+(leader.cx+dx*inner)+" "+(leader.cy+dy*inner)+"L"+(leader.cx+dx*radius)+" "+(leader.cy+dy*radius));
        ray.setAttribute("opacity",burst ? 1-burst : 0);
      }
    };
  }

  function render() {
    const width = scene.clientWidth, height = scene.clientHeight;
    if (!width) return;
    dismiss();
    route.replaceChildren();
    pins.replaceChildren();
    markerByName = new Map();
    stemByName = new Map();

    const isMobile = width < 820;
    const rowsAsc = [...official].sort((a, b) => a.scores[metric] - b.scores[metric]);
    rowByName = new Map(rowsAsc.map(r => [r.name, r]));

    const score = row => row.scores[metric];
    const best = score(rowsAsc.at(-1));
    const middle = Math.floor(rowsAsc.length / 2);
    const median = (score(rowsAsc[middle]) + score(rowsAsc.at(-middle - 1))) / 2;
    $("map-overview").replaceChildren(
      element("strong", formatScore(best)),
      element("b", "Best overall score"),
      element("span", "Median " + formatScore(median) + " · " + rowsAsc.length + " models"),
    );


    // Linear score axis; vertical curve follows the landscape.
    const start = width * .09, step = width * .00665;
    const yBase = height * .63, yTop = isMobile ? Math.round(height * .26) : 116;
    const x = value => start + step * value;
    const y = value => yBase - (yBase - yTop) * (1 - Math.cos(Math.PI * value / 100)) / 2;
    function trail(from, to) {
      const points = [[x(from), y(from)]];
      for (let i = Math.floor(from) + 1; i < to; i++) points.push([x(i), y(i)]);
      points.push([x(to), y(to)]);
      return "M" + points.join(" L");
    }
    vector("path", {d: trail(0, 100), class: "map-base"});
    vector("path", {d: trail(0, best), class: "map-achieved"});
    vector("path", {d: trail(best, 100), class: "map-ahead"});
    for (const tick of [0, 20, 40, 60, 80, 100]) {
      vector("circle", {cx: x(tick), cy: y(tick), r: isMobile ? 3.2 : 4, class: "map-stop"});
      vector("text", {x: x(tick), y: y(tick) + (isMobile ? 19 : 24), class: "map-tick"}, String(tick));
    }
    const showFlag = x(100) - x(best) > 34;
    if (showFlag) {
      vector("path", {d: "M" + x(100) + " " + y(100) + "v-43", class: "map-pole"});
      vector("path", {d: "M" + x(100) + " " + (y(100) - 44) + "l26 6-26 9z", fill: "#e56732", class: "map-flag"});
    }

    const stemsGroup = vector("g", {class: "map-stems"});
    route.insertBefore(stemsGroup, route.querySelector("text"));
    const dotsGroup = vector("g", {class: "map-dots"});

    const overview = $("map-overview");
    const fixedBoxes = [{
      left: 0, top: 0,
      right: overview.offsetLeft + overview.offsetWidth + (isMobile ? 6 : 12),
      bottom: overview.offsetTop + overview.offsetHeight + (isMobile ? 4 : 10),
    }];
    if (showFlag) fixedBoxes.push({ left: x(100) - 10, top: y(100) - 54, right: x(100) + 32, bottom: y(100) + 4 });
    for (const tick of [0, 20, 40, 60, 80, 100]) {
      fixedBoxes.push({ left: x(tick) - (isMobile ? 10 : 24), top: y(tick) + 4, right: x(tick) + (isMobile ? 10 : 24), bottom: y(tick) + (isMobile ? 22 : 30) });
    }
    // Strictly protect lower-left lab robot arm & lower-right foreground workers
    fixedBoxes.push({ left: 0, top: y(22) - 4, right: width * .24, bottom: height });
    fixedBoxes.push({ left: width * .56, top: height * .54, right: width, bottom: height });

    const placedDiscs = [];
    const items = rowsAsc.map(row => {
      const val = score(row);
      const isLeader = val === best;
      const r = isLeader ? (isMobile ? 17 : 20) : (isMobile ? 11 : 14);
      return { row, val, px: x(val), py: y(val), isLeader, r };
    });

    // Reserve #1 leader FIRST at its exact vertical X position (dx = 0)
    const leaderItem = items.find(it => it.isLeader);
    if (leaderItem) {
      leaderItem.cx = leaderItem.px;
      leaderItem.cy = leaderItem.py - (isMobile ? 36 : 50);
      leaderItem.side = "above";
      placedDiscs.push({
        left: leaderItem.cx - leaderItem.r,
        top: leaderItem.cy - leaderItem.r,
        right: leaderItem.cx + leaderItem.r,
        bottom: leaderItem.cy + leaderItem.r,
      });
      // Reserve #1 permanent hero pill above leader disc
      fixedBoxes.push({
        left: leaderItem.cx - (isMobile ? 74 : 88),
        top: leaderItem.cy - leaderItem.r - (isMobile ? 28 : 36),
        right: leaderItem.cx + (isMobile ? 74 : 88),
        bottom: leaderItem.cy - leaderItem.r - 4,
      });
    }

    // Place all other 10 models strictly vertically (cx === px, dx === 0)
    const others = items.filter(it => !it.isLeader);
    for (let i = 0; i < others.length; i++) {
      const it = others[i];
      const next = others[i + 1];
      const tightPairBelow = next && Math.abs(next.px - it.px) < (isMobile ? 9 : 12) && it.val >= 30 && it.val <= 50;

      // Build ordered candidate offsets: prefer lowest clean tier above; for tight mid-valley pairs put lower score directly below
      const aboveTiers = (isMobile ? [-24, -49, -74, -99, -124] : [-34, -68, -102, -136]).map(dy => ({ dy, side: "above" }));
      const belowTiers = (it.val >= (isMobile ? 20 : 30) && it.val <= 52)
        ? (isMobile ? [40, 68, 96] : [56, 90]).map(dy => ({ dy, side: "below" }))
        : [];
      const candidates = tightPairBelow ? [...belowTiers, ...aboveTiers] : [...aboveTiers, ...belowTiers];

      let chosen = null;
      const discPad = isMobile ? 2 : 6;
      const fixedPad = isMobile ? 2 : 4;
      for (const cand of candidates) {
        const cy = it.py + cand.dy;
        const box = { left: it.px - it.r, top: cy - it.r, right: it.px + it.r, bottom: cy + it.r };
        if (box.top < 8 || box.bottom > height - 8) continue;
        if (fixedBoxes.some(f => boxHitsBox(box, f, fixedPad))) continue;
        if (placedDiscs.some(d => boxHitsBox(box, d, discPad))) continue;
        chosen = { cy, side: cand.side, box };
        break;
      }
      if (!chosen) {
        const cy = Math.max(it.r + 12, it.py - 34);
        chosen = { cy, side: "above", box: { left: it.px - it.r, top: cy - it.r, right: it.px + it.r, bottom: cy + it.r } };
      }
      it.cx = it.px; // Strictly vertical: dx === 0!
      it.cy = chosen.cy;
      it.side = chosen.side;
      placedDiscs.push(chosen.box);
    }

    // Render stems (higher stems first, shorter stems on top), curve dots, and circular logo badges
    for (const it of items) {
      const edgeY = it.side === "below" ? it.cy - it.r - 1 : it.cy + it.r + 1;
      const stem = vector("line", {
        x1: it.px.toFixed(1),
        y1: it.py.toFixed(1),
        x2: it.cx.toFixed(1),
        y2: edgeY.toFixed(1),
        class: "map-stem-line" + (it.isLeader ? " is-leader" : ""),
        "data-model": it.row.name,
      }, undefined, stemsGroup);
      stemByName.set(it.row.name, stem);

      vector("circle", {
        cx: it.px.toFixed(1),
        cy: it.py.toFixed(1),
        r: it.isLeader ? 4.5 : 3.5,
        class: "map-point" + (it.isLeader ? " is-leader" : ""),
      }, undefined, dotsGroup);

      const btn = element("button", undefined, "map-marker");
      btn.type = "button";
      btn.classList.toggle("is-leader", it.isLeader);
      btn.classList.toggle("is-below", it.side === "below");
      btn.dataset.model = it.row.name;
      btn.dataset.side = it.side;
      btn.style.left = it.cx.toFixed(1) + "px";
      btn.style.top = it.cy.toFixed(1) + "px";
      btn.setAttribute("aria-expanded", "false");
      btn.setAttribute("aria-label", it.row.name + " " + formatScore(it.val));

      const disk = element("span", undefined, "map-disk");
      disk.append(logo(it.row.name, it.isLeader ? 24 : 16));
      btn.append(disk);

      // Permanent pill ONLY for #1 leader; on-hover/on-focus callout pill for all other 10 models
      const capText = it.row.name + " · " + formatScore(it.val);
      btn.append(element("span", capText, "map-caption"));

      btn.onpointerenter = e => {
        if (!pinnedName && e.pointerType === "mouse") focusModel(it.row.name, { withPopover: true });
      };
      btn.onpointerleave = () => { if (!pinnedName) focusModel(null); };
      btn.onfocus = () => { if (!pinnedName) focusModel(it.row.name, { withPopover: true }); };
      btn.onblur = () => { if (!pinnedName) focusModel(null); };
      btn.onclick = () => {
        if (pinnedName === it.row.name) { dismiss(); return; }
        pinnedName = it.row.name;
        focusModel(it.row.name, { withPopover: true, scrollInto: true });
      };
      markerByName.set(it.row.name, btn);
      pins.append(btn);
    }
    draw = animateRoute(items, best, x, y, isMobile);
    draw(elapsed);
    schedule();
  }

  document.addEventListener("pointerdown", event => {
    if (!event.target.closest(".map-marker, #map-popover")) dismiss();
  });
  document.addEventListener("keydown", event => { if (event.key === "Escape") dismiss(); });

  viewport.addEventListener("scroll", () => {
    if (popover && !popover.hidden) popover.hidden = true;
  });
  new ResizeObserver(render).observe(scene);
})();
