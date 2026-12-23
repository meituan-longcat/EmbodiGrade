"use strict";

(() => {
  const svg = document.getElementById("pt-mix-svg");
  const tip = document.getElementById("pt-mix-tooltip");
  const stage = svg ? svg.closest(".pt-mix-stage") : null;
  if (!svg || !tip || !stage) return;

  const NS = "http://www.w3.org/2000/svg";
  const points = [
    { pct: 0,   iwde: 3.6925, note: "Visual-dynamic only baseline", lx: 8,  ly: -4,  anchor: "start" },
    { pct: 10,  iwde: 3.6446, note: "Sharp gain from initial action mix", lx: 8,  ly: -11, anchor: "start" },
    { pct: 20,  iwde: 3.6068, note: "Optimal sweet spot (lowest IWDE)", lx: 0,  ly: 18,  anchor: "middle", best: true },
    { pct: 30,  iwde: 3.6241, note: "Slight regression beyond 20%", lx: 8,  ly: 14,  anchor: "start" },
    { pct: 50,  iwde: 3.6480, note: "Diminishing returns at 50% action", lx: 0,  ly: -12, anchor: "middle" },
    { pct: 75,  iwde: 3.6374, note: "Plateaus above the 20% optimum", lx: 0,  ly: 18,  anchor: "middle" },
    { pct: 100, iwde: 3.6474, note: "All-action mix trails 20% optimum", lx: -6, ly: -12, anchor: "end" },
  ];

  const bestIdx = points.findIndex(p => p.best);
  const bestIwde = points[bestIdx].iwde;

  const W = 440, H = 206;
  const pad = { top: 22, right: 20, bottom: 32, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const yMin = 3.585, yMax = 3.708;

  const xOf = pct => pad.left + (pct / 100) * plotW;
  const yOf = val => pad.top + ((yMax - val) / (yMax - yMin)) * plotH;

  const el = (tag, attrs = {}, text = null) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text !== null) node.textContent = text;
    return node;
  };

  // Gradient fill under curve
  const defs = el("defs");
  const grad = el("linearGradient", { id: "pt-mix-area-grad", x1: "0", y1: "0", x2: "0", y2: "1" });
  grad.append(
    el("stop", { offset: "0%", "stop-color": "#2563eb", "stop-opacity": "0.16" }),
    el("stop", { offset: "100%", "stop-color": "#2563eb", "stop-opacity": "0.01" }),
  );
  defs.append(grad);
  svg.append(defs);

  // Subtle emerald highlight column around the 20% sweet spot
  const bestX = xOf(points[bestIdx].pct);
  svg.append(el("rect", {
    x: (bestX - 18).toFixed(1),
    y: pad.top,
    width: 36,
    height: plotH,
    rx: 8,
    fill: "rgba(5, 150, 105, 0.06)",
  }));

  // Horizontal gridlines & Y ticks
  for (const tick of [3.60, 3.65, 3.70]) {
    const y = yOf(tick);
    svg.append(el("line", { class: "pt-mix-grid", x1: pad.left, y1: y.toFixed(1), x2: W - pad.right, y2: y.toFixed(1) }));
    svg.append(el("text", {
      class: "pt-mix-ylabel",
      x: pad.left - 8,
      y: (y + 3.5).toFixed(1),
      "text-anchor": "end",
    }, tick.toFixed(2)));
  }

  // Axes
  svg.append(el("line", { class: "pt-mix-axis", x1: pad.left, y1: pad.top - 4, x2: pad.left, y2: H - pad.bottom }));
  svg.append(el("line", { class: "pt-mix-axis", x1: pad.left, y1: H - pad.bottom, x2: W - pad.right, y2: H - pad.bottom }));
  svg.append(el("text", {
    class: "pt-mix-ytitle",
    x: 15,
    y: (pad.top + plotH / 2).toFixed(1),
    "text-anchor": "middle",
    transform: `rotate(-90 15 ${(pad.top + plotH / 2).toFixed(1)})`,
  }, "IWDE ↓"));

  // X ticks
  for (const p of points) {
    const x = xOf(p.pct);
    svg.append(el("line", { class: "pt-mix-axis", x1: x.toFixed(1), y1: H - pad.bottom, x2: x.toFixed(1), y2: H - pad.bottom + 4 }));
    svg.append(el("text", {
      class: "pt-mix-xlabel",
      x: x.toFixed(1),
      y: H - pad.bottom + 17,
      "text-anchor": "middle",
    }, p.pct + "%"));
  }

  // Area & line paths
  const coords = points.map(p => [xOf(p.pct), yOf(p.iwde)]);
  const lineD = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaD = `${lineD} L${coords[coords.length - 1][0].toFixed(1)},${(H - pad.bottom).toFixed(1)} L${coords[0][0].toFixed(1)},${(H - pad.bottom).toFixed(1)} Z`;
  svg.append(el("path", { d: areaD, fill: "url(#pt-mix-area-grad)" }));
  svg.append(el("path", { class: "pt-mix-line", d: lineD }));

  // Dynamic vertical crosshair
  const crosshair = el("line", {
    class: "pt-mix-crosshair is-best",
    x1: bestX.toFixed(1),
    y1: yOf(bestIwde).toFixed(1),
    x2: bestX.toFixed(1),
    y2: (H - pad.bottom).toFixed(1),
  });
  svg.append(crosshair);

  // Interactive nodes & hover tooltip
  const ptNodes = [];
  const ptDots = [];

  function setActive(idx) {
    const p = points[idx];
    const [cx, cy] = coords[idx];
    crosshair.setAttribute("x1", cx.toFixed(1));
    crosshair.setAttribute("x2", cx.toFixed(1));
    crosshair.setAttribute("y1", cy.toFixed(1));
    crosshair.classList.toggle("is-best", Boolean(p.best));

    ptNodes.forEach((g, i) => {
      const on = i === idx;
      g.classList.toggle("is-active", on);
      ptDots[i].setAttribute("r", on ? (points[i].best ? "6.2" : "5.8") : (points[i].best ? "5.4" : "4.4"));
    });
  }

  function showTip(idx, anchorDot) {
    const p = points[idx];

    tip.innerHTML =
      `<div class="pt-mix-tip-head"><strong>${p.pct}% action trajectory</strong></div>` +
      `<div class="pt-mix-tip-grid"><span>IWDE</span><strong>${p.iwde.toFixed(4)}</strong></div>` +
      `<div class="pt-mix-tip-note">${p.note}</div>`;

    tip.hidden = false;
    const stageRect = stage.getBoundingClientRect();
    const dotRect = anchorDot.getBoundingClientRect();
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    const dotCx = (dotRect.left + dotRect.width / 2) - stageRect.left;
    const dotTop = dotRect.top - stageRect.top;
    const dotBottom = dotRect.bottom - stageRect.top;

    const left = Math.max(6, Math.min(stageRect.width - tw - 6, dotCx - tw / 2));
    let top = dotTop - th - 12;
    if (top < 4) {
      top = dotBottom + 12;
    }
    tip.style.left = `${left.toFixed(1)}px`;
    tip.style.top = `${top.toFixed(1)}px`;
  }

  function hideTip() {
    tip.hidden = true;
  }

  points.forEach((p, idx) => {
    const [cx, cy] = coords[idx];
    const g = el("g", {
      class: "pt-mix-pt" + (p.best ? " is-best" : ""),
      tabindex: "0",
      role: "button",
      "aria-label": `${p.pct}% action trajectory data, IWDE ${p.iwde.toFixed(4)}${p.best ? ", lowest" : ""}`,
    });
    const dot = el("circle", { class: "pt-mix-dot", cx: cx.toFixed(1), cy: cy.toFixed(1), r: p.best ? "5.4" : "4.4" });
    g.append(
      el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: "16", fill: "transparent" }),
      el("circle", { class: "pt-mix-halo", cx: cx.toFixed(1), cy: cy.toFixed(1), r: "11" }),
      dot,
      el("text", {
        class: "pt-mix-val",
        x: (cx + p.lx).toFixed(1),
        y: (cy + p.ly).toFixed(1),
        "text-anchor": p.anchor,
      }, p.iwde.toFixed(4)),
    );
    g.addEventListener("pointerenter", () => {
      setActive(idx);
      showTip(idx, dot);
    });
    g.addEventListener("focus", () => {
      setActive(idx);
      showTip(idx, dot);
    });
    g.addEventListener("click", () => {
      setActive(idx);
      showTip(idx, dot);
    });
    g.addEventListener("blur", () => {
      hideTip();
      setActive(bestIdx);
    });
    g.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        setActive(idx);
        showTip(idx, dot);
      } else if (e.key === "Escape") {
        e.preventDefault();
        hideTip();
        setActive(bestIdx);
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const next = (idx + (e.key === "ArrowRight" ? 1 : -1) + points.length) % points.length;
        ptNodes[next].focus();
        setActive(next);
        showTip(next, ptDots[next]);
      }
    });
    svg.append(g);
    ptNodes.push(g);
    ptDots.push(dot);
  });

  svg.addEventListener("pointerleave", () => {
    hideTip();
    setActive(bestIdx);
  });
  setActive(bestIdx);
})();

(() => {
  const diagram = document.getElementById("pt-arch-diagram");
  if (!diagram) return;

  const statusEl = document.getElementById("pt-arch-status");
  const defaultStatus = statusEl ? statusEl.textContent.trim() : "";

  const stageInfo = {
    all: defaultStatus,
    pretrain: "Pretrain stage: comparing action-trajectory, compressed visual-dynamic, and static-image targets.",
    posttrain: "Post-train stage: all three paradigms adapt to downstream action queries with a shared action head.",
  };

  const tokInfo = {
    given: "given input: task prompt and RGB observations fed as conditioning context.",
    action: "action: continuous action-trajectory queries and predicted action tokens.",
    dynamic: "visual dynamic: latent motion tokens compressed between keyframes — drives strongest scaling.",
    static: "static image: full-frame visual reconstruction tokens in pixel/patch space.",
  };

  const paradigmInfo = {
    action: "Action trajectory — predicts action tokens directly from task + image context.",
    dynamic: "Visual dynamic — best single-target scaling via compressed inter-frame motion tokens.",
    static: "Visual static — reconstructs future static frames before post-training action adaptation.",
  };

  let pinnedTok = "";
  let focusedParadigm = "";

  const stageBtns = Array.from(diagram.querySelectorAll(".pt-arch-stages button[data-stage]"));
  const legBtns = Array.from(diagram.querySelectorAll(".pt-arch-leg[data-tok]"));
  const paradigmEls = Array.from(diagram.querySelectorAll("[data-paradigm]"));

  function updateStatus(msg) {
    if (statusEl) statusEl.textContent = msg || defaultStatus;
  }

  function applyTok(tok) {
    if (tok) {
      diagram.dataset.hlTok = tok;
      updateStatus(tokInfo[tok] || defaultStatus);
    } else {
      delete diagram.dataset.hlTok;
      if (focusedParadigm) updateStatus(paradigmInfo[focusedParadigm]);
      else updateStatus(defaultStatus);
    }
  }

  function setParadigm(paradigm) {
    focusedParadigm = focusedParadigm === paradigm ? "" : paradigm;
    if (focusedParadigm) diagram.dataset.focusParadigm = focusedParadigm;
    else delete diagram.dataset.focusParadigm;
    paradigmEls.forEach(el => {
      const on = el.dataset.paradigm === focusedParadigm;
      el.classList.toggle("is-focused", on);
      if (el.tagName === "BUTTON") el.setAttribute("aria-pressed", String(on));
    });
    if (focusedParadigm) updateStatus(paradigmInfo[focusedParadigm]);
    else if (pinnedTok) updateStatus(tokInfo[pinnedTok]);
    else updateStatus(defaultStatus);
  }

  stageBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      const stage = btn.dataset.stage || "all";
      stageBtns.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
      if (stage === "all") delete diagram.dataset.focusStage;
      else diagram.dataset.focusStage = stage;
      updateStatus(stageInfo[stage] || defaultStatus);
    });
  });

  legBtns.forEach(btn => {
    const tok = btn.dataset.tok || "";
    btn.addEventListener("mouseenter", () => applyTok(tok));
    btn.addEventListener("mouseleave", () => applyTok(pinnedTok));
    btn.addEventListener("click", () => {
      pinnedTok = pinnedTok === tok ? "" : tok;
      legBtns.forEach(b => b.setAttribute("aria-pressed", String((b.dataset.tok || "") === pinnedTok)));
      applyTok(pinnedTok);
    });
  });

  paradigmEls.forEach(el => {
    const paradigm = el.dataset.paradigm || "";
    el.addEventListener("click", () => setParadigm(paradigm));
    if (el.tagName !== "BUTTON") {
      el.addEventListener("keydown", e => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          setParadigm(paradigm);
        }
      });
    }
  });
})();

(() => {
  const diagram = document.getElementById("pt-mid-diagram");
  if (!diagram) return;

  const statusEl = document.getElementById("pt-mid-status");
  const defaultStatus = statusEl ? statusEl.textContent.trim() : "";

  const tokInfo = {
    given: "given: task prompt and history frames conditioning the mid-training rollout.",
    dynamic: "dynamic: latent visual motion token capturing inter-frame dynamics.",
    action: "action: action query → predicted continuous action trajectory.",
    caption: "dense caption: fine-grained scene and action description target aligned with history observations and action prediction.",
  };

  let pinnedTok = "";
  const toks = Array.from(diagram.querySelectorAll(".pt-atok[data-tok]"));
  const legs = Array.from(diagram.querySelectorAll(".pt-arch-leg[data-tok]"));

  function applyTok(tok) {
    if (tok) {
      diagram.dataset.hlTok = tok;
      if (statusEl) statusEl.textContent = tokInfo[tok] || defaultStatus;
    } else {
      delete diagram.dataset.hlTok;
      if (statusEl) statusEl.textContent = defaultStatus;
    }
  }

  function togglePin(tok) {
    pinnedTok = pinnedTok === tok ? "" : tok;
    legs.forEach(b => b.setAttribute("aria-pressed", String((b.dataset.tok || "") === pinnedTok)));
    applyTok(pinnedTok);
  }

  [...toks, ...legs].forEach(el => {
    const tok = el.dataset.tok || "";
    el.addEventListener("mouseenter", () => applyTok(tok));
    el.addEventListener("focus", () => applyTok(tok));
    el.addEventListener("mouseleave", () => applyTok(pinnedTok));
    el.addEventListener("blur", () => applyTok(pinnedTok));
    el.addEventListener("click", () => togglePin(tok));
    if (el.tagName !== "BUTTON") {
      el.addEventListener("keydown", e => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          togglePin(tok);
        }
      });
    }
  });
})();
