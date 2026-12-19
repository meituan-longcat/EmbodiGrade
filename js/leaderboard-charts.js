"use strict";

// Interactive Leaderboard Analytics: RLE-Caliber Pareto Efficiency Curve + Graduation Progress
(() => {
  const card = $("analytics-card");
  if (!card || typeof results === "undefined" || typeof zeroUsage === "undefined") return;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const tip = $("analytics-tooltip");
  const scatterSvg = $("scatter-svg");
  const scatterLegend = $("scatter-legend");
  const gradSvg = $("graduation-svg");
  const gradKpis = $("grad-kpis");

  let activeView = "scatter";
  let xKey = "cost";
  let xScale = "log";
  let hasEnteredView = false;
  let doneTimer = null;

  function el(tag, attrs = {}, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function fmtCost(v) { return v == null ? "Unpriced (self-hosted)" : "$" + v.toFixed(2); }
  function fmtOutK(v) { return v == null ? "—" : v >= 1000 ? (v / 1000).toFixed(2) + "M" : v.toFixed(1) + "K"; }
  function fmtTotM(v) { return v == null ? "—" : v.toFixed(2) + "M"; }

  function fmtXShort(key, v) {
    if (v == null) return "Unpriced";
    if (key === "cost") return "$" + v.toFixed(2);
    if (key === "outK") return fmtOutK(v);
    return fmtTotM(v);
  }

  function fmtTick(key, v) {
    if (key === "cost") return "$" + v;
    if (key === "outK") {
      if (v === 0) return "0";
      return v >= 1000 ? (v / 1000).toFixed(v % 1000 === 0 ? 0 : 1) + "M" : Math.round(v) + "K";
    }
    return v === 0 ? "0" : Math.round(v) + "M";
  }

  const X_META = {
    cost: {
      axisLog: "AVERAGE COST PER TASK · USD, LOG SCALE",
      axisLin: "AVERAGE COST PER TASK · USD, LINEAR SCALE",
      better: "↖ BETTER: HIGHER SCORE, LOWER COST",
      legendWord: "cost",
      ticksLinear: [0, 20, 40, 60, 80, 100, 120],
      ticksLog: [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100],
      linMax: 120,
      logMin: 0.06,
      logMax: 155,
      meta: "11 MODELS · OVERALL SCORE",
    },
    outK: {
      axisLog: "AVERAGE OUTPUT TOKENS PER TASK · LOG SCALE",
      axisLin: "AVERAGE OUTPUT TOKENS PER TASK · LINEAR SCALE",
      better: "↖ BETTER: HIGHER SCORE, FEWER OUTPUT TOKENS",
      legendWord: "output tokens",
      ticksLinear: [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000],
      ticksLog: [50, 100, 200, 500, 1000, 2000, 4000],
      linMax: 4200,
      logMin: 50,
      logMax: 4200,
      meta: "11 MODELS · OVERALL SCORE",
    },
    totM: {
      axisLog: "AVERAGE TOTAL TOKENS PER TASK · LOG SCALE",
      axisLin: "AVERAGE TOTAL TOKENS PER TASK · LINEAR SCALE",
      better: "↖ BETTER: HIGHER SCORE, FEWER TOTAL TOKENS",
      legendWord: "total tokens",
      ticksLinear: [0, 30, 60, 90, 120, 150, 180, 210],
      ticksLog: [15, 25, 40, 60, 100, 150, 200],
      linMax: 215,
      logMin: 15,
      logMax: 205,
      meta: "11 MODELS · OVERALL SCORE",
    },
  };

  function showTip(anchorEvt, html, anchorEl) {
    if (!tip) return;
    tip.innerHTML = html;
    tip.hidden = false;
    const cardRect = card.getBoundingClientRect();
    const tw = tip.offsetWidth || 252;
    const th = tip.offsetHeight || 152;
    let cx, cy, anchorTop = null, anchorBottom = null;
    const target = anchorEl || (anchorEvt && anchorEvt.currentTarget);
    if (target && target.getBoundingClientRect) {
      const r = target.getBoundingClientRect();
      cx = r.left + r.width / 2 - cardRect.left;
      anchorTop = r.top - cardRect.top;
      anchorBottom = r.bottom - cardRect.top;
      cy = anchorTop;
    } else if (anchorEvt && typeof anchorEvt.clientX === "number") {
      cx = anchorEvt.clientX - cardRect.left;
      cy = anchorEvt.clientY - cardRect.top;
    } else {
      cx = cardRect.width / 2;
      cy = cardRect.height / 2;
    }
    let left = cx - tw / 2;
    left = Math.max(10, Math.min(left, cardRect.width - tw - 10));
    let top = (anchorTop !== null ? anchorTop : cy) - th - 14;
    if (top < 10) top = (anchorBottom !== null ? anchorBottom : cy) + 14;
    top = Math.max(10, Math.min(top, cardRect.height - th - 10));
    tip.style.left = Math.round(left) + "px";
    tip.style.top = Math.round(top) + "px";
  }

  function hideTip() {
    if (tip) tip.hidden = true;
  }

  function computePareto(pts) {
    const sorted = [...pts].sort((a, b) => a.xVal - b.xVal || b.sr - a.sr);
    const frontier = [];
    let best = -1;
    for (const p of sorted) {
      if (p.sr > best) {
        best = p.sr;
        frontier.push(p);
      }
    }
    return frontier;
  }

  function zeroTipHtml(d) {
    const g = computeGrade(d.sr);
    const u = d.usage;
    const icon = modelIcons[d.name] ? `<img src="${assetRoot}logos/${modelIcons[d.name]}" alt="" class="tip-logo">` : "";
    return `
      <div class="tip-head">${icon}<strong>${d.name}</strong><span class="grade-badge grade-${g.tier}">${g.label}</span></div>
      <div class="tip-grid">
        <span>Overall Score</span><b>${d.sr.toFixed(2)}</b>
        <span>Lab / Tabletop</span><b>${d.lab.toFixed(2)} / ${d.tab.toFixed(2)}</b>
        <span>Avg Cost / Task</span><b>${fmtCost(u.cost)}</b>
        <span>Output / Total Tok</span><b>${fmtOutK(u.outK)} / ${fmtTotM(u.totM)}</b>
        <span>Avg Moves / Task</span><b>${u.moves.toFixed(1)}</b>
      </div>`;
  }

  function segHitsBox(x1, y1, x2, y2, b) {
    const steps = Math.max(10, Math.ceil(Math.hypot(x2 - x1, y2 - y1) / 14));
    for (let k = 0; k <= steps; k++) {
      const t = k / steps, x = x1 + (x2 - x1) * t, y = y1 + (y2 - y1) * t;
      if (x >= b.x - 3 && x <= b.x + b.w + 3 && y >= b.y - 3 && y <= b.y + b.h + 3) return true;
    }
    return false;
  }

  function boxesOverlap(a, b, pad = 5) {
    return !(a.x + a.w + pad <= b.x || b.x + b.w + pad <= a.x || a.y + a.h + pad <= b.y || b.y + b.h + pad <= a.y);
  }

  function makeMeasurer(svg) {
    const probe = el("text", { x: -9999, y: -9999, visibility: "hidden" });
    svg.append(probe);
    return (text, cls, fallbackCharW) => {
      probe.setAttribute("class", cls);
      probe.textContent = text;
      let w = 0;
      try { w = probe.getComputedTextLength(); } catch { w = 0; }
      return Math.ceil(w > 4 ? w : text.length * fallbackCharW);
    };
  }

  function placeBareLabels(items, bounds, fixedObstacles, discBoxes, fSegs) {
    const placed = [];
    const order = [...items].sort((a, b) =>
      (b.isFrontier - a.isFrontier) || (a.isGhost - b.isGhost) || (b.sr - a.sr)
    );

    for (const item of order) {
      const w = item.labelW;
      const h = item.labelH;
      const r = item.r;
      const px = item.px, py = item.py;
      const cands = [];

      if (item.isGhost) {
        // Right-aligned cleanly above or below the ghost disc, or left past any staggered ghost disc
        cands.push([px + r - w, py - r - h - 7, "end", 2]);
        cands.push([px + r - w, py + r + 7, "end", 6]);
        for (const dx of [r + 10, r + 24, r + 48, r + 62]) {
          cands.push([px - dx - w, py - h / 2, "end", (dx - r) * 0.45]);
          cands.push([px - dx - w, py - h - 4, "end", (dx - r) * 0.45 + 10]);
          cands.push([px - dx - w, py + 4, "end", (dx - r) * 0.45 + 12]);
        }
      } else {
        const gaps = [
          { d: r + 9, pen: 0 },
          { d: r + 18, pen: 24 },
          { d: r + 30, pen: 58 },
          { d: r + 46, pen: 105 },
          { d: r + 66, pen: 165 },
        ];
        const nearRight = px > bounds.x1 - w - r - 24;
        for (const { d, pen } of gaps) {
          // Top-centered & bottom-centered (great for frontier peaks)
          cands.push([px - w / 2, py - d - h, "middle", pen + (item.isFrontier ? 0 : 12)]);
          cands.push([px - w / 2, py + d, "middle", pen + 16]);
          // Right & left centered
          cands.push([px + d, py - h / 2, "start", pen + (nearRight ? 18 : (item.isFrontier ? 6 : 2))]);
          cands.push([px - d - w, py - h / 2, "end", pen + (nearRight ? 4 : (item.isFrontier ? 8 : 6))]);
          // 4 diagonals
          cands.push([px - d * 0.85 - w, py - d * 0.72 - h, "end", pen + 14]);
          cands.push([px + d * 0.85, py - d * 0.72 - h, "start", pen + 14]);
          cands.push([px + d * 0.85, py + d * 0.72, "start", pen + 18]);
          cands.push([px - d * 0.85 - w, py + d * 0.72, "end", pen + 20]);
        }
        // Extra vertical escape columns for tight linear clusters
        for (const oy of [-58, 44, -84, 70]) {
          cands.push([px + r + 10, py + oy - h / 2, "start", 145 + Math.abs(oy)]);
          cands.push([px - r - 10 - w, py + oy - h / 2, "end", 150 + Math.abs(oy)]);
          cands.push([px - w / 2, py + oy - h / 2, "middle", 155 + Math.abs(oy)]);
        }
      }

      let best = null, bestScore = Infinity;
      for (const [rx, ry, anchor, basePen] of cands) {
        const bx = Math.max(bounds.x0, Math.min(rx, bounds.x1 - w));
        const by = Math.max(bounds.y0, Math.min(ry, bounds.y1 - h));
        const box = { x: bx, y: by, w, h, anchor };
        let score = basePen;
        for (const p of placed) if (boxesOverlap(box, p, 6)) score += 90000;
        for (const o of fixedObstacles) if (boxesOverlap(box, o, 7)) score += 75000;
        for (const d of discBoxes) if (boxesOverlap(box, d, 4)) score += 60000;
        for (const s of fSegs) if (segHitsBox(s[0], s[1], s[2], s[3], box)) score += 260;
        const clamped = Math.hypot(bx - rx, by - ry);
        if (clamped > 1) score += 90 + clamped * 2.5;
        const cx = Math.max(bx, Math.min(px, bx + w));
        const cy = Math.max(by, Math.min(py, by + h));
        const distFromRim = Math.max(0, Math.hypot(px - cx, py - cy) - r);
        score += distFromRim * 1.4;
        if (score < bestScore) { bestScore = score; best = box; }
      }
      item.labelBox = best;
      placed.push(best);
    }
  }

  function triggerDrawAnimation() {
    clearTimeout(doneTimer);
    scatterSvg.classList.remove("is-drawn", "is-done");
    if (reduced.matches) {
      scatterSvg.classList.add("is-drawn", "is-done");
      return;
    }
    if (!hasEnteredView) return;
    void scatterSvg.getBoundingClientRect();
    scatterSvg.classList.add("is-drawn");
    doneTimer = setTimeout(() => {
      scatterSvg.classList.add("is-done");
    }, 1050);
  }

  function renderScatter() {
    const W = 1120, H = 500;
    const padL = 58, padR = 34, padT = 46, padB = 66;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const cfg = X_META[xKey];
    $("scatter-meta").textContent = cfg.meta;
    scatterSvg.replaceChildren();

    const measure = makeMeasurer(scatterSvg);
    const yMax = 50;
    const yOf = sr => padT + plotH * (1 - sr / yMax);
    const xOf = v => {
      if (xScale === "log") {
        const t = (Math.log10(v) - Math.log10(cfg.logMin)) / (Math.log10(cfg.logMax) - Math.log10(cfg.logMin));
        return padL + Math.max(0, Math.min(1, t)) * plotW;
      }
      return padL + Math.max(0, Math.min(1, v / cfg.linMax)) * plotW;
    };

    // Gradient defs for vertical area wash below frontier
    const defs = el("defs");
    const grad = el("linearGradient", { id: "pareto-area-grad", x1: "0", y1: "0", x2: "0", y2: "1" });
    grad.append(
      el("stop", { offset: "0%", "stop-color": "#1d4ed8", "stop-opacity": "0.20" }),
      el("stop", { offset: "100%", "stop-color": "#1d4ed8", "stop-opacity": "0" })
    );
    defs.append(grad);
    scatterSvg.append(defs);

    const yZero = yOf(0);

    // Vertical X gridlines (subtle dashed 2 5) & tick labels
    const ticks = xScale === "log" ? cfg.ticksLog : cfg.ticksLinear;
    for (const xv of ticks) {
      const x = xOf(xv);
      scatterSvg.append(el("line", {
        x1: x, y1: padT, x2: x, y2: yZero,
        stroke: "rgba(15, 23, 42, 0.10)", "stroke-width": "1", "stroke-dasharray": "2 5",
      }));
      scatterSvg.append(el("text", {
        x, y: yZero + 22, "text-anchor": "middle", class: "chart-tick",
      }, fmtTick(xKey, xv)));
    }

    // Horizontal Y gridlines (every 10 pts: solid hairlines, crisp solid ink 0 baseline)
    for (const yv of [0, 10, 20, 30, 40, 50]) {
      const y = yOf(yv);
      const isBase = yv === 0;
      scatterSvg.append(el("line", {
        x1: padL, y1: y, x2: W - padR, y2: y,
        stroke: isBase ? "#0f172a" : "rgba(15, 23, 42, 0.085)",
        "stroke-width": isBase ? "1.25" : "1",
      }));
      scatterSvg.append(el("text", {
        x: padL - 12, y: y + 4, "text-anchor": "end", class: "chart-tick",
      }, String(yv)));
    }

    // Horizontal Y-axis title (top-left above plot) & X-axis title (right-aligned bottom-right)
    scatterSvg.append(el("text", {
      x: padL, y: padT - 18, "text-anchor": "start", class: "chart-axis-mono",
    }, "OVERALL SCORE"));
    scatterSvg.append(el("text", {
      x: W - padR, y: H - 10, "text-anchor": "end", class: "chart-axis-mono",
    }, xScale === "log" ? cfg.axisLog : cfg.axisLin));

    // Directional cue cleanly at top-left inside plot
    const betterX = padL + 14;
    const betterY = Math.round(yOf(45.5));
    scatterSvg.append(el("text", {
      x: betterX, y: betterY, class: "chart-better-cue",
    }, cfg.better));
    const betterW = measure(cfg.better, "chart-better-cue", 7.6);
    const fixedObstacles = [
      { x: betterX - 4, y: betterY - 14, w: betterW + 10, h: 20 },
    ];

    // Build priced points & unpriced self-hosted ghost points
    const pts = [];
    const ghosts = [];
    for (const row of results[1]) {
      const name = row[0], usage = zeroUsage[name];
      if (!usage || (xKey !== "cost" && usage[xKey] == null)) continue;
      const [overall, labScore, tabScore] = zeroShotScores(row);
      const base = {
        name, sr: overall, lab: labScore, tab: tabScore,
        usage, py: yOf(overall), isFrontier: false, isGhost: false,
      };
      if (usage[xKey] == null) {
        base.isGhost = true;
        base.r = 12;
        ghosts.push(base);
      } else {
        base.xVal = usage[xKey];
        base.px = xOf(usage[xKey]);
        pts.push(base);
      }
    }

    // Update dynamic model count meta label
    $("scatter-meta").textContent = ghosts.length
      ? `${pts.length} PRICED + ${ghosts.length} SELF-HOSTED · OVERALL SCORE`
      : `${pts.length} MODELS · OVERALL SCORE`;

    // Stagger ghost discs slightly horizontally if vertically close so discs never touch
    ghosts.sort((a, b) => b.sr - a.sr);
    ghosts.forEach((g, idx) => {
      g.px = W - padR - 18 - (idx % 2 === 1 && Math.abs(g.py - ghosts[idx - 1].py) < 30 ? 34 : 0);
    });

    const frontier = computePareto(pts);
    const frontierSet = new Set(frontier.map(p => p.name));
    pts.forEach(p => {
      p.isFrontier = frontierSet.has(p.name);
      p.r = p.isFrontier ? 15 : 12.5;
    });

    // Full-width extended Pareto frontier polyline + vertical gradient area wash
    const fSegs = [];
    if (frontier.length >= 1) {
      const extPts = [
        [padL, frontier[0].py],
        ...frontier.map(p => [p.px, p.py]),
        [W - padR, frontier[frontier.length - 1].py],
      ];
      for (let i = 0; i < extPts.length - 1; i++) {
        fSegs.push([extPts[i][0], extPts[i][1], extPts[i + 1][0], extPts[i + 1][1]]);
      }
      const lineD = extPts.map((pt, i) => `${i ? "L" : "M"} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ");
      const areaD = `M ${padL.toFixed(1)} ${yZero.toFixed(1)} ` +
        extPts.map(pt => `L ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(" ") +
        ` L ${(W - padR).toFixed(1)} ${yZero.toFixed(1)} Z`;
      scatterSvg.append(el("path", { d: areaD, fill: "url(#pareto-area-grad)", class: "pareto-area" }));
      scatterSvg.append(el("path", {
        d: lineD, fill: "none", stroke: "#1d4ed8", "stroke-width": "2.2",
        "stroke-linejoin": "round", "stroke-linecap": "round",
        pathLength: "1", class: "pareto-line",
      }));
    }

    // Measure exact label dimensions for all items (frontier 2-line, off-frontier/ghost 1-line)
    const allItems = [...pts, ...ghosts];
    for (const item of allItems) {
      if (item.isFrontier) {
        const grade = computeGrade(item.sr);
        item.line1 = item.name;
        item.line2 = `${item.sr.toFixed(2)} · ${fmtXShort(xKey, item.xVal)} · ${grade.label}`;
        const w1 = measure(item.line1, "pt-name is-frontier", 7.8);
        const w2 = measure(item.line2, "pt-stat", 6.9);
        item.labelW = Math.max(w1, w2) + 4;
        item.labelH = 32;
      } else if (item.isGhost) {
        item.line1 = `${item.name} · ${item.sr.toFixed(1)}%`;
        item.line2 = null;
        item.labelW = measure(item.line1, "pt-name is-ghost", 6.8) + 4;
        item.labelH = 16;
      } else {
        item.line1 = item.name;
        item.line2 = null;
        item.labelW = measure(item.line1, "pt-name is-off", 7.0) + 4;
        item.labelH = 16;
      }
    }

    const discBoxes = allItems.map(p => ({
      x: p.px - p.r - 3, y: p.py - p.r - 3, w: (p.r + 3) * 2, h: (p.r + 3) * 2,
    }));
    placeBareLabels(
      allItems,
      { x0: padL + 6, x1: W - padR - 6, y0: padT + 4, y1: yZero - 6 },
      fixedObstacles, discBoxes, fSegs
    );

    // Interactive hover crosshair drop-lines (hidden until hover/focus)
    const guideLayer = el("g", { class: "scatter-guides" });
    const guideX = el("line", { class: "guide-line guide-x", x1: 0, y1: 0, x2: 0, y2: yZero });
    const guideY = el("line", { class: "guide-line guide-y", x1: padL, y1: 0, x2: 0, y2: 0 });
    guideLayer.append(guideX, guideY);

    const ghostLineLayer = el("g", { class: "scatter-ghost-lines" });
    const leaderLayer = el("g", { class: "scatter-leaders" });
    const labelLayer = el("g", { class: "scatter-labels" });
    const discLayer = el("g", { class: "scatter-discs" });
    scatterSvg.append(ghostLineLayer, guideLayer, leaderLayer, labelLayer, discLayer);

    // Draw horizontal dashed reference lines for unpriced self-hosted ghost models
    const byModel = new Map();
    for (const g of ghosts) {
      const gLine = el("line", {
        x1: padL, y1: g.py, x2: g.px - g.r - 2, y2: g.py,
        class: "ghost-level-line",
      });
      ghostLineLayer.append(gLine);
      g.ghostLineEl = gLine;
    }

    const setActive = (name, item) => {
      scatterSvg.classList.toggle("is-hovering", Boolean(name));
      for (const [m, grp] of byModel.entries()) {
        const on = m === name;
        grp.disc.classList.toggle("is-active", on);
        grp.label.classList.toggle("is-active", on);
        if (grp.leader) grp.leader.classList.toggle("is-active", on);
        if (grp.ghostLine) grp.ghostLine.classList.toggle("is-active", on);
      }
      if (item) {
        guideY.setAttribute("x1", String(padL));
        guideY.setAttribute("y1", item.py.toFixed(1));
        guideY.setAttribute("x2", item.px.toFixed(1));
        guideY.setAttribute("y2", item.py.toFixed(1));
        guideY.classList.add("is-on");
        if (!item.isGhost) {
          guideX.setAttribute("x1", item.px.toFixed(1));
          guideX.setAttribute("y1", item.py.toFixed(1));
          guideX.setAttribute("x2", item.px.toFixed(1));
          guideX.setAttribute("y2", yZero.toFixed(1));
          guideX.classList.add("is-on");
        } else {
          guideX.classList.remove("is-on");
        }
      } else {
        guideX.classList.remove("is-on");
        guideY.classList.remove("is-on");
      }
      // Cross-highlight matching Zero-shot table row
      all("#scores-zero-matrix tr").forEach(tr => {
        tr.classList.toggle("chart-linked", Boolean(name) && tr.dataset.model === name);
      });
    };

    // Render off-frontier & ghosts first, then frontier discs on top; stagger animation left-to-right by px
    const xOrder = new Map([...allItems].sort((a, b) => a.px - b.px).map((p, i) => [p.name, i]));
    const drawOrder = [...allItems].sort((a, b) => (a.isFrontier - b.isFrontier) || (a.px - b.px));
    drawOrder.forEach(p => {
      const idx = xOrder.get(p.name) || 0;
      const b = p.labelBox;
      const cx = Math.max(b.x, Math.min(p.px, b.x + b.w));
      const cy = Math.max(b.y, Math.min(p.py, b.y + b.h));
      const distRim = Math.max(0, Math.hypot(p.px - cx, p.py - cy) - p.r);
      let leaderEl = null;
      if (distRim > 24 && !p.isGhost) {
        const ux = (cx - p.px) / (Math.hypot(cx - p.px, cy - p.py) || 1);
        const uy = (cy - p.py) / (Math.hypot(cx - p.px, cy - p.py) || 1);
        leaderEl = el("line", {
          x1: (p.px + ux * (p.r + 2)).toFixed(1),
          y1: (p.py + uy * (p.r + 2)).toFixed(1),
          x2: cx.toFixed(1), y2: cy.toFixed(1),
          class: "pt-leader",
        });
        leaderLayer.append(leaderEl);
      }

      // Bare typography label group
      const lblG = el("g", {
        class: "chart-node pt-label" + (p.isFrontier ? " is-frontier" : (p.isGhost ? " is-ghost" : " is-off")),
        style: `--i:${idx}`,
        "data-model": p.name,
        tabindex: "0", role: "button",
        "aria-label": `${p.name}: ${p.sr.toFixed(1)}% SR`,
      });
      const tx = b.anchor === "end" ? b.x + b.w - 2 : (b.anchor === "middle" ? b.x + b.w / 2 : b.x + 2);
      lblG.append(el("text", {
        x: tx.toFixed(1), y: (b.y + 12.5).toFixed(1), "text-anchor": b.anchor,
        class: "pt-name" + (p.isFrontier ? " is-frontier" : (p.isGhost ? " is-ghost" : " is-off")),
      }, p.line1));
      if (p.line2) {
        lblG.append(el("text", {
          x: tx.toFixed(1), y: (b.y + 28).toFixed(1), "text-anchor": b.anchor,
          class: "pt-stat",
        }, p.line2));
      }
      labelLayer.append(lblG);

      // Circular logo disc directly on (px, py)
      const discG = el("g", {
        class: "chart-node pt-disc" + (p.isFrontier ? " is-frontier" : (p.isGhost ? " is-ghost" : " is-off")),
        transform: `translate(${p.px.toFixed(1)}, ${p.py.toFixed(1)})`,
        style: `--i:${idx}`,
        "data-model": p.name,
        tabindex: "0", role: "button",
        "aria-label": `${p.name}: ${p.sr.toFixed(1)}% SR`,
      });
      const inner = el("g", { class: "pt-inner" });
      inner.append(el("circle", { cx: 0, cy: 0, r: p.r, class: "pt-ring" }));
      if (modelIcons[p.name]) {
        const logoSz = p.isFrontier ? 18 : (p.isGhost ? 14 : 15);
        inner.append(el("image", {
          href: assetRoot + "logos/" + modelIcons[p.name],
          x: -logoSz / 2, y: -logoSz / 2, width: logoSz, height: logoSz,
          preserveAspectRatio: "xMidYMid meet", class: "pt-logo",
        }));
      }
      discG.append(inner);
      discLayer.append(discG);

      byModel.set(p.name, { disc: discG, label: lblG, leader: leaderEl, ghostLine: p.ghostLineEl || null });

      const html = zeroTipHtml(p);
      const onEnter = e => { setActive(p.name, p); showTip(e, html, discG); };
      const onLeave = () => { setActive(null, null); hideTip(); };
      for (const target of [discG, lblG]) {
        target.addEventListener("mouseenter", onEnter);
        target.addEventListener("focus", onEnter);
        target.addEventListener("mouseleave", onLeave);
        target.addEventListener("blur", onLeave);
      }
    });

    // Update clean editorial legend strip below SVG
    if (scatterLegend) {
      const items = [
        `<span class="legend-item"><i class="swatch-frontier" aria-hidden="true"></i>Frontier: best score for the ${cfg.legendWord}</span>`,
      ];
      if (ghosts.length) {
        items.push(`<span class="legend-item"><i class="swatch-ghost" aria-hidden="true"></i>Unpriced (self-hosted)</span>`);
      }
      scatterLegend.innerHTML = items.join("");
    }

    triggerDrawAnimation();
  }


  function graduationScore(row, idx) {
    return idx === 1 ? zeroShotScores(row)[0] : row[1][0];
  }

  function graduationLabel(value, idx) {
    return idx === 1 ? value.toFixed(2) : value.toFixed(1) + "%";
  }

  function trackTipHtml(trackLabel, row, trackIdx) {
    const name = row[0], sr = graduationScore(row, trackIdx), ps = row[2][0];
    const g = computeGrade(sr);
    const gap = Math.max(0, 80 - sr).toFixed(1);
    const icon = modelIcons[name] ? `<img src="${assetRoot}logos/${modelIcons[name]}" alt="" class="tip-logo">` : "";
    let extra = "";
    if (trackIdx === 1) {
      const u = zeroUsage[name];
      const [, lab, tabletop] = zeroShotScores(row);
      extra = `<span>Lab / Tabletop</span><b>${lab.toFixed(2)} / ${tabletop.toFixed(2)}</b>` +
              (u ? `<span>Avg Cost / Task</span><b>${fmtCost(u.cost)}</b>` : "");
    } else if (trackIdx === 2) {
      extra = `<span>Pos / Obj / Act</span><b>${row[1][1].toFixed(1)}% / ${row[1][2].toFixed(1)}% / ${row[1][3].toFixed(1)}%</b>`;
    } else {
      extra = `<span>Progress Score</span><b>${ps.toFixed(1)}</b>`;
    }
    return `
      <div class="tip-head">${icon}<strong>${name}</strong><span class="grade-badge grade-${g.tier}">${g.label}</span></div>
      <div class="tip-grid">
        <span>Track</span><b>${trackLabel}</b>
        <span>${trackIdx === 1 ? "Overall score" : "SR"}</span><b>${graduationLabel(sr, trackIdx)}</b>
        <span>Gap to 80 Target</span><b>${sr >= 80 ? "Graduated" : "−" + gap + " pts"}</b>
        ${extra}
      </div>`;
  }

  function renderGraduation() {
    const tracks = [
      { idx: 1, title: "Zero-shot · Sim", sub: "110 tasks · 11 models", color: "#1d4ed8", tint: "#dbeafe" },
      { idx: 0, title: "Few-shot · Sim", sub: "2,421 layouts · 10 models", color: "#059669", tint: "#d1fae5" },
    ];

    gradKpis.replaceChildren(...tracks.map(t => {
      const rows = [...results[t.idx]].sort((a, b) => graduationScore(b, t.idx) - graduationScore(a, t.idx));
      const top = rows[0];
      const sr = graduationScore(top, t.idx);
      const g = computeGrade(sr);
      const gap = Math.max(0, 80 - sr).toFixed(1);
      const div = document.createElement("div");
      div.className = "grad-kpi";
      div.innerHTML = `
        <span class="grad-kpi-track">${t.title}</span>
        <div class="grad-kpi-val"><strong>${graduationLabel(sr, t.idx)}</strong><span class="grade-badge grade-${g.tier}">${g.label}</span><span class="grad-kpi-gap">−${gap} pts to 80</span></div>
        <span class="grad-kpi-leader">Leader: ${top[0]}</span>`;
      return div;
    }));

    const W = 1160, H = 350;
    const padL = 196, padR = 36, padT = 46, padB = 46;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xOf = v => padL + (v / 100) * plotW;
    gradSvg.replaceChildren();

    const bands = [
      { a: 0, b: 40, label: "C", fill: "#fffaf5", ink: "#c2410c" },
      { a: 40, b: 60, label: "B", fill: "#f5f9ff", ink: "#1d4ed8" },
      { a: 60, b: 80, label: "A", fill: "#f2fdf8", ink: "#047857" },
      { a: 80, b: 100, label: "S", fill: "#fefce8", ink: "#b45309" },
    ];
    for (const bd of bands) {
      const x0 = xOf(bd.a), x1 = xOf(bd.b);
      gradSvg.append(el("rect", { x: x0, y: padT, width: x1 - x0, height: plotH, fill: bd.fill }));
      gradSvg.append(el("line", { x1: x0, y1: padT, x2: x0, y2: padT + plotH, stroke: "#e5e9f0", "stroke-width": 1 }));
      gradSvg.append(el("text", { x: (x0 + x1) / 2, y: padT + 18, "text-anchor": "middle", class: "grad-band-label", fill: bd.ink }, bd.label));
    }
    for (const tv of [0, 20, 40, 60, 80, 100]) {
      gradSvg.append(el("text", { x: xOf(tv), y: padT + plotH + 22, "text-anchor": "middle", class: "chart-tick" }, String(tv)));
    }
    gradSvg.append(el("line", { x1: padL, y1: padT + plotH, x2: xOf(100), y2: padT + plotH, stroke: "#0f172a", "stroke-width": 1.15 }));
    gradSvg.append(el("text", { x: xOf(100), y: H - 6, "text-anchor": "end", class: "chart-axis-mono" }, "OVERALL SCORE / SUCCESS RATE (%)"));

    const x80 = xOf(80);
    gradSvg.append(el("line", { x1: x80, y1: padT - 4, x2: x80, y2: padT + plotH, stroke: "#d97706", "stroke-width": 1.8, "stroke-dasharray": "6 4" }));
    const pillW = 204;
    const pillX = Math.min(W - padR - pillW, x80 - pillW / 2);
    const capG = el("g", { transform: `translate(${pillX}, 10)` });
    capG.append(el("rect", { x: 0, y: 0, width: pillW, height: 24, rx: 12, fill: "#fef7e0", stroke: "#f3d27a", "stroke-width": 1 }));
    capG.append(el("path", {
      d: "M13 11.2 L20 8 L27 11.2 L20 14.4 Z M15.5 12.6 V15.8 C15.5 16.8 17.5 17.6 20 17.6 C22.5 17.6 24.5 16.8 24.5 15.8 V12.6",
      fill: "none", stroke: "#92400e", "stroke-width": 1.35, "stroke-linejoin": "round", "stroke-linecap": "round",
    }));
    capG.append(el("text", { x: 34, y: 15.6, class: "grad-pill-text" }, "Graduation Target (80)"));
    gradSvg.append(capG);

    const laneTop = padT + 30;
    const laneH = (plotH - 36) / tracks.length;
    tracks.forEach((t, ti) => {
      const cy = laneTop + laneH * (ti + 0.54);
      const rows = [...results[t.idx]].sort((a, b) => graduationScore(a, t.idx) - graduationScore(b, t.idx));
      const top = rows[rows.length - 1];
      const topSr = graduationScore(top, t.idx);
      const topX = xOf(topSr);

      gradSvg.append(el("text", { x: padL - 14, y: cy - 3, "text-anchor": "end", class: "grad-lane-title" }, t.title));
      gradSvg.append(el("text", { x: padL - 14, y: cy + 13, "text-anchor": "end", class: "grad-lane-sub" }, t.sub));
      gradSvg.append(el("rect", { x: padL, y: cy - 4, width: plotW, height: 8, rx: 4, fill: "#e9eef5", opacity: "0.7" }));
      gradSvg.append(el("rect", { x: padL, y: cy - 4, width: Math.max(0, topX - padL), height: 8, rx: 4, fill: t.tint, stroke: t.color, "stroke-opacity": "0.28", "stroke-width": 1 }));

      if (topSr < 80) {
        gradSvg.append(el("line", { x1: topX + 9, y1: cy, x2: x80 - 4, y2: cy, stroke: "#d97706", "stroke-width": 1.4, "stroke-dasharray": "3 3" }));
        const midX = (topX + x80) / 2;
        gradSvg.append(el("rect", { x: midX - 31, y: cy - 11, width: 62, height: 20, rx: 10, fill: "#ffffff", stroke: "#f3d27a", "stroke-width": 1 }));
        gradSvg.append(el("text", { x: midX, y: cy + 2.5, "text-anchor": "middle", class: "grad-gap-tag" }, `−${(80 - topSr).toFixed(1)} pts`));
      }

      let prevX = -999, stagger = 0;
      for (const row of rows) {
        const sr = graduationScore(row, t.idx), mx = xOf(sr), isTop = row === top;
        if (!isTop && Math.abs(mx - prevX) < 13) stagger = stagger === 0 ? -9 : (stagger < 0 ? 9 : 0);
        else stagger = 0;
        prevX = mx;
        const my = isTop ? cy : cy + stagger;
        const g = el("g", { class: "chart-node" + (isTop ? " is-frontier" : ""), tabindex: "0", role: "button", "aria-label": `${row[0]} (${t.title}): ${graduationLabel(sr, t.idx)}` });
        if (isTop) g.append(el("circle", { cx: mx, cy: my, r: 11, fill: t.color, opacity: "0.15" }));
        g.append(el("circle", {
          cx: mx, cy: my, r: isTop ? 6.5 : 4.5,
          fill: isTop ? t.color : "#64748b", stroke: "#ffffff", "stroke-width": isTop ? 2.2 : 1.6,
          opacity: isTop ? "1" : "0.85",
        }));
        const html = trackTipHtml(t.title, row, t.idx);
        g.addEventListener("mouseenter", e => showTip(e, html, g));
        g.addEventListener("focus", e => showTip(e, html, g));
        g.addEventListener("mouseleave", hideTip);
        g.addEventListener("blur", hideTip);
        gradSvg.append(g);
      }

      const tg = computeGrade(topSr);
      const callText = `${top[0]} · ${graduationLabel(topSr, t.idx)} (${tg.label})`;
      const estW = callText.length * 6.9 + 20;
      const callX = Math.max(padL + 22, Math.min(topX - 8, x80 - estW - 10));
      if (modelIcons[top[0]]) {
        gradSvg.append(el("image", {
          href: assetRoot + "logos/" + modelIcons[top[0]],
          x: callX - 18, y: cy - 31, width: 14, height: 14, preserveAspectRatio: "xMidYMid meet",
        }));
      }
      gradSvg.append(el("text", { x: callX, y: cy - 20, class: "chart-node-label is-frontier" }, callText));
    });
  }

  all("#scatter-x-tabs button").forEach(b => {
    b.onclick = () => {
      xKey = b.dataset.x;
      all("#scatter-x-tabs button").forEach(x => mark(x, x.dataset.x === xKey));
      hideTip();
      renderScatter();
    };
  });
  all("#scatter-scale-tabs button").forEach(b => {
    b.onclick = () => {
      xScale = b.dataset.scale;
      all("#scatter-scale-tabs button").forEach(x => mark(x, x.dataset.scale === xScale));
      hideTip();
      renderScatter();
    };
  });

  if ("IntersectionObserver" in window && !reduced.matches) {
    const io = new IntersectionObserver(entries => {
      if (entries[0].isIntersecting) {
        hasEnteredView = true;
        io.disconnect();
        triggerDrawAnimation();
      }
    }, { threshold: 0.22 });
    io.observe(scatterSvg);
  } else {
    hasEnteredView = true;
  }

  renderScatter();
})();
