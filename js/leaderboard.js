"use strict";

// All three leaderboards render directly (unfolded) with independent sorting and filtering.
const trackMeta = {
  0: {
    id: "board-few",
    name: "Few-shot",
    conditions: [
      "Overall", "Position", "Object", "Instruction · All variants", "Background", "Appearance", "Camera",
      "Cross-embodiment", "Initial state", "Proprioceptive noise", "New action",
    ],
  },
  1: {
    id: "board-zero",
    name: "Zero-shot",
    conditions: ["Overall", "Lab", "Real-World Works · Tabletop manipulation"],
  },
  2: {
    id: "board-real",
    name: "Real robot",
    conditions: ["Overall", "Position", "Object", "Action"],
  },
};

function computeGrade(sr) {
  if (sr >= 90) return { label: "S",  tier: "s" };
  if (sr >= 80) return { label: "A+", tier: "a" };
  if (sr >= 70) return { label: "A",  tier: "a" };
  if (sr >= 60) return { label: "A-", tier: "a" };
  if (sr >= 50) return { label: "B+", tier: "b" };
  if (sr >= 40) return { label: "B",  tier: "b" };
  if (sr >= 30) return { label: "B-", tier: "b" };
  if (sr >= 20) return { label: "C+", tier: "c" };
  if (sr >= 10) return { label: "C",  tier: "c" };
  return { label: "C-", tier: "c" };
}

function appendGradeCell(row, overallVal, isScore = false) {
  const { label, tier } = computeGrade(overallVal);
  const cell = row.insertCell();
  cell.className = "col-grade";
  const badge = document.createElement("span");
  badge.className = "grade-badge grade-" + tier;
  badge.textContent = label;
  const metricText = isScore
    ? "Overall Score " + overallVal.toFixed(2)
    : "Overall SR " + overallVal.toFixed(1) + "%";
  badge.title = "Grade " + label + " · " + metricText;
  badge.setAttribute("aria-label", "Grade " + label + ", " + metricText);
  cell.append(badge);
}

function appendBoardModel(row, model, rank) {
  const cell = row.insertCell();
  const identity = document.createElement("div");
  identity.className = "board-model";
  const badge = document.createElement("span");
  badge.className = "board-rank";
  badge.dataset.rank = rank;
  badge.setAttribute("role", "img");
  badge.setAttribute("aria-label", "Rank " + rank);
  const label = document.createElement("span");
  label.className = "board-model-text";
  label.textContent = model;
  const file = Object.hasOwn(modelIcons, model) && modelIcons[model];
  if (file) {
    const icon = new Image(26, 26);
    icon.alt = "";
    icon.src = assetRoot + "logos/" + file;
    identity.append(badge, icon, label);
  } else {
    const mono = document.createElement("span");
    mono.className = "board-initials";
    mono.textContent = model.slice(0, 2).toUpperCase();
    identity.append(badge, mono, label);
  }
  cell.append(identity);
}

// Unfolded multi-dimension matrix leaderboard + synced mobile compact table (Zero-shot, Few-shot & Real Robot)
const matrixConfigs = {
  0: {
    matrixId: "few-matrix",
    matrixBodyId: "scores-few-matrix",
    compactId: "few-compact",
    compactBodyId: "scores-few",
    metricTabsId: "few-metric-tabs",
    selectId: "condition-few",
    groupStarts: new Set([1, 3, 4, 7, 10]),
    queryParam: "dim",
    heatmap: true,
  },
  1: {
    matrixId: "zero-matrix",
    matrixBodyId: "scores-zero-matrix",
    compactId: "zero-compact",
    compactBodyId: "scores-zero",
    metricTabsId: "zero-metric-tabs",
    selectId: "condition-zero",
    groupStarts: new Set([1, 2]),
    queryParam: "zeroDim",
    heatmap: false,
  },
  2: {
    matrixId: "real-matrix",
    matrixBodyId: "scores-real-matrix",
    compactId: "real-compact",
    compactBodyId: "scores-real",
    metricTabsId: "real-metric-tabs",
    selectId: "condition-real",
    groupStarts: new Set([1, 3]),
    queryParam: "realDim",
    heatmap: false,
  },
};

function mountMatrixBoard(section, cfg) {
  const track = Number(section.dataset.track);
  const meta = trackMeta[track];
  const matrixBody = $(cfg.matrixBodyId);
  const compactBody = $(cfg.compactBodyId);
  const metricBtns = all("#" + cfg.metricTabsId + " button");
  const dimBtns = all("#" + cfg.matrixId + " .dim-sort");
  const successBtn = section.querySelector("#" + cfg.compactId + " .sort-success");
  const safetyBtn = section.querySelector(".sort-safety");
  const progressBtn = section.querySelector("#" + cfg.compactId + " .sort-progress");
  const select = $(cfg.selectId);
  const groupStarts = cfg.groupStarts;

  // Honor deep link query param (e.g. ?dim=1..10 from Overview page)
  const rawParam = cfg.queryParam ? new URLSearchParams(location.search).get(cfg.queryParam) : null;
  const paramDim = rawParam !== null ? Number(rawParam) : NaN;
  let condition = Number.isInteger(paramDim) && paramDim >= 0 && paramDim < meta.conditions.length ? paramDim : 0;
  const rows = track === 1 ? results[track].map(row => [...row, zeroShotScores(row)]) : results[track];
  let metric = track === 1 ? 4 : 1;
  const scoreBtn = section.querySelector(".sort-score");
  if (scoreBtn) scoreBtn.onclick = () => { metric = 4; render(); };

  select.replaceChildren(...meta.conditions.map((item, n) => new Option(item, String(n))));
  select.value = String(condition);
  select.onchange = e => {
    condition = Number(e.target.value);
    render();
  };

  function sortedRows() {
    return [...rows].sort((a, b) => b[metric][condition] - a[metric][condition]);
  }

  function render() {
    section.dataset.metric = String(metric);
    metricBtns.forEach(b => mark(b, Number(b.dataset.metric) === metric));
    dimBtns.forEach(b => {
      const dim = Number(b.dataset.dim);
      if (dim === condition) b.parentElement.setAttribute("aria-sort", "descending");
      else b.parentElement.removeAttribute("aria-sort");
    });
    for (const [n, btn] of [successBtn, progressBtn].entries()) {
      btn.textContent = n ? "Progress score" : "Success rate";
      if (metric === n + 1) btn.parentElement.setAttribute("aria-sort", "descending");
      else btn.parentElement.removeAttribute("aria-sort");
    }

    if (scoreBtn) {
      if (metric === 4) scoreBtn.parentElement.setAttribute("aria-sort", "descending");
      else scoreBtn.parentElement.removeAttribute("aria-sort");
    }
    if (safetyBtn) {
      if (metric === 3) safetyBtn.parentElement.setAttribute("aria-sort", "descending");
      else safetyBtn.parentElement.removeAttribute("aria-sort");
    }
    const ranked = sortedRows();
    // Precompute best SR and best PS per dimension column
    const colBestSR = meta.conditions.map((_, col) => Math.max(...ranked.map(r => r[1][col])));
    const colBestPS = meta.conditions.map((_, col) => Math.max(...ranked.map(r => r[2][col])));

    let rank = 0;
    matrixBody.replaceChildren(...ranked.map((row, index) => {
      if (!index || row[metric][condition] !== ranked[index - 1][metric][condition]) rank = index + 1;
      const tr = document.createElement("tr");
      tr.dataset.model = row[0];
      if (rank === 1) tr.className = "board-lead";
      appendBoardModel(tr, row[0], rank);
      appendGradeCell(tr, track === 1 ? row[4][0] : row[1][0], track === 1);
      row[1].forEach((srVal, col) => {
        const psVal = row[2][col];
        const td = tr.insertCell();
        const cls = [];
        if (col === 0) cls.push("col-overall");
        if (groupStarts.has(col)) cls.push("grp-start");
        if (col === condition) cls.push("col-sorted");
        if (cfg.heatmap && col > 0) {
          cls.push("hm-cell");
          const activeVal = metric === 1 ? srVal : psVal;
          const pct = Math.max(0, Math.min(100, activeVal));
          td.style.setProperty("--hm", pct.toFixed(1));
        }
        if (cls.length) td.className = cls.join(" ");
        td.title = "Success rate: " + srVal.toFixed(1) + "% · Progress score: " + psVal.toFixed(1);
        const dual = document.createElement("span");
        dual.className = "cell-dual";
        const srSpan = document.createElement("span");
        srSpan.className = "m-sr" + (srVal === colBestSR[col] ? " is-best" : "");
        srSpan.textContent = srVal.toFixed(1) + "%";
        const sepSpan = document.createElement("span");
        sepSpan.className = "m-sep";
        sepSpan.setAttribute("aria-hidden", "true");
        sepSpan.textContent = "/";
        const psSpan = document.createElement("span");
        psSpan.className = "m-ps" + (psVal === colBestPS[col] ? " is-best" : "");
        psSpan.textContent = psVal.toFixed(1) + (track === 1 ? "%" : "");
        dual.append(srSpan, sepSpan, psSpan);
        if (track === 1) {
          const safe = document.createElement("span");
          safe.className = "m-safe";
          safe.textContent = row[3][col].toFixed(1);
          td.title += " · Safety score: " + safe.textContent;
          dual.append(sepSpan.cloneNode(true), safe);
        }
        if (track === 1) {
          const score = document.createElement("strong");
          score.className = "adjusted-score";
          score.textContent = row[4][col].toFixed(2);
          td.append(score);
        }
        td.append(dual);
      });
      if (track === 1 && index === 0) {
        const release = tr.insertCell();
        release.rowSpan = ranked.length;
        release.className = "release-cell";
        release.innerHTML = "Results will be released before January 1, 2027.";
      }
      return tr;
    }));

    // Keep synced mobile compact table updated
    let compactRank = 0;
    compactBody.replaceChildren(...ranked.map((row, index) => {
      if (!index || row[metric][condition] !== ranked[index - 1][metric][condition]) compactRank = index + 1;
      const tr = document.createElement("tr");
      tr.dataset.model = row[0];
      if (compactRank === 1) tr.className = "board-lead";
      appendBoardModel(tr, row[0], compactRank);
      appendGradeCell(tr, track === 1 ? row[4][0] : row[1][0], track === 1);
      for (const [mIdx, data] of row.slice(1).entries()) {
        const score = data[condition];
        const cell = tr.insertCell();
        if (data === row[metric]) cell.className = "board-primary";
        cell.innerHTML = '<div class="value"><b>' + score.toFixed(mIdx === 3 ? 2 : 1) + (mIdx === 0 || (track === 1 && mIdx === 1) ? "%" : "") + '</b></div>';
      }
      return tr;
    }));
  }

  metricBtns.forEach(b => {
    b.onclick = () => { metric = Number(b.dataset.metric); render(); };
  });
  dimBtns.forEach(b => {
    b.onclick = () => {
      condition = Number(b.dataset.dim);
      select.value = String(condition);
      render();
    };
  });
  if (safetyBtn) safetyBtn.onclick = () => { metric = 3; render(); };
  successBtn.onclick = () => { metric = 1; render(); };
  progressBtn.onclick = () => { metric = 2; render(); };

  render();
  return {
    track,
    conditions: () => meta.conditions,
    setCondition(n) {
      condition = n;
      select.value = String(n);
      render();
    },
    setMetric(m) {
      metric = m;
      render();
    },
    tbody: compactBody,
    matrixBody,
  };
}

// Highlight active jump pill inside hero `.jump-seg` on click / scroll
function initJumpSeg() {
  const pills = all(".jump-seg a.jump-pill");
  if (!pills.length) return;
  const setActive = hash => {
    pills.forEach(a => a.classList.toggle("is-active", a.getAttribute("href") === hash));
  };
  pills.forEach(a => {
    a.addEventListener("click", () => setActive(a.getAttribute("href")));
  });
  if ("IntersectionObserver" in window) {
    const targets = pills.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
    const io = new IntersectionObserver(entries => {
      const visible = entries.filter(e => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (visible.length) setActive("#" + visible[0].target.id);
    }, { rootMargin: "-22% 0px -58% 0px", threshold: 0 });
    targets.forEach(t => io.observe(t));
  }
}

// Top 2px Swiss reading progress hairline
function initScrollProgress() {
  const bar = $("scroll-progress");
  if (!bar) return;
  let raf = 0;
  const update = () => {
    raf = 0;
    const max = document.documentElement.scrollHeight - window.innerHeight;
    const ratio = max > 0 ? Math.max(0, Math.min(1, window.scrollY / max)) : 0;
    bar.style.transform = `scaleX(${ratio.toFixed(4)})`;
  };
  const onScroll = () => { if (!raf) raf = requestAnimationFrame(update); };
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll, { passive: true });
  update();
}

// Smooth IntersectionObserver reveal for major leaderboard sections
function initRevealSections() {
  const nodes = all(".leaderboard-section, .icl-board, #analytics-card");
  if (!nodes.length) return;
  if (reduced.matches || !("IntersectionObserver" in window)) {
    nodes.forEach(n => n.classList.add("is-visible"));
    return;
  }
  const io = new IntersectionObserver(entries => {
    for (const e of entries) {
      if (e.isIntersecting) {
        e.target.classList.add("is-visible");
        io.unobserve(e.target);
      }
    }
  }, { rootMargin: "0px 0px -40px 0px", threshold: 0.04 });
  for (const n of nodes) {
    const r = n.getBoundingClientRect();
    if (r.top < window.innerHeight * 0.96) {
      n.classList.add("is-visible");
    } else {
      n.classList.add("reveal-section");
      io.observe(n);
    }
  }
}

window.boards = Object.fromEntries(all(".leaderboard-section[data-track]").map(section => {
  const track = Number(section.dataset.track);
  const ctrl = mountMatrixBoard(section, matrixConfigs[track]);
  return [ctrl.track, ctrl];
}));


initJumpSeg();
initScrollProgress();
initRevealSections();
