"use strict";

// EmbodiGrade Documentation Portal (guide.js)
(() => {
  const PAGE_ORDER = [
    "overview", "installation", "quickstart",
    "inference-loop", "zero-shot", "few-shot", "icl",
    "scoring", "submission", "troubleshooting"
  ];

  const ALIASES = {
    "": "overview",
    "install": "installation",
    "protocol": "inference-loop",
    "zero-shot-guide": "zero-shot",
    "few-shot-guide": "few-shot",
    "real-robot": "few-shot",
    "fs-real-robot": "few-shot"
  };

  // 1. Quickstart 3-Tab Evaluation Commands
  function initQuickstartTabs() {
    const tabs = $("cmd-tabs");
    const label = $("cmd-label");
    const code = $("code-run");
    if (!tabs || !label || !code) return;
    const presets = [
      [
        "Zero-Shot",
        "Zero-Shot · One task",
        `OUTPUT=logs/eval/basic_skills_60/first-run
.venv-zeroshot/bin/python -m tools.eval run \\
  --policy ws://127.0.0.1:8000 --task basic_skills_60 --task-items 29 \\
  --gpus 0 --parallel 1 --simulation-seed 0 --output "$OUTPUT"
.venv-zeroshot/bin/python -m tools.eval status "$OUTPUT"`
      ],
      [
        "SFT",
        "SFT · Pi05 training plan",
        `bash policy/Pi_05/train.sh install
SPLIT=sim  # real for ARX X5, sim for Dual-YAM
RUN_DIR="work_dirs/pi05-$SPLIT"
SELECTION="$RUN_DIR/selection.json"
TRAIN_ROOT="datasets/$SPLIT/train"

bash policy/Pi_05/train.sh select --train-root "$TRAIN_ROOT" \\
  --eval-root "datasets/$SPLIT/eval" --output "$SELECTION"
bash policy/Pi_05/train.sh convert --train-root "$TRAIN_ROOT" \\
  --manifest "$SELECTION" --run-dir "$RUN_DIR"
bash policy/Pi_05/train.sh optimize --manifest "$SELECTION" \\
  --run-dir "$RUN_DIR" --openpi-assets "$OPENPI_ASSETS" \\
  --initial-weights "$INITIAL_WEIGHTS" --initial-weights-id "$INITIAL_WEIGHTS_ID" \\
  --gpus 0,1,2,3,4,5,6,7 --plan`
      ],
      [
        "Sim open",
        "Dual-YAM · Recorded episode",
        `# Terminal 1 · Start the Pi05 server and leave it running
bash policy/Pi_05/train.sh install
OPENPI_ASSETS=/path/to/openpi-assets
export OPENPI_DATA_HOME="$OPENPI_ASSETS"
STEP=7353
CHECKPOINT="/path/to/run/checkpoints/$STEP"
CHECKPOINT_ID=my-pi05-run-7353
serve=(bash policy/Pi_05/serve.sh --checkpoint "$CHECKPOINT"
       --checkpoint-id "$CHECKPOINT_ID" --step "$STEP" --gpu 0 --port 19000)
"\${serve[@]}" --mode open

# Terminal 2 · Run from the same checkout in a separate shell
CHECKPOINT=/path/to/run/checkpoints/7353
CHECKPOINT_ID=my-pi05-run-7353
stats="$CHECKPOINT/assets/dual_yam/norm_stats.json"
digest=$(sha256sum "$stats") || exit 1
identity=(--model Pi_05 --checkpoint-id "$CHECKPOINT_ID" --normalization-id "sha256-\${digest%% *}")
bash eval/open_loop.sh "\${identity[@]}" --dataset datasets/sim/eval \\
  --policy-type xpolicylab --policy 127.0.0.1:19000 --action-space joint \\
  --max-episodes 1 --output work_dirs/pi05-open-first`
      ],
      [
        "Real open",
        "ARX X5 · Recorded episode",
        `# Terminal 1 · Start the Pi05 server and leave it running
bash policy/Pi_05/train.sh install
export OPENPI_DATA_HOME=/path/to/openpi-assets
export ARX_STEP_DIR=/path/to/arx/checkpoints/903
export ARX_ID=pi05-arx-run1-903
bash policy/Pi_05/serve.sh --mode open --robot arx_x5 \\
  --checkpoint "$ARX_STEP_DIR" --checkpoint-id "$ARX_ID" \\
  --step "$(basename "$ARX_STEP_DIR")" --gpu 0 --port 19000

# Terminal 2 · Run from the same checkout in a separate shell
export ARX_STEP_DIR=/path/to/arx/checkpoints/903
export ARX_ID=pi05-arx-run1-903
digest=$(sha256sum "$ARX_STEP_DIR/assets/dual_yam/norm_stats.json" | cut -d ' ' -f 1)
test -n "$digest" || exit 1
bash eval/open_loop.sh --dataset datasets/real/eval/action_leftright \\
  --episode-index 737 --model Pi_05 --checkpoint-id "$ARX_ID" \\
  --normalization-id "sha256-$digest" --policy 127.0.0.1:19000 \\
  --action-space joint --output work_dirs/arx-pi05-737`
      ],
      [
        "Sim closed",
        "Dual-YAM · Simulation trial",
        `# Terminal 1 · Start the Pi05 server and leave it running
bash policy/Pi_05/train.sh install
OPENPI_ASSETS=/path/to/openpi-assets
export OPENPI_DATA_HOME="$OPENPI_ASSETS"
STEP=7353
CHECKPOINT="/path/to/run/checkpoints/$STEP"
CHECKPOINT_ID=my-pi05-run-7353
serve=(bash policy/Pi_05/serve.sh --checkpoint "$CHECKPOINT"
       --checkpoint-id "$CHECKPOINT_ID" --step "$STEP" --gpu 0 --port 19000)
"\${serve[@]}" --mode closed

# Terminal 2 · Run from the same checkout in a separate shell
CHECKPOINT=/path/to/run/checkpoints/7353
CHECKPOINT_ID=my-pi05-run-7353
stats="$CHECKPOINT/assets/dual_yam/norm_stats.json"
digest=$(sha256sum "$stats") || exit 1
identity=(--model Pi_05 --checkpoint-id "$CHECKPOINT_ID" --normalization-id "sha256-\${digest%% *}")
bash eval/close_loop.sh "\${identity[@]}" --task sim \\
  --policy-type xpolicylab --policy 127.0.0.1:19000 --action-space joint \\
  --horizon 50 --gpus 0 --simulation-seed 0 --task-items 1057 --max-trials 1 \\
  --output work_dirs/pi05-closed-first`
      ]
    ];
    let active = 0;
    function select(i) {
      active = i;
      all("#cmd-tabs button").forEach((b, idx) => mark(b, idx === active));
      label.textContent = presets[i][1];
      code.textContent = presets[i][2];
    }
    buttons(tabs, presets.map(p => p[0]), select);
    select(0);
  }

  // 2. Interactive Inference Loop Walkthrough (Zero-shot, Few-shot and ICL)
  function initInferenceLoop() {
    const stages = $("method-steps");
    const shot = $("method-frame");
    if (!stages || !shot) return;
    const modes = [
      {
        intro: "The agent gets the instruction, a robot specification and an optional reference image. It has no task demonstrations. At each turn it uses the conversation, tool results and camera views to choose its next call.",
        feedback: "New views and tool results",
        steps: [
          ["Observe", "RGB + robot state", "Read the current scene", "The agent can request the head and wrist cameras, joint positions, gripper states and tool poses. It also sees how many moves remain.", "In the table-setting task, the agent requests the head and right-wrist images before move 23.", "bistro/head-22.jpg", "Head camera · before move 23"],
          ["Decide", "Agent + tools", "Choose a tool call", "The agent can inspect the robot, solve inverse kinematics or plan a path while physics stays paused. It can query again, send a motion or call done.", "The right wrist gives a closer view. The agent sends joint targets for both arms in one call.", "bistro/right-22.jpg", "Right wrist · before move 23"],
          ["Move", "One or both arms", "Execute the motion", "Only an accepted move call advances the simulation and spends one unit of the move budget. The simulator executes the targets and checks the task after every control step.", "For move 23, the agent submits 91 sets of joint targets. That entire sequence costs one move.", "bistro/right-23.jpg", "Right wrist · after move 23"],
          ["Check", "Result + budget", "Use the result to replan", "The tool returns the measured robot state, execution feedback and remaining budget. If the episode is still active, the agent can request fresh images and decide what to do next.", "After the pour, the agent requests all three views. It tests three sets of candidate poses before move 24.", "bistro/left-23.jpg", "Left wrist · after move 23"],
          ["Observe", "", "Start the next decision", "The new images and actual arm positions join the previous calls and results. The next motion starts from this measured state.", "The agent now has a new view of the glass and the bottle. It can adjust the next motion to the outcome of the pour.", "bistro/head-23.jpg", "Head camera · input to the next decision"]
        ],
        end: "The loop stops",
        stop: "on success, task failure, a done call, session termination or a budget limit. The robot holds its targets for one second. The evaluator scores final success and progress on the task graph.",
        title: "Which tools and limits apply?",
        more: "The agent can call get_observation, info, forward_kinematics, solve_ik and plan without advancing time. The move tool executes end-effector goals or whole-robot action rows. The done tool ends the episode. Depth, object poses and scoring rules are hidden. Budgets are 100 moves for EmbodiGrade-Lab and 300 for real-world tabletop tasks, with a 600-second inactivity timeout and a $200 cap per episode."
      },
      {
        intro: "Each policy trains for three epochs on 950 human demonstrations. In closed loop, the robot executes the policy’s actions. The resulting camera images and joint readings guide the next prediction.",
        feedback: "Updated images and joint state",
        steps: [
          ["Observe", "RGB + robot state", "Read the robot and the scene", "The evaluator sends the instruction, head and wrist RGB images, joint positions and gripper openings for both arms.", "The instruction asks the robot to pick up the blue cup and pour the rice into the yellow bowl.", "rollouts/1-0.png", "π0.5 · simulation · 0.0 s"],
          ["Predict", "Policy inference", "Predict an action chunk", "The policy uses the latest observation to produce a short sequence of joint targets and gripper commands. Each sequence can cover multiple control steps.", "The policy has to bring the gripper to the cup before closing it.", "rollouts/1-1.png", "π0.5 · simulation · 3.3 s"],
          ["Act", "30 Hz control", "Apply targets in order", "The controller applies the targets at 30 Hz. The evaluator checks for success and the layout’s step limit as the robot moves.", "The robot lifts the cup. Its actual position determines what the policy sees next.", "rollouts/1-2.png", "π0.5 · simulation · 5.0 s"],
          ["Check", "Goal or step limit", "Check whether to continue", "If the trial is still running after the action chunk, the evaluator captures new images and joint readings. The policy predicts again from that state.", "As the cup tilts, the next observation shows how it lines up with the bowl.", "rollouts/1-3.png", "π0.5 · simulation · 8.3 s"],
          ["Observe", "", "Predict from the new state", "The next policy call gets the outcome of previous actions. The loop continues until the goal is reached or time runs out.", "These selected frames follow one rollout. Their timestamps show elapsed time.", "rollouts/1-4.png", "π0.5 · simulation · 11.7 s"]
        ],
        end: "At success or the step limit,",
        stop: "the evaluator records success and progress, then pools simulation episodes across three seeds per layout.",
        title: "How often does the policy run?",
        more: "The robot receives 30 control targets per second. One policy call can generate a sequence of targets. The evaluator requests the next prediction after executing the configured number of actions, unless the episode ends first."
      }
    ];
    const iclAssets = "assets/icl/";
    const openingDemo = [
      "Demo", "Once per episode", "Watch the demonstration",
      "The opening message includes a sequence of frames from one demonstration. In this example, a robot sorts tools into trays. The agent must apply the same sorting skill to different objects.",
      "“Put the white pipe elbows in the blue bin and the gears in the red bin.”",
      "parts-robot.jpg", "Robot skill · Sorting tools into trays"
    ];
    const isICL = () => active === 2;
    modes.push({
      intro: "The agent sees one demonstration in the opening message. Whether a robot or a person gives the demonstration, the agent follows the same four steps using its own camera views and tool results.",
      feedback: "New views and tool results",
      steps: [
        ["Observe", "RGB + robot state", "Locate the parts and bins", "The agent calls get_observation. The head camera shows three pipe elbows and two gears on a tray, with the blue bin on the left and the red bin on the right.", "The demonstration shows how to sort by type. The task instruction tells the agent which bin to use for each part.", "parts-scene.jpg", "Head camera · Initial scene"],
        ["Decide", "Agent + tools", "Choose the first grasp", "The instruction assigns the gears to the red bin. The agent can use solve_ik and plan to check a right-arm approach to the nearest gear.", "The current camera view determines where to reach.", "parts-decide.jpg", "Head camera · Approaching a gear"],
        ["Move", "One or both arms", "Transfer the gear", "The robot closes its right gripper around the gear, lifts it over the rim and lowers it into the red bin.", "The agent sends its own motion commands. Each move call consumes one move.", "parts-move.jpg", "Head camera · Moving the gear"],
        ["Check", "Result + budget", "Check the placement", "The agent checks the tool result and a fresh camera view. One gear is in the red bin. A second gear and three pipe elbows remain on the tray.", "The next decision depends on what actually moved.", "parts-check.jpg", "Head camera · After release"],
        ["Observe", "", "Find the remaining gear", "A new observation starts the next iteration. The robot can now approach the second gear using the updated arm position.", "The demonstration was supplied once in the opening message.", "parts-next.jpg", "Head camera · Next observation"]
      ],
      end: modes[0].end,
      stop: modes[0].stop,
      title: "How does the demonstration enter the loop?",
      more: "The opening message contains one sequence of timestamped frames and the task instruction. Subsequent decisions use the conversation, tool results and new observations. The examples illustrate the protocol using recorded simulation frames."
    });
    const symbols = {
      Demo: '<rect x="2" y="4" width="20" height="16" rx="3"/><path d="m10 8 6 4-6 4Z"/>',
      Observe: '<rect x="2.5" y="6" width="19" height="14" rx="3"/><path d="m7 6 2-3h6l2 3"/><circle cx="12" cy="13" r="4"/>',
      Decide: '<path d="M12 21v-7M5 7v1q0 4 7 6 7-2 7-6V7"/><circle cx="5" cy="5" r="2.2"/><circle cx="19" cy="5" r="2.2"/><circle cx="12" cy="19" r="2.1"/>',
      Move: '<path d="M2 21h10m-8 0 1-5h4l1 5M7 16l2-8m3-2 6 3v4m-3-2v4l2 1m4-5v4l-2 1"/><circle cx="10" cy="6" r="2.5"/>',
      Check: '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
      Predict: '<circle cx="4" cy="17" r="1.7"/><path d="m6 16 4-4 4 1m3-3 4-6m-5 0h5v5"/><circle cx="15" cy="13" r="1.7"/>'
    };
    let active = 0;
    function renderStep(index) {
      // The optional demo is outside the four-step cycle. Feedback returns to Observe.
      const opening = isICL() && index === -1;
      const [label, , heading, text, example, photo, caption] = opening ? openingDemo : modes[active].steps[index];
      const slot = index % 4;
      stages.querySelectorAll("button").forEach(b => mark(b, Number(b.dataset.step) === slot));
      $("walkthrough").dataset.phase = opening ? "demo" : String(index);
      $("icl-loop-example").hidden = !opening;
      $("method-index").textContent = opening ? "Opening message · Once per episode"
        : index === 4 ? "Next iteration" : "0" + (slot + 1) + "  /  04   ·   " + label;
      $("method-heading").textContent = heading;
      $("method-explanation").textContent = text;
      $("method-example").textContent = example;
      shot.alt = caption;
      shot.src = isICL() ? iclAssets + photo : assetRoot + photo;
      $("method-caption").textContent = caption;
      mark($("return-label"), index === 4);
    }
    shot.onload = () => {
      if (!reduced.matches) shot.animate([{opacity: 0.45}, {opacity: 1}], {duration: 240});
    };
    function show(index) {
      active = index;
      const method = modes[index];
      $("protocol").dataset.track = ["zero", "few", "icl"][index];
      all("#method-tabs button").forEach((b, i) => mark(b, i === index));
      $("method-intro").textContent = method.intro;
      $("stop-key").textContent = method.end;
      $("method-stop").textContent = method.stop;
      $("method-title").textContent = method.title;
      $("method-extra").textContent = method.more;
      $("method-details").open = false;
      $("return-label").textContent = method.feedback;
      const visible = method.steps.slice(0, 4);
      if (isICL()) visible.unshift(openingDemo);
      stages.replaceChildren(...visible.map(([head, note], i) => {
        const step = isICL() ? i - 1 : i;
        const b = document.createElement("button");
        b.type = "button";
        b.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true">' + symbols[head === "Act" ? "Move" : head] + "</svg><strong>" + head + "</strong><small>" + note + "</small>";
        b.setAttribute("aria-controls", "method-explanation");
        b.dataset.step = String(step);
        b.onclick = () => renderStep(step);
        return b;
      }));
      [...stages.children].slice(0, -1).forEach((b, i) => {
        b.insertAdjacentHTML("afterend", '<svg class="forward" viewBox="0 0 22 12" style="left:' + (100 / visible.length) * (i + 1) + '%" aria-hidden="true"><path d="M1 6H20M15 1L20 6 15 11"/></svg>');
      });
      renderStep(isICL() ? -1 : 0);
    }
    buttons($("method-tabs"), ["Zero-shot", "Few-shot", "ICL"], i => {
      show(i);
      if (i === 2) history.replaceState(null, "", "#icl-loop");
      else if (location.hash === "#icl-loop") history.replaceState(null, "", "#inference-loop");
    });
    $("return-label").onclick = () => renderStep(4);
    show(0);
    return show;
  }

  // 4. Docs Shell State, Hash Router, Right TOC Scrollspy, Pager, Mobile Drawer
  const shell = $("docs-shell");
  const sidebar = $("docs-sidebar");
  const backdrop = $("docs-backdrop");
  const drawerOpenBtn = $("docs-drawer-open");
  const drawerCloseBtn = $("docs-drawer-close");
  const mobileCrumb = $("docs-mobile-crumb");
  const tocList = $("docs-toc-list");
  const mobileToc = $("docs-mobile-toc");
  const mobileTocList = $("docs-mobile-toc-list");
  const mobileTocActive = $("docs-mobile-toc-active");
  const pagerEl = $("docs-pager");
  const pages = Object.fromEntries(PAGE_ORDER.map(id => [id, $(id)]).filter(([, el]) => Boolean(el)));

  let currentPage = "overview";
  let tocObserver = null;

  function setDrawer(open) {
    if (!sidebar || !backdrop) return;
    sidebar.classList.toggle("is-open", open);
    backdrop.classList.toggle("is-open", open);
    if (drawerOpenBtn) drawerOpenBtn.setAttribute("aria-expanded", String(open));
  }

  if (drawerOpenBtn) drawerOpenBtn.addEventListener("click", () => setDrawer(true));
  if (drawerCloseBtn) drawerCloseBtn.addEventListener("click", () => setDrawer(false));
  if (backdrop) backdrop.addEventListener("click", () => setDrawer(false));

  function buildToc(section) {
    if (tocObserver) { tocObserver.disconnect(); tocObserver = null; }
    const headings = [...section.querySelectorAll("h2[id], h3[id]")];
    const items = headings.map(h => ({ id: h.id, text: h.textContent.trim(), isH3: h.tagName === "H3", el: h }));

    function renderInto(ul, closeOnClick) {
      if (!ul) return;
      ul.replaceChildren(...items.map(item => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = "#" + item.id;
        a.textContent = item.text;
        if (item.isH3) a.className = "is-h3";
        a.addEventListener("click", e => {
          e.preventDefault();
          item.el.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" });
          history.replaceState(null, "", "#" + item.id);
          setActiveToc(item.id);
          if (closeOnClick && mobileToc) mobileToc.open = false;
        });
        li.append(a);
        return li;
      }));
    }

    renderInto(tocList, false);
    renderInto(mobileTocList, true);
    if (mobileToc) mobileToc.hidden = items.length === 0 || section.dataset.wide === "true";

    function setActiveToc(id) {
      const target = items.find(i => i.id === id) || items[0];
      if (!target) return;
      if (tocList) {
        tocList.querySelectorAll("a").forEach(a => a.classList.toggle("is-active", a.getAttribute("href") === "#" + target.id));
      }
      if (mobileTocActive) mobileTocActive.textContent = target.text;
    }

    if (items.length) {
      setActiveToc(items[0].id);
      if ("IntersectionObserver" in window) {
        tocObserver = new IntersectionObserver(entries => {
          const visible = entries.filter(e => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
          if (visible.length) setActiveToc(visible[0].target.id);
        }, { rootMargin: "-84px 0px -68% 0px", threshold: 0 });
        items.forEach(item => tocObserver.observe(item.el));
      }
    }
  }

  function renderPager(pageId) {
    if (!pagerEl) return;
    const idx = PAGE_ORDER.indexOf(pageId);
    const nodes = [];
    if (idx > 0) {
      const prevId = PAGE_ORDER[idx - 1];
      const a = document.createElement("a");
      a.className = "docs-pager-card";
      a.href = "#" + prevId;
      a.innerHTML = '<span class="docs-pager-dir">← Previous</span><span class="docs-pager-title">' + pages[prevId].dataset.title + "</span>";
      nodes.push(a);
    }
    if (idx >= 0 && idx < PAGE_ORDER.length - 1) {
      const nextId = PAGE_ORDER[idx + 1];
      const a = document.createElement("a");
      a.className = "docs-pager-card is-next";
      a.href = "#" + nextId;
      a.innerHTML = '<span class="docs-pager-dir">Next →</span><span class="docs-pager-title">' + pages[nextId].dataset.title + "</span>";
      nodes.push(a);
    }
    pagerEl.replaceChildren(...nodes);
  }


  function updateSidebarActive(pageId) {
    all("#docs-nav .docs-nav-link").forEach(a => {
      const active = a.dataset.page === pageId;
      a.classList.toggle("is-active", active);
      if (active) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  }

  // 5. Live Sidebar Quick-Search / Filter
  function initSidebarSearch() {
    const input = $("docs-search");
    if (!input) return;

    function runFilter() {
      const q = input.value.trim().toLowerCase();
      all("#docs-nav .docs-nav-group").forEach(group => {
        let visibleCount = 0;
        group.querySelectorAll("li").forEach(li => {
          const text = li.textContent.toLowerCase();
          const match = !q || text.includes(q);
          li.hidden = !match;
          if (match) visibleCount++;
        });
        group.hidden = Boolean(q && visibleCount === 0);
        if (q && visibleCount > 0) group.open = true;
      });
    }

    input.addEventListener("input", runFilter);
    document.addEventListener("keydown", e => {
      const tag = document.activeElement?.tagName;
      const editing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
      if ((e.key === "/" && !editing) || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k")) {
        e.preventDefault();
        if (window.innerWidth <= 900) setDrawer(true);
        input.focus();
        input.select();
      } else if (e.key === "Escape") {
        setDrawer(false);
      }
    });
  }

  // 6. Hash Router & Page Activation
  let hasRendered = false;
  function showPage(pageId, subAnchorEl) {
    if (!pages[pageId]) pageId = "overview";
    const changed = hasRendered && currentPage !== pageId;
    if (changed && currentPage === "icl") {
      all("#icl video").forEach(video => video.pause());
    }
    currentPage = pageId;
    hasRendered = true;
    for (const [id, el] of Object.entries(pages)) {
      const isTarget = id === pageId;
      el.classList.toggle("is-active", isTarget);
      el.classList.remove("is-entering");
    }
    const activeEl = pages[pageId];
    if (changed && !reduced.matches) {
      void activeEl.offsetWidth;
      activeEl.classList.add("is-entering");
    }
    if (shell) shell.classList.remove("is-wide");
    if (mobileCrumb) mobileCrumb.textContent = activeEl.dataset.title || pageId;
    document.title = (activeEl.dataset.title || "Get Started") + " · EmbodiGrade Docs";
    updateSidebarActive(pageId);
    renderPager(pageId);
    buildToc(activeEl);
    setDrawer(false);
    if (subAnchorEl) {
      requestAnimationFrame(() => subAnchorEl.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" }));
    } else {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }

  function applyHashRoute() {
    const raw = decodeURIComponent(location.hash.replace(/^#/, "")).trim();
    if (raw === "tasks" || raw.startsWith("tasks/")) {
      history.replaceState(null, "", "#overview");
      showPage("overview", null);
      return;
    }

    if (raw === "icl-loop") {
      selectTrack(2);
      showPage("inference-loop", null);
      return;
    }
    const mapped = ALIASES[raw] || raw;
    if (pages[mapped]) {
      showPage(mapped, null);
      return;
    }

    const targetEl = raw ? $(raw) : null;
    if (targetEl) {
      const owner = targetEl.closest(".doc-page");
      if (owner && pages[owner.id]) {
        showPage(owner.id, targetEl);
        return;
      }
    }
    showPage("overview", null);
  }

  window.addEventListener("hashchange", applyHashRoute);
  all("#docs-nav .docs-nav-link").forEach(a => {
    a.addEventListener("click", () => setDrawer(false));
  });

  // Initialize all components
  initQuickstartTabs();
  const selectTrack = initInferenceLoop();
  initSidebarSearch();
  const demoSources = all("[data-icl-demo-message]");
  for (const button of demoSources) {
    button.addEventListener("click", () => {
      demoSources.forEach(source => mark(source, source === button));
      $("icl-brief-source").textContent = "[" + button.dataset.iclDemoMessage + "]";
    });
  }
  applyHashRoute();
})();
