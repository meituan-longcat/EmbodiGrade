"use strict";

(function () {
  const SLUG_RE = /^[A-Za-z0-9_.-]+$/;
  const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

  const TRACK_META = {
    "zero-shot": { label: "Zero-shot (Sim)", seeds: [0], epochs: 0 },
    "few-shot": { label: "Few-shot (Sim)", seeds: [0, 1, 2], epochs: 3 }
  };

  const ZERO_SHOT_PROTOCOLS = {
    websocket: {
      label: "WebSocket",
      schemes: ["ws:", "wss:"],
      example: "wss://model.example.org",
      hint: "Enter a ws:// or wss:// URL the evaluator can connect to."
    },
    "http-mcp": {
      label: "HTTP agent with MCP",
      schemes: ["http:", "https:"],
      example: "http://model.example.org:8765/episode",
      hint: "Enter the final /episode URL. The agent must also be able to reach the evaluator's MCP callback."
    }
  };

  const CATEGORY_ORDER = ["Agent", "VLA", "WAM", "LLM", "VLM", "IL"];

  const form = $("submit-form");
  const confirmPanel = $("confirmation-panel");
  const errorBox = $("form-error");
  const categoryPreview = $("category-preview");
  const toggleApi = $("toggle-third-party-api");
  const apiPanel = $("api-disclosure-panel");
  const servicePanel = $("zero-shot-service-panel");
  const serviceUrl = $("field-service-url");
  const agentReminder = $("agent-reminder");
  const endpointStatus = $("endpoint-status");
  const generatedYamlEl = $("generated-yaml");
  const yamlFilenameLabel = $("yaml-filename-label");
  const btnDownload = $("btn-download-yaml");
  const btnMailto = $("btn-mailto");
  const maintainerMailto = btnMailto.getAttribute("href");
  const btnEdit = $("btn-edit");
  const btnEditBottom = $("btn-edit-bottom");
  const btnReset = $("btn-reset");
  const btnSubmit = $("btn-submit");

  let latestManifest = { slug: "model", yaml: "" };

  function checkedValues(name) {
    return all(`input[name="${name}"]:checked`).map(el => el.value);
  }

  function selectedRadio(name) {
    const el = document.querySelector(`input[name="${name}"]:checked`);
    return el ? el.value : "";
  }

  function orderedCategories(list) {
    return CATEGORY_ORDER.filter(cat => list.includes(cat));
  }

  function yamlQuote(value) {
    const str = String(value == null ? "" : value)
      .replace(/\\/g, "\\\\")
      .replace(/"/g, '\\"')
      .replace(/\r?\n/g, " ");
    return `"${str}"`;
  }

  function yamlBlockScalar(value, indent) {
    const lines = String(value == null ? "" : value)
      .trim()
      .split(/\r?\n/)
      .map(line => `${" ".repeat(indent)}${line.trimEnd()}`);
    return `|\n${lines.join("\n")}`;
  }

  function isValidHttpUrl(raw) {
    if (!raw) return true;
    try {
      const parsed = new URL(raw);
      return parsed.protocol === "http:" || parsed.protocol === "https:";
    } catch {
      return false;
    }
  }

  function updateCategoryUI() {
    const cats = orderedCategories(checkedValues("categories"));
    categoryPreview.hidden = cats.length === 0;
    categoryPreview.textContent = cats.join(" + ");
    agentReminder.hidden = !cats.includes("Agent");
  }

  function updateApiDisclosureUI() {
    const enabled = toggleApi.checked;
    apiPanel.hidden = !enabled;
    for (const id of ["field-api-provider", "field-api-model", "field-api-version", "field-api-params"]) {
      const el = $(id);
      if (!el) continue;
      el.required = enabled;
      if (!enabled) {
        el.classList.remove("is-invalid");
        el.removeAttribute("aria-invalid");
      }
    }
  }

  function updateServiceUI() {
    const tracks = checkedValues("tracks");
    const protocol = ZERO_SHOT_PROTOCOLS[selectedRadio("service_protocol")];
    servicePanel.hidden = !tracks.includes("zero-shot");
    serviceUrl.disabled = servicePanel.hidden || !protocol;
    serviceUrl.required = !serviceUrl.disabled;
    serviceUrl.placeholder = protocol?.example || "";
    $("service-url-hint").textContent = protocol?.hint || "Choose a protocol and enter the URL the evaluator can reach.";
    $("few-shot-interface").hidden = !tracks.includes("few-shot");
    if (serviceUrl.disabled) {
      serviceUrl.classList.remove("is-invalid");
      serviceUrl.removeAttribute("aria-invalid");
    }
  }

  function isValidServiceUrl(value, serviceProtocol) {
    try {
      const url = new URL(value);
      return ZERO_SHOT_PROTOCOLS[serviceProtocol].schemes.includes(url.protocol)
        && !url.username && !url.password && !url.hash
        && (serviceProtocol !== "http-mcp" || url.pathname.endsWith("/episode"));
    } catch {
      return false;
    }
  }

  function clearInvalidStates() {
    for (const el of all(".is-invalid")) {
      el.classList.remove("is-invalid");
      el.removeAttribute("aria-invalid");
    }
    for (const el of all(".group-invalid")) {
      el.classList.remove("group-invalid");
    }
    errorBox.hidden = true;
    errorBox.innerHTML = "";
  }

  function markFieldInvalid(el) {
    if (!el) return;
    el.classList.add("is-invalid");
    el.setAttribute("aria-invalid", "true");
  }

  function collectFormData() {
    const tracks = checkedValues("tracks");
    const categories = orderedCategories(checkedValues("categories"));
    const serviceProtocol = selectedRadio("service_protocol");
    const zeroShotService = tracks.includes("zero-shot")
      ? { protocol: serviceProtocol, url: serviceUrl.value.trim() }
      : null;
    const interfaces = [
      zeroShotService && ZERO_SHOT_PROTOCOLS[serviceProtocol]?.label,
      tracks.includes("few-shot") && "XPolicyLab"
    ].filter(Boolean);
    const usesApi = toggleApi.checked;
    const protocolAck = Boolean($("field-ack").checked);

    return {
      tracks,
      categories,
      team_name: $("field-team").value.trim(),
      organization: $("field-org").value.trim(),
      model_slug: $("field-slug").value.trim(),
      contact_email: $("field-email").value.trim(),
      repo_url: $("field-repo").value.trim(),
      paper_url: $("field-paper").value.trim(),
      runtime_interface: interfaces.join(" + "),
      zero_shot_service: zeroShotService,
      uses_third_party_api: usesApi,
      third_party_api: usesApi
        ? {
            provider: $("field-api-provider").value.trim(),
            model_id: $("field-api-model").value.trim(),
            pinned_version: $("field-api-version").value.trim(),
            inference_params: $("field-api-params").value.trim()
          }
        : null,
      method_summary: $("field-summary").value.trim(),
      acknowledgments: {
        single_fixed_system: protocolAck,
        no_rollout_feedback_iteration: protocolAck,
        three_day_artifact_release: protocolAck,
        protocol_acknowledged: protocolAck
      }
    };
  }

  function validateForm(data) {
    clearInvalidStates();
    const errors = [];
    let firstFocus = null;

    function recordError(message, targetEl, isGroup) {
      errors.push(message);
      if (isGroup && targetEl) {
        targetEl.classList.add("group-invalid");
        if (!firstFocus) firstFocus = targetEl.querySelector("input");
      } else if (targetEl) {
        markFieldInvalid(targetEl);
        if (!firstFocus) firstFocus = targetEl;
      }
    }

    if (data.tracks.length === 0) {
      recordError("Select at least one evaluation track.", $("group-tracks"), true);
    }
    if (data.categories.length === 0) {
      recordError("Select at least one model category.", $("group-categories"), true);
    }
    if (!data.team_name) {
      recordError("Enter your Team / Lab name.", $("field-team"));
    }
    if (!data.organization) {
      recordError("Enter your Organization.", $("field-org"));
    }
    if (!data.model_slug) {
      recordError("Enter a Model Slug.", $("field-slug"));
    } else if (!SLUG_RE.test(data.model_slug)) {
      recordError("Model Slug may only use letters, digits, _, ., and -.", $("field-slug"));
    }
    if (!data.contact_email || !EMAIL_RE.test(data.contact_email)) {
      recordError("Enter a valid Contact Email.", $("field-email"));
    }
    if (data.repo_url && !isValidHttpUrl(data.repo_url)) {
      recordError("Code Repo URL must start with http:// or https://.", $("field-repo"));
    }
    if (data.paper_url && !isValidHttpUrl(data.paper_url)) {
      recordError("Paper URL must start with http:// or https://.", $("field-paper"));
    }
    if (data.zero_shot_service) {
      const { protocol, url } = data.zero_shot_service;
      if (!ZERO_SHOT_PROTOCOLS[protocol]) {
        recordError("Select a Zero-shot service protocol.", $("group-interface"), true);
      } else if (!isValidServiceUrl(url, protocol)) {
        recordError(
          ZERO_SHOT_PROTOCOLS[protocol].hint + " Use a URL with no embedded credentials or fragment.",
          serviceUrl
        );
      }
    }
    if (data.uses_third_party_api && data.third_party_api) {
      if (!data.third_party_api.provider) recordError("Enter the 3rd-party API Provider.", $("field-api-provider"));
      if (!data.third_party_api.model_id) recordError("Enter the 3rd-party API Model ID.", $("field-api-model"));
      if (!data.third_party_api.pinned_version) recordError("Enter the 3rd-party API Pinned Version.", $("field-api-version"));
      if (!data.third_party_api.inference_params) recordError("Enter the 3rd-party API Inference Params.", $("field-api-params"));
    }
    if (!data.method_summary || data.method_summary.length < 10) {
      recordError("Enter a brief Method Summary.", $("field-summary"));
    }
    if (!data.acknowledgments.protocol_acknowledged) {
      $("ack-wrapper").classList.add("is-invalid");
      errors.push("Confirm agreement with the EmbodiGrade Evaluation Protocol.");
      if (!firstFocus) firstFocus = $("field-ack");
    }

    if (errors.length > 0) {
      const heading = document.createElement("strong");
      heading.textContent = `Missing or invalid fields (${errors.length}):`;
      const list = document.createElement("ul");
      for (const msg of errors) {
        const li = document.createElement("li");
        li.textContent = msg;
        list.appendChild(li);
      }
      errorBox.replaceChildren(heading, list);
      errorBox.hidden = false;
      if (firstFocus && typeof firstFocus.focus === "function") {
        firstFocus.focus({ preventScroll: false });
      } else {
        errorBox.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "center" });
      }
      return false;
    }
    return true;
  }

  function buildManifestYaml(data, isDraft) {
    const slug = data.model_slug || (isDraft ? "example_vla_v1" : "model");
    const tracks = data.tracks.length ? data.tracks : (isDraft ? ["<track>"] : []);
    const cats = data.categories.length ? data.categories : (isDraft ? ["<category>"] : []);
    const lines = [
      "# EmbodiGrade Official Evaluation Submission Manifest",
      `# Target path: submissions/${slug}/submission.yaml`,
      'schema_version: "1.0"',
      'protocol_version: "1.0"',
      `generated_at: ${yamlQuote(new Date().toISOString())}`,
      "",
      "submission:",
      `  model_slug: ${yamlQuote(data.model_slug || "<model_slug>")}`,
      `  team_name: ${yamlQuote(data.team_name || "<team_name>")}`,
      `  organization: ${yamlQuote(data.organization || "<organization>")}`,
      `  contact_email: ${yamlQuote(data.contact_email || "<contact_email>")}`,
      `  tracks: [${tracks.map(t => yamlQuote(t)).join(", ")}]`,
      `  model_categories: [${cats.map(c => yamlQuote(c)).join(", ")}]`,
      `  category_tag: ${yamlQuote(cats.join(" + "))}`,
      `  runtime_interface: ${yamlQuote(data.runtime_interface || "<runtime_interface>")}`,
      `  code_repo_url: ${yamlQuote(data.repo_url || "TBD (within 3 days of listing)")}`,
      `  paper_url: ${yamlQuote(data.paper_url || "N/A")}`,
      "",
      "method_summary: " + yamlBlockScalar(data.method_summary || "<method_summary>", 2),
      "",
      "track_parameters:"
    ];

    for (const trackId of data.tracks) {
      const meta = TRACK_META[trackId];
      if (!meta) continue;
      lines.push(`  ${trackId}:`);
      lines.push(`    eval_seeds: [${meta.seeds.join(", ")}]`);
      if (trackId === "zero-shot") {
        lines.push(`    runtime_interface: ${yamlQuote(ZERO_SHOT_PROTOCOLS[data.zero_shot_service.protocol].label)}`);
      } else {
        lines.push('    runtime_interface: "XPolicyLab"');
      }
      if (meta.epochs !== null) lines.push(`    training_epochs: ${meta.epochs}`);
    }
    if (data.tracks.length === 0 && isDraft) {
      lines.push("  <select_track>: { eval_seeds: [...] }");
    }

    lines.push("");
    lines.push("third_party_foundation_api:");
    lines.push(`  used: ${data.uses_third_party_api ? "true" : "false"}`);
    if (data.uses_third_party_api && data.third_party_api) {
      lines.push(`  provider: ${yamlQuote(data.third_party_api.provider || "<provider>")}`);
      lines.push(`  model_id: ${yamlQuote(data.third_party_api.model_id || "<model_id>")}`);
      lines.push(`  pinned_version: ${yamlQuote(data.third_party_api.pinned_version || "<pinned_version>")}`);
      lines.push(`  inference_params: ${yamlQuote(data.third_party_api.inference_params || "<inference_params>")}`);
    }

    if (data.categories.includes("Agent")) {
      lines.push("");
      lines.push("agent_track_disclosure:");
      lines.push("  fixed_harness_and_tools: true");
      lines.push("  no_task_specific_routing: true");
      lines.push('  open_dev_logs_url: "<URL_TO_OPEN_DEV_AND_EVAL_LOGS>"');
      lines.push('  general_skill_library_inventory: "<NONE_OR_REPO_PATH>"');
    }

    lines.push("");
    lines.push("compliance:");
    lines.push(`  single_fixed_system: ${data.acknowledgments.single_fixed_system}`);
    lines.push(`  no_rollout_feedback_iteration: ${data.acknowledgments.no_rollout_feedback_iteration}`);
    lines.push(`  three_day_artifact_release: ${data.acknowledgments.three_day_artifact_release}`);
    lines.push(`  protocol_acknowledged: ${data.acknowledgments.protocol_acknowledged}`);
    lines.push('  verification_status: "pending_official_evaluation"');
    lines.push("");

    return lines.join("\n");
  }

  function populateConfirmation(data, yamlText) {
    latestManifest = { slug: data.model_slug, yaml: yamlText };
    const trackLabels = data.tracks.map(id => (TRACK_META[id] ? TRACK_META[id].label : id));
    const relPath = `submissions/${data.model_slug}/submission.yaml`;

    $("confirm-title").textContent = data.model_slug;
    $("confirm-meta").textContent = [
      `${data.team_name} (${data.organization})`,
      trackLabels.join(", "),
      data.categories.join(" + "),
      data.runtime_interface
    ].join(" · ");

    yamlFilenameLabel.textContent = relPath;
    generatedYamlEl.textContent = yamlText;
    $("next-step-path").textContent = relPath;
    $("service-handoff").hidden = !data.zero_shot_service;
    $("pr-handoff").hidden = !data.tracks.includes("few-shot");

    const subject = `[EmbodiGrade Eval] ${data.model_slug} — ${data.team_name}`;
    const service = data.zero_shot_service;
    const serviceDetails = service
      ? `Private Zero-shot service details\nProtocol: ${ZERO_SHOT_PROTOCOLS[service.protocol].label}\nService URL: ${service.url}\n\n`
      : "";
    const body = `Hello EmbodiGrade Maintainers,\n\n${serviceDetails}Submission manifest for ${data.model_slug} (${data.categories.join(" + ")}):\n\n${yamlText}`;
    btnMailto.href = `${maintainerMailto}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
  }

  async function maybePostToEndpoint(data, yamlText) {
    const endpoint = typeof window.EMBODIGRADE_SUBMIT_ENDPOINT === "string"
      ? window.EMBODIGRADE_SUBMIT_ENDPOINT.trim()
      : "";
    if (!endpoint) {
      endpointStatus.hidden = true;
      return;
    }

    endpointStatus.hidden = false;
    endpointStatus.className = "endpoint-status";
    endpointStatus.textContent = "Submitting manifest to intake endpoint…";

    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          schema_version: "1.0",
          protocol_version: "1.0",
          ...data,
          manifest_yaml: yamlText
        })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      let ref = "";
      try {
        const json = await res.json();
        const id = json && (json.id || json.submission_id || json.reference);
        if (id) ref = ` (Ref: ${id})`;
      } catch {
        // Non-JSON response is acceptable
      }
      endpointStatus.className = "endpoint-status is-ok";
      endpointStatus.textContent = `Submitted to intake endpoint${ref}.`;
    } catch (err) {
      endpointStatus.className = "endpoint-status is-error";
      endpointStatus.textContent = `Intake endpoint unreachable (${err.message}). Use the email and manifest below to send your submission.`;
    }
  }

  function showConfirmation() {
    form.hidden = true;
    confirmPanel.hidden = false;
    confirmPanel.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" });
    confirmPanel.focus({ preventScroll: true });
  }

  function showFormForEdit() {
    confirmPanel.hidden = true;
    form.hidden = false;
    form.scrollIntoView({ behavior: reduced.matches ? "auto" : "smooth", block: "start" });
    const slugField = $("field-slug");
    if (slugField) slugField.focus({ preventScroll: true });
  }

  function downloadYaml() {
    const blob = new Blob([latestManifest.yaml], { type: "text/yaml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${latestManifest.slug}-submission.yaml`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function clearEventTargetInvalid(e) {
    const el = e.target;
    if (el && el.classList && el.classList.contains("is-invalid")) {
      el.classList.remove("is-invalid");
      el.removeAttribute("aria-invalid");
    }
    const group = el && el.closest ? el.closest(".group-invalid") : null;
    if (group) group.classList.remove("group-invalid");
    const ack = el && el.closest ? el.closest(".ack-row.is-invalid") : null;
    if (ack) ack.classList.remove("is-invalid");
  }

  if (!form) return;

  for (const box of all('input[name="categories"]')) {
    box.addEventListener("change", updateCategoryUI);
  }
  for (const input of all('input[name="tracks"], input[name="service_protocol"]')) {
    input.addEventListener("change", updateServiceUI);
  }
  toggleApi.addEventListener("change", updateApiDisclosureUI);
  form.addEventListener("input", clearEventTargetInvalid);
  form.addEventListener("change", clearEventTargetInvalid);

  form.addEventListener("submit", async e => {
    e.preventDefault();
    const data = collectFormData();
    if (!validateForm(data)) return;

    const yamlText = buildManifestYaml(data, false);
    populateConfirmation(data, yamlText);
    showConfirmation();

    if (btnSubmit) btnSubmit.disabled = true;
    try {
      await maybePostToEndpoint(data, yamlText);
    } finally {
      if (btnSubmit) btnSubmit.disabled = false;
    }
  });

  btnDownload.addEventListener("click", downloadYaml);
  btnEdit.addEventListener("click", showFormForEdit);
  btnEditBottom.addEventListener("click", showFormForEdit);

  btnReset.addEventListener("click", () => {
    form.reset();
    clearInvalidStates();
    updateCategoryUI();
    updateApiDisclosureUI();
    updateServiceUI();
  });

  updateCategoryUI();
  updateApiDisclosureUI();
  updateServiceUI();
})();
