"use strict";

(() => {
  const root = document.documentElement;
  const langButtons = all(".lang-btn[data-set-lang]");
  const tocNav = $("protocol-toc");
  const mobileToc = $("mobile-toc");
  const mobileCurrent = $("mobile-toc-current");
  const liveRegion = $("protocol-live");
  const desktopLinks = all("#protocol-toc a.toc-link");
  const mobileLinks = all("#mobile-toc a.toc-link");

  function getLang() {
    return root.dataset.protocolLang === "zh" ? "zh" : "en";
  }

  // Build ordered list of section targets from TOC links
  const anchorOrder = (desktopLinks.length ? desktopLinks : mobileLinks)
    .map(link => {
      const id = link.hash.slice(1);
      const target = $(id);
      if (!target) return null;
      return {
        id,
        target,
        labelEn: link.dataset.shortLabelEn || link.textContent.trim(),
        labelZh: link.dataset.shortLabelZh || link.textContent.trim(),
      };
    })
    .filter(Boolean);

  const linkMap = new Map();
  for (const link of [...desktopLinks, ...mobileLinks]) {
    const id = link.hash.slice(1);
    if (!linkMap.has(id)) linkMap.set(id, []);
    linkMap.get(id).push(link);
  }

  let currentId = "";
  let rafId = 0;

  function updateMobileLabel(id) {
    if (!mobileCurrent || !id) return;
    const item = anchorOrder.find(entry => entry.id === id);
    if (!item) return;
    mobileCurrent.textContent = getLang() === "zh" ? item.labelZh : item.labelEn;
  }

  function applyActive(id, forceLabel = false) {
    if (!id) return;
    if (id === currentId) {
      if (forceLabel) updateMobileLabel(id);
      return;
    }
    currentId = id;

    for (const [entryId, links] of linkMap.entries()) {
      const isActive = entryId === id;
      for (const link of links) {
        if (isActive) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      }
    }

    // Highlight parent group when inside a nested Agent Track rule (#agent-1 .. #agent-9)
    const inAgentSub = id !== "agent-rules" && id.startsWith("agent-");
    for (const group of all(".toc-group")) {
      group.classList.toggle("is-ancestor", inAgentSub);
    }

    updateMobileLabel(id);

    // Keep the active desktop TOC link inside the sidebar viewport without moving the page
    if (tocNav && tocNav.offsetParent !== null) {
      const activeDesktop = desktopLinks.find(link => link.hash === `#${id}`);
      if (activeDesktop) {
        const navRect = tocNav.getBoundingClientRect();
        const itemRect = activeDesktop.getBoundingClientRect();
        if (itemRect.top < navRect.top + 16 || itemRect.bottom > navRect.bottom - 16) {
          activeDesktop.scrollIntoView({block: "nearest", behavior: "auto"});
        }
      }
    }
  }

  function computeActive() {
    rafId = 0;
    if (!anchorOrder.length) return;
    const threshold = 142;
    const atBottom =
      window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24;

    if (atBottom) {
      applyActive(anchorOrder[anchorOrder.length - 1].id);
      return;
    }

    let active = anchorOrder[0].id;
    for (const entry of anchorOrder) {
      if (entry.target.getBoundingClientRect().top <= threshold) {
        active = entry.id;
      } else {
        break;
      }
    }
    applyActive(active);
  }

  function scheduleCompute() {
    if (!rafId) rafId = requestAnimationFrame(computeActive);
  }

  // Bilingual language toggle (?lang=en | ?lang=zh) preserving #hash
  function setLanguage(lang, updateUrl) {
    const resolved = lang === "zh" ? "zh" : "en";
    root.dataset.protocolLang = resolved;
    root.lang = resolved === "zh" ? "zh-CN" : "en";
    document.title =
      resolved === "zh"
        ? "评测协议 · EmbodiGrade"
        : "Evaluation Protocol · EmbodiGrade";

    for (const btn of langButtons) {
      btn.setAttribute("aria-pressed", String(btn.dataset.setLang === resolved));
    }

    if (updateUrl) {
      try {
        const url = new URL(window.location.href);
        url.searchParams.set("lang", resolved);
        history.replaceState(null, "", url.pathname + url.search + window.location.hash);
      } catch {
        // Ignore history restrictions on non-HTTP origins
      }
    }

    updateMobileLabel(currentId || (anchorOrder[0] && anchorOrder[0].id));
    scheduleCompute();

    if (liveRegion && updateUrl) {
      liveRegion.textContent =
        resolved === "zh" ? "已切换为中文版本" : "Switched to English version";
    }
  }

  for (const btn of langButtons) {
    btn.addEventListener("click", () => setLanguage(btn.dataset.setLang, true));
  }

  addEventListener("popstate", () => {
    const param = new URLSearchParams(window.location.search).get("lang");
    setLanguage(param === "zh" ? "zh" : "en", false);
  });

  // Scrollspy & mobile TOC listeners
  if (anchorOrder.length) {
    addEventListener("scroll", scheduleCompute, {passive: true});
    addEventListener("resize", scheduleCompute, {passive: true});
    addEventListener("hashchange", () => {
      const hashId = location.hash.slice(1);
      if (hashId && linkMap.has(hashId)) applyActive(hashId, true);
      else computeActive();
    });

    if (mobileToc) {
      mobileToc.addEventListener("click", e => {
        if (e.target.closest("a.toc-link")) mobileToc.open = false;
      });
      mobileToc.addEventListener("keydown", e => {
        if (e.key === "Escape" && mobileToc.open) {
          mobileToc.open = false;
          const summary = mobileToc.querySelector("summary");
          if (summary) summary.focus();
        }
      });
    }
  }

  // Initialize language button state and initial active section
  setLanguage(getLang(), false);
  const initialHash = location.hash.slice(1);
  if (initialHash && linkMap.has(initialHash)) applyActive(initialHash, true);
  else computeActive();

  // Copyable section anchor links (preserves active ?lang= query param)
  const anchorButtons = all(".anchor-copy[data-anchor]");
  if (!anchorButtons.length) return;

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      const helper = document.createElement("textarea");
      helper.value = text;
      helper.setAttribute("readonly", "");
      helper.style.position = "fixed";
      helper.style.opacity = "0";
      document.body.appendChild(helper);
      helper.select();
      let ok = false;
      try {
        ok = document.execCommand("copy");
      } catch {
        ok = false;
      }
      helper.remove();
      return ok;
    }
  }

  for (const button of anchorButtons) {
    let timer;
    button.addEventListener("click", async () => {
      const anchor = button.dataset.anchor;
      if (!anchor) return;
      const baseUrl = window.location.href.split("#")[0];
      const fullUrl = `${baseUrl}#${anchor}`;
      const ok = await copyText(fullUrl);

      try {
        history.replaceState(null, "", window.location.pathname + window.location.search + `#${anchor}`);
      } catch {
        // Ignore history restriction on opaque origins
      }

      clearTimeout(timer);
      button.dataset.copied = String(ok);
      if (liveRegion && ok) {
        liveRegion.textContent =
          getLang() === "zh"
            ? `已复制章节链接 #${anchor}`
            : `Copied link to section #${anchor}`;
      }
      timer = setTimeout(() => {
        button.dataset.copied = "false";
      }, 2000);
    });
  }
})();
