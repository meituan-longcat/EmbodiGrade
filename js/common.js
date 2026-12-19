"use strict";

const assetRoot = "https://pub-f668514292e448cd991d8b223aa87d26.r2.dev/assets/";
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

function mark(button, selected) {
  button.setAttribute("aria-pressed", String(selected));
}

function buttons(container, items, select) {
  const controls = items.map((label, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = label;
    button.addEventListener("click", () => select(i));
    return button;
  });
  container.replaceChildren(...controls);
  return controls;
}

function onView(element, action) {
  if (!element || !("IntersectionObserver" in window)) return;
  const observer = new IntersectionObserver(entries => {
    if (entries[0].isIntersecting) {
      observer.disconnect();
      action();
    }
  }, {threshold: 0.25});
  observer.observe(element);
}

// One pass per diagram on scroll into view. Manual selection cancels timed playback.
function sequence(count, delay, draw, target) {
  let index = 0;
  let timer;
  let touched = false;
  function render() {
    draw(index);
  }
  function pause() {
    clearInterval(timer);
    timer = null;
  }
  function go(next) {
    touched = true;
    index = next;
    pause();
    render();
  }
  function play() {
    touched = true;
    if (index === count - 1) index = 0;
    timer = setInterval(() => {
      index++;
      if (index === count - 1) pause();
      render();
    }, delay);
    render();
  }
  function hold() {
    pause();
    if (target && $(target)) {
      for (const animation of $(target).getAnimations({subtree: true})) animation.pause();
    }
  }
  if (target && $(target)) {
    onView($(target), () => {
      if (!touched && !reduced.matches) play();
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(([entry]) => {
        if (!entry.isIntersecting && timer) hold();
      }).observe($(target));
    }
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && timer) hold();
  });
  reduced.addEventListener("change", () => {
    if (reduced.matches && timer) hold();
  });
  return {render, go};
}

function initNav() {
  const menuBtn = $("menu");
  const linksEl = $("links");
  if (!menuBtn || !linksEl) return;
  function menu(open) {
    linksEl.classList.toggle("open", open);
    menuBtn.setAttribute("aria-expanded", String(open));
  }
  menuBtn.onclick = () => menu(!linksEl.classList.contains("open"));
  document.addEventListener("click", e => {
    if (!e.target.closest("#menu") && !e.target.closest("#links")) menu(false);
  });
  linksEl.addEventListener("click", e => {
    if (e.target.closest("a")) menu(false);
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && linksEl.classList.contains("open")) {
      menu(false);
      menuBtn.focus();
    }
  });
}

function initCopyButtons() {
  for (const button of all("[data-copy]")) {
    const defaultLabel = button.textContent;
    let timer;
    button.addEventListener("click", async () => {
      const target = $(button.dataset.copy);
      if (!target) return;
      let success = false;
      try {
        await navigator.clipboard.writeText(target.textContent);
        success = true;
      } catch {
        const range = document.createRange();
        range.selectNodeContents(target);
        const sel = getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        success = document.execCommand("copy");
        if (success) sel.removeAllRanges();
      }
      clearTimeout(timer);
      button.textContent = success ? "Copied" : "Select and copy";
      timer = setTimeout(() => { button.textContent = defaultLabel; }, 2200);
    });
  }
}

initNav();
initCopyButtons();
