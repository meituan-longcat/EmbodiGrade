"use strict";

(() => {
  const index = document.querySelector(".home-index");
  const entries = [...index.querySelectorAll("a")].map(link => ({
    link,
    target: document.getElementById(link.hash.slice(1)),
  }));
  const pretraining = index.querySelector(".home-index-group");
  const galleries = [...document.querySelectorAll(".wall-viewport[data-wall]")];
  const desktop = matchMedia("(min-width: 1240px)");
  let active;
  let overGallery = false;
  let frame = 0;

  function update() {
    frame = 0;
    index.hidden = !desktop.matches;
    if (index.hidden) return;

    const rail = index.getBoundingClientRect();
    const line = Math.min(rail.top + 15, innerHeight * .35);
    const current = entries.findLast(({target}) => target.getBoundingClientRect().top <= line);
    if (current !== active) {
      active?.link.removeAttribute("aria-current");
      current?.link.setAttribute("aria-current", "location");
      pretraining.classList.toggle("is-active", Boolean(current && pretraining.contains(current.link)));
      active = current;
    }

    // Wait for the gallery to clear the gutter before showing the index again.
    const clearance = overGallery ? 36 : 8;
    const bottom = index.getBoundingClientRect().bottom;
    overGallery = galleries.some(gallery => {
      const box = gallery.getBoundingClientRect();
      return box.top < bottom + clearance && box.bottom > rail.top - clearance
        && box.left < rail.right && box.right > rail.left;
    });
    index.classList.toggle("is-hidden", !current || overGallery);
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(update);
  }

  window.addEventListener("scroll", schedule, {passive: true});
  window.addEventListener("resize", schedule);
  window.addEventListener("load", schedule, {once: true});
  window.addEventListener("hashchange", schedule);
  update();
})();
