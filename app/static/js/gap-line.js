// Each line's dots start together, then move apart the first time the line is seen.
(() => {
  if (!("IntersectionObserver" in window)) return;
  document.documentElement.classList.add("js");
  const seen = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.classList.add("is-open");
      seen.unobserve(e.target);
    }
  }, { threshold: 1 });
  document.querySelectorAll("[data-gap-line]").forEach((line) => {
    if (!line.closest("[data-panel]")) seen.observe(line);
  });
})();
