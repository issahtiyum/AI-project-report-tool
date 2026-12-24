(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  if (!("IntersectionObserver" in window)) return;

  // The header search appears once the main one has scrolled away
  const headerSearch = $("[data-header-search]");
  new IntersectionObserver(([e]) => {
    const show = !e.isIntersecting && e.boundingClientRect.top < 0;
    headerSearch.classList.toggle("is-visible", show);
    headerSearch.inert = !show;
  }).observe($(".hero .ticker-search"));

  // Pointing at an example, or typing its ticker, fills the excerpt with that company
  const excerpt = $("[data-excerpt]");
  if (excerpt) {
    const line = $("[data-gap-line]", excerpt);
    const field = (name) => $(`[data-field="${name}"]`, excerpt);
    const flags = $$("[data-flag]", excerpt);
    const words = { good: "Good", neutral: "Mixed", warn: "Weak" };
    const examples = $$("[data-example]");
    const show = (link) => {
      const d = link.dataset;
      examples.forEach((l) => l.toggleAttribute("data-active", l === link));
      line.style.setProperty("--rules", d.rules);
      line.style.setProperty("--model", d.model);
      line.dataset.status = d.status;
      $("[data-rules-value]", line).textContent = d.rules + "%";
      $("[data-model-value]", line).textContent = d.model + "%";
      field("name").textContent = d.name;
      field("verdict").textContent = d.verdict;
      field("distress").textContent = d.distress + "%";
      field("link").href = link.href;
      d.flags.split(",").forEach((flag, i) => {
        flags[i].dataset.flag = flag;
        flags[i].textContent = words[flag] || "Weak";
      });
    };
    examples.forEach((link) => {
      link.addEventListener("pointerenter", () => show(link));
      link.addEventListener("focus", () => show(link));
    });
    $("#ticker-main").addEventListener("input", (e) => {
      const match = examples.find((l) => l.dataset.ticker === e.target.value.trim().toUpperCase());
      if (match) show(match);
    });
  }

  // The panel beside the steps follows whichever step is in the middle of the screen
  const steps = $$("[data-step]");
  const panels = $$("[data-panel]");
  const activate = (i) => {
    steps.forEach((s, n) => s.classList.toggle("is-active", n === i));
    panels.forEach((p, n) => p.classList.toggle("is-active", n === i));
    const line = $("[data-gap-line]", panels[i]);
    if (line) line.classList.add("is-open");
  };
  if (steps.length) {
    const wide = matchMedia("(min-width: 56rem)");
    activate(0);
    const middle = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting && wide.matches) activate(steps.indexOf(e.target));
    }, { rootMargin: "-50% 0px -50% 0px" });
    steps.forEach((s) => middle.observe(s));
    // On narrow screens every panel is shown in place, so open each as it arrives
    const inPlace = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting || wide.matches) continue;
        e.target.classList.add("is-active");
        $("[data-gap-line]", e.target)?.classList.add("is-open");
      }
    }, { threshold: 0.6 });
    panels.forEach((p) => inPlace.observe(p));
  }
})();
