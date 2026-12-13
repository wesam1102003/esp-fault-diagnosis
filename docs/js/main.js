/* Scroll choreography: GSAP ScrollTrigger drives the 3D hero, counters, horizontal paradigms, reveals and lazy chart init. */
(function () {
  gsap.registerPlugin(ScrollTrigger);
  const H = window.Hero, S = H.state;
  const sections = [...document.querySelectorAll("main > section")];

  // dots nav
  const dots = document.getElementById("dots");
  sections.forEach(s => { const a = document.createElement("a"); a.href = "#" + s.id; a.innerHTML = `<span>${s.dataset.title || s.id}</span>`; dots.appendChild(a); s._dot = a; });
  sections.forEach(s => ScrollTrigger.create({ trigger: s, start: "top 55%", end: "bottom 55%", onToggle: e => s._dot.classList.toggle("on", e.isActive) }));

  // hero intro
  const intro = gsap.timeline({ paused: true });
  intro.from(".hero .kicker", { y: 20, opacity: 0, duration: .6 })
    .from(".hero h1 .line", { yPercent: 110, opacity: 0, stagger: .12, duration: .9, ease: "power4.out" }, "-=.3")
    .from(".hero .lede", { y: 20, opacity: 0, duration: .7 }, "-=.5")
    .from(".hero-cta .btn", { y: 16, opacity: 0, stagger: .1, duration: .5 }, "-=.4")
    .from(".topbar", { y: -40, opacity: 0, duration: .6 }, 0);
  window.addEventListener("load", () => {
    const L = document.getElementById("loader"); L.style.opacity = 0; setTimeout(() => L.remove(), 800);
    intro.play();
  });

  // 3D camera path across hero + story
  ScrollTrigger.create({ trigger: "#hero", start: "top top", endTrigger: "#story", end: "bottom bottom", scrub: 1.2, onUpdate: self => { S.progress = self.progress; } });
  gsap.to(".hero-text", { yPercent: -30, opacity: 0, ease: "none", scrollTrigger: { trigger: "#hero", start: "top top", end: "bottom 30%", scrub: true } });
  const cards = gsap.utils.toArray(".story-card");
  cards.forEach((c, i) => {
    gsap.from(c, { x: -60, opacity: 0, duration: .8, ease: "power3.out", scrollTrigger: { trigger: c, start: "top 80%", toggleActions: "play none none reverse" } });
    ScrollTrigger.create({
      trigger: c, start: "top 60%", end: "bottom 40%",
      onToggle: e => {
        if (!e.isActive) return;
        // step 0: assembled pump, 1: vibrating with a fault, 2: exploded (inside view)
        gsap.to(S, { explode: i === 2 ? 1 : i === 1 ? 0.15 : 0, shake: i === 1 ? 1 : 0, duration: 1.2, ease: "power2.inOut" });
        S.fault = i === 1 ? 2 : 0;
      }
    });
  });
  ScrollTrigger.create({ trigger: "#numbers", start: "top bottom", onEnter: () => S.visible = false, onLeaveBack: () => S.visible = true });

  ScrollTrigger.create({ trigger: "#story", start: "bottom top+=60", onEnter: () => document.querySelector(".topbar").classList.add("solid"), onLeaveBack: () => document.querySelector(".topbar").classList.remove("solid") });

  // counters
  function count(el) {
    if (el._done) return; el._done = true;
    const v = parseFloat(el.dataset.count); if (isNaN(v)) return;
    const dec = el.dataset.dec != null ? +el.dataset.dec : (v < 1 ? 3 : 0), suf = el.dataset.suffix || "";
    const o = { v: 0 };
    gsap.to(o, { v, duration: 1.8, ease: "power3.out", onUpdate: () => el.textContent = o.v.toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec }) + suf });
  }
  document.querySelectorAll("#numbers [data-count]").forEach(el => ScrollTrigger.create({ trigger: el, start: "top 85%", onEnter: () => count(el) }));
  gsap.from("#numbers .gbox", { y: 50, opacity: 0, stagger: .08, duration: .8, ease: "power3.out", scrollTrigger: { trigger: "#numbers .glance", start: "top 85%" } });
  ScrollTrigger.create({ trigger: "#numbers", start: "top 80%", once: true, onEnter: () => Dataset.init() });
  Team.sections.forEach(id => ScrollTrigger.create({ trigger: "#" + id, start: "top 85%", once: true, onEnter: () => Team.init(id) }));

  // equation tooltips: hover (or tap) any symbol
  const tipEl = document.getElementById("tip");
  document.querySelectorAll(".t[data-tip]").forEach(el => {
    const show = e => { tipEl.textContent = el.dataset.tip; tipEl.classList.add("on"); const r = el.getBoundingClientRect(); const w = Math.min(320, window.innerWidth - 20); tipEl.style.maxWidth = w + "px"; let x = r.left + r.width / 2 - tipEl.offsetWidth / 2; x = Math.max(10, Math.min(window.innerWidth - tipEl.offsetWidth - 10, x)); tipEl.style.left = x + "px"; tipEl.style.top = (r.top - tipEl.offsetHeight - 10 < 60 ? r.bottom + 10 : r.top - tipEl.offsetHeight - 10) + "px"; el.classList.add("hot"); };
    const hide = () => { tipEl.classList.remove("on"); el.classList.remove("hot"); };
    el.addEventListener("mouseenter", show); el.addEventListener("mouseleave", hide); el.addEventListener("click", show);
  });
  window.addEventListener("scroll", () => tipEl.classList.remove("on"), { passive: true });

  // horizontal paradigms
  const track = document.getElementById("hsTrack");
  Charts.init("paradigms");
  const mm = gsap.matchMedia();
  mm.add("(min-width: 900px)", () => {
    const dist = () => Math.max(0, track.scrollWidth - window.innerWidth + 80);
    gsap.to(track, {
      x: () => -dist(), ease: "none",
      scrollTrigger: { trigger: "#paradigms", start: "top top", end: () => "+=" + dist(), pin: true, scrub: 1, invalidateOnRefresh: true,
        onEnter: () => document.querySelectorAll(".pmetric span").forEach(count) }
    });
  });
  ScrollTrigger.create({ trigger: "#paradigms", start: "top 70%", onEnter: () => document.querySelectorAll(".pmetric span").forEach(count) });
  gsap.from(".pcard", { y: 80, opacity: 0, rotateX: -15, stagger: .12, duration: .9, ease: "power3.out", scrollTrigger: { trigger: "#paradigms", start: "top 70%" } });

  // reveals for headings and boxes
  gsap.utils.toArray("h2.sec, .chartbox, .stages > *, .crPanel, .splitStage, .eq, .tblwrap, .callout").forEach(el => {
    gsap.from(el, { y: 40, opacity: 0, duration: .8, ease: "power3.out", scrollTrigger: { trigger: el, start: "top 88%" } });
  });
  gsap.from(".stages .arrow", { scaleX: 0, transformOrigin: "left", stagger: .3, duration: .6, scrollTrigger: { trigger: ".stages", start: "top 80%" } });

  // lazy chart init (charts animate on first view)
  Charts.sections.filter(s => s !== "paradigms").forEach(id => ScrollTrigger.create({ trigger: "#" + id, start: "top 85%", once: true, onEnter: () => Charts.init(id) }));
  ScrollTrigger.create({ trigger: "#control", start: "top 90%", once: true, onEnter: () => Control.init() });

  // hash links: init charts for the destination before jumping
  document.querySelectorAll('a[href^="#"]').forEach(a => a.addEventListener("click", () => {
    const id = a.getAttribute("href").slice(1); if (Charts.sections.includes(id)) Charts.init(id); if (Team.sections.includes(id)) Team.init(id); if (id === "numbers") Dataset.init(); if (id === "control") Control.init && !Control.st.started && Control.init();
  }));
  window.addEventListener("load", () => ScrollTrigger.refresh());
})();
