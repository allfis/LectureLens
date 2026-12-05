/* Shared helpers for the Teacher / Admin panel pages. */
(function () {
  // Same theme key the student dashboard uses, so the choice carries across pages.
  const get = () => { try { return localStorage.ll_theme || "light"; } catch (e) { return "light"; } };
  document.documentElement.dataset.theme = get();

  window.UI = {
    $: (id) => document.getElementById(id),
    el(tag, text, cls) {
      const x = document.createElement(tag);
      if (text !== undefined) x.textContent = text;
      if (cls) x.className = cls;
      return x;
    },
    icon(name) { const i = document.createElement("i"); i.className = "fa-solid fa-" + name; return i; },
    initials(name) {
      return (name || "?").trim().split(/\s+/).slice(0, 2).map((w) => w[0]).join("").toUpperCase() || "?";
    },
    toast(msg, bad) {
      let box = document.getElementById("toasts");
      if (!box) { box = document.createElement("div"); box.id = "toasts"; document.body.appendChild(box); }
      const t = document.createElement("div");
      t.className = "toast" + (bad ? " err" : "");
      t.append(UI.icon(bad ? "circle-exclamation" : "circle-check"), document.createTextNode(msg));
      box.appendChild(t);
      setTimeout(() => t.remove(), 3200);
    },
    // Fill the sidebar footer + wire theme toggle / hamburger / close-on-nav.
    init(me) {
      const set = (id, v) => { const n = document.getElementById(id); if (n) n.textContent = v; };
      set("uAva", UI.initials(me.name)); set("uName", me.name); set("uMail", me.email);
      const side = document.getElementById("sidebar");
      const hamb = document.getElementById("hamb");
      if (hamb) hamb.onclick = () => side.classList.toggle("open");
      const tb = document.getElementById("themeBtn");
      const paint = () => { if (tb) tb.firstElementChild.className = "fa-solid fa-" + (get() === "dark" ? "sun" : "moon"); };
      if (tb) tb.onclick = () => {
        const next = get() === "dark" ? "light" : "dark";
        try { localStorage.ll_theme = next; } catch (e) {}
        document.documentElement.dataset.theme = next; paint();
      };
      paint();
    },
  };
})();
