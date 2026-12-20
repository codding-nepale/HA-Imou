/*
 * The Imou page: the peephole live, and (in the tabs to come) its clips and
 * its settings.
 *
 * The frame is Home Assistant's own. `hass-tabs-subpage` draws the bar, the
 * menu button, the narrow layout and the transitions, so they follow whatever
 * the next release does with them. Nothing here writes a colour: every shade
 * is a theme variable, which is what lets a custom theme, light or dark, apply
 * without this file knowing about it.
 *
 * To add a tab, add one entry to TABS. An entry is
 *     { id, labelKey, icon?, render(panel), update?(element, panel) }
 * `needs` lists the Home Assistant elements the tab builds with (say
 * ["ha-switch"]); the page waits for them before drawing the tab, so an
 * element that was never loaded is not silently dead.
 * `render` returns the tab's content once per camera; `update`, if present,
 * is called each time Home Assistant or the recorder has something new, and
 * is where a tab refreshes what it shows without rebuilding it.
 *
 * Plain JavaScript, served as it is. It needs nothing but what the Home
 * Assistant frontend already ships.
 */

(() => {
  "use strict";

  const DOMAIN = "imou_vd1_local";
  const BASE_PATH = "/imou_vd1_recordings";
  const REMEMBER = "imou_vd1_local.entry";
  const POLL_MS = 3000;
  // How long to wait for Home Assistant to define its lazily loaded elements
  // before drawing with what there is.
  const READY_MS = 5000;
  // What the frame itself builds with. A tab lists its own in `needs`.
  const FRAME_NEEDS = ["hass-tabs-subpage", "ha-card", "ha-alert", "ha-button", "ha-select"];
  const DEFAULT_CLIP_SECONDS = 30;
  // mdiVideo
  const ICON_VIDEO =
    "M17,10.5V7A1,1 0 0,0 16,6H4A1,1 0 0,0 3,7V17A1,1 0 0,0 4,18H16A1,1 0 0,0 17,17V13.5L21,17.5V6.5L17,10.5Z";

  /* -- words --------------------------------------------------------------
   *
   * Home Assistant offers a custom page no way to ship its own strings to the
   * browser (backend translations only cover the categories it knows), so the
   * page carries its own, keyed like any other and falling back to English for
   * a language not listed. Adding a language is adding an object here.
   */
  const WORDS = {
    en: {
      tab_live: "Live",
      camera: "Camera",
      no_entries: "No Imou camera is set up yet.",
      no_camera: "This entry has no camera entity.",
      loading: "Loading…",
      recording: "Recording",
      since: "Since {time}",
      idle: "Not recording",
      last_motion: "Last motion {time}",
      no_motion: "No motion seen since Home Assistant started",
      prepare: "Get ready",
      prepare_hint: "Wakes the peephole so the picture appears sooner.",
      record: "Record {seconds} s",
      stop: "Stop recording",
      error: "Something went wrong: {message}",
      last_error: "The last recording failed on {time}: {message}",
      unavailable: "Home Assistant did not load “{name}”, so this part cannot be shown. Reload the page or open a dashboard first.",
    },
    fr: {
      tab_live: "Direct",
      camera: "Caméra",
      no_entries: "Aucune caméra Imou n'est encore configurée.",
      no_camera: "Cette entrée n'a pas d'entité caméra.",
      loading: "Chargement…",
      recording: "Enregistrement en cours",
      since: "Depuis {time}",
      idle: "Pas d'enregistrement",
      last_motion: "Dernier mouvement {time}",
      no_motion: "Aucun mouvement vu depuis le démarrage de Home Assistant",
      prepare: "Préparer",
      prepare_hint: "Réveille le judas pour que l'image arrive plus vite.",
      record: "Enregistrer {seconds} s",
      stop: "Arrêter l'enregistrement",
      error: "Une erreur est survenue : {message}",
      last_error: "Le dernier enregistrement a échoué le {time} : {message}",
      unavailable: "Home Assistant n'a pas chargé « {name} » : cette partie ne peut pas être affichée. Rechargez la page ou ouvrez d'abord un tableau de bord.",
    },
  };

  /* -- tabs ---------------------------------------------------------------- */

  const liveTab = {
    id: "live",
    labelKey: "tab_live",
    icon: ICON_VIDEO,
    needs: ["ha-camera-stream"],

    render(panel) {
      const { h } = panel;
      const stream = panel.missing("ha-camera-stream")
        ? panel.unavailable("ha-camera-stream")
        : h("ha-camera-stream", { className: "stream" });
      stream.controls = true;
      stream.muted = true;

      // State first: what is happening, then since when, then what to do.
      const dot = h("span", { className: "dot" });
      const title = h("div", { className: "state-title" });
      const since = h("div", { className: "sub" });
      const motion = h("div", { className: "sub" });
      const alert = h("ha-alert", { hidden: true });
      alert.alertType = "error";

      const prepare = h("ha-button");
      prepare.setAttribute("appearance", "outlined");
      prepare.addEventListener("click", () => panel.callCamera("prepare"));
      const record = h("ha-button");
      record.addEventListener("click", () => {
        if (panel.status && panel.status.recording) {
          panel.callCamera("stop_record");
        } else {
          const seconds = panel.settings ? panel.settings.clip_seconds : DEFAULT_CLIP_SECONDS;
          panel.callCamera("record", { duration: seconds });
        }
      });
      const hint = h("div", { className: "hint" });

      const el = h(
        "div",
        { className: "tab" },
        h("ha-card", { className: "streamcard" }, stream),
        h(
          "ha-card",
          {},
          h("div", { className: "card-content" }, h("div", { className: "state-line" }, dot, title), since, motion, alert),
        ),
        h("div", { className: "actions" }, prepare, record),
        hint,
      );
      el._refs = { stream, dot, title, since, motion, alert, prepare, record, hint, camera: null };
      return el;
    },

    update(el, panel) {
      const r = el._refs;
      const { t, status, hass } = panel;
      const entity = panel.entry.camera;

      r.stream.hass = hass;
      // Hand the stream its entity once: re-handing it on every state change
      // would restart the picture.
      if (r.camera !== entity || !r.stream.stateObj) {
        r.camera = entity;
        r.stream.stateObj = hass.states[entity];
      }

      const recording = !!(status && status.recording);
      r.dot.classList.toggle("on", recording);
      r.title.textContent = !status ? t("loading") : recording ? t("recording") : t("idle");

      r.since.hidden = !recording;
      if (recording) r.since.textContent = t("since", { time: panel.when(status.since) });

      r.motion.hidden = !status;
      if (status) {
        r.motion.textContent = status.last_motion
          ? t("last_motion", { time: panel.when(status.last_motion) })
          : t("no_motion");
      }

      // A problem just met is now; the recorder's last error is only the
      // last one, and says when it was (it is cleared by the next good clip).
      let message = "";
      if (panel.problem) {
        message = t("error", { message: panel.problem });
      } else if (status && status.last_error) {
        message = status.last_error_at
          ? t("last_error", { time: panel.when(status.last_error_at), message: status.last_error })
          : t("error", { message: status.last_error });
      }
      r.alert.hidden = !message;
      r.alert.textContent = message;

      const seconds = panel.settings ? panel.settings.clip_seconds : DEFAULT_CLIP_SECONDS;
      r.prepare.textContent = t("prepare");
      r.record.textContent = recording ? t("stop") : t("record", { seconds });
      r.hint.textContent = t("prepare_hint");
    },
  };

  // The extension point: one entry per tab, in the order of the bar.
  const TABS = [liveTab];

  /* -- styles: theme variables only --------------------------------------- */

  const STYLE = `
    :host { display: block; }
    .body { display: flex; flex-direction: column; gap: 16px; padding: 16px;
      max-width: 720px; margin: 0 auto; box-sizing: border-box; }
    .tab { display: flex; flex-direction: column; gap: 16px; }
    .loading { margin: 0; padding: 16px; color: var(--secondary-text-color);
      font-size: var(--ha-font-size-m, 0.875rem); }
    .unavailable { margin: 0; color: var(--secondary-text-color); }
    .picker { display: block; width: 100%; }
    .streamcard { overflow: hidden; }
    .stream { display: block; width: 100%; }
    .card-content { display: flex; flex-direction: column; gap: 4px; }
    .state-line { display: flex; align-items: center; gap: 12px; }
    .state-title { font-size: var(--ha-font-size-l, 1.125rem);
      font-weight: var(--ha-font-weight-medium, 500);
      color: var(--primary-text-color); }
    .dot { flex: none; width: 12px; height: 12px; border-radius: 50%;
      background: var(--disabled-color); }
    .dot.on { background: var(--error-color); }
    .sub { color: var(--secondary-text-color); font-size: var(--ha-font-size-m, 0.875rem); }
    .sub[hidden], ha-alert[hidden] { display: none; }
    ha-alert { display: block; margin-top: 8px; }
    .actions { display: flex; flex-wrap: wrap; gap: 12px; }
    .actions ha-button { flex: 1 1 12em; --ha-button-height: 48px; }
    .hint { color: var(--secondary-text-color); font-size: var(--ha-font-size-s, 0.75rem); }
  `;

  /* -- the element --------------------------------------------------------- */

  class ImouVd1Panel extends HTMLElement {
    constructor() {
      super();
      this._hass = null;
      this._narrow = false;
      this._route = null;
      this._settled = new Set();
      this._waiting = false;
      this.panel = null;
      this.entries = null;
      this.entry = null;
      this.status = null;
      this.settings = null;
      this.problem = null;
      this._shown = null;
      this._timer = null;
      this._ticket = 0;
      this.attachShadow({ mode: "open" });
      // Handed to the tabs as plain functions.
      this.h = this.h.bind(this);
      this.t = this.t.bind(this);
      this.when = this.when.bind(this);
    }

    // Home Assistant sets hass on every state change, the rest when they move.
    set hass(value) {
      const first = !this._hass;
      this._hass = value;
      if (first) this._load();
      else this._draw();
    }
    get hass() {
      return this._hass;
    }

    // Home Assistant sets these when the window or the address changes, with
    // no state event to go with them: they must redraw by themselves.
    set route(value) {
      this._route = value;
      this._draw();
    }
    get route() {
      return this._route;
    }

    set narrow(value) {
      if (value === this._narrow) return;
      this._narrow = value;
      this._draw();
    }
    get narrow() {
      return this._narrow;
    }

    // True when Home Assistant never defined the element, even after waiting.
    missing(name) {
      return !customElements.get(name);
    }

    // What stands where an element could not be loaded: said, not left empty.
    // Plain text when ha-alert is itself missing.
    unavailable(name) {
      const plain = this.missing("ha-alert");
      const note = this.h(plain ? "p" : "ha-alert", { className: "unavailable" });
      if (!plain) note.alertType = "warning";
      note.textContent = this.t("unavailable", { name });
      return note;
    }

    // For the tabs that only an administrator may use.
    get isAdmin() {
      return !!(this._hass && this._hass.user && this._hass.user.is_admin);
    }

    // A tab that saved the settings hands the answer back, to be shown at once.
    setSettings(settings) {
      this.settings = settings;
      this._draw();
    }

    connectedCallback() {
      this._timer = window.setInterval(() => {
        if (!document.hidden) this._refresh();
      }, POLL_MS);
      if (this._hass && !this.entries) this._load();
    }

    disconnectedCallback() {
      window.clearInterval(this._timer);
      this._timer = null;
    }

    /* -- small helpers -- */

    // Build an element; whatever goes in as a child goes in as text or a node,
    // never as markup.
    h(tag, props = {}, ...children) {
      const node = document.createElement(tag);
      Object.assign(node, props);
      for (const child of children) node.append(child);
      return node;
    }

    t(key, vars = {}) {
      const hass = this._hass;
      const language = (hass && ((hass.locale && hass.locale.language) || hass.language)) || "en";
      const table = WORDS[language] || WORDS[language.split("-")[0]] || WORDS.en;
      const text = table[key] || WORDS.en[key] || key;
      return text.replace(/\{(\w+)\}/g, (_, name) => (name in vars ? vars[name] : ""));
    }

    // A moment, in the user's language, 12/24h choice and time zone.
    when(iso) {
      const hass = this._hass;
      const locale = hass.locale || {};
      const options = { dateStyle: "medium", timeStyle: "medium" };
      if (locale.time_format === "12") options.hour12 = true;
      else if (locale.time_format === "24") options.hour12 = false;
      if (locale.time_zone === "server" && hass.config) options.timeZone = hass.config.time_zone;
      try {
        return new Intl.DateTimeFormat(locale.language || hass.language, options).format(new Date(iso));
      } catch (err) {
        return String(iso);
      }
    }

    /* -- talking to the integration -- */

    async _load() {
      try {
        this.entries = await this._hass.callWS({ type: `${DOMAIN}/entries` });
      } catch (err) {
        this.entries = [];
        this.problem = (err && err.message) || String(err);
      }
      let remembered = null;
      try {
        remembered = window.localStorage.getItem(REMEMBER);
      } catch (err) {
        /* no storage: the choice is simply not remembered */
      }
      const chosen = this.entries.find((e) => e.entry_id === remembered) || this.entries[0];
      this._select(chosen ? chosen.entry_id : null);
      this._draw();
    }

    _select(entryId) {
      this.entry = (this.entries || []).find((e) => e.entry_id === entryId) || null;
      this.status = null;
      this.settings = null;
      this.problem = null;
      if (!this.entry) return;
      try {
        window.localStorage.setItem(REMEMBER, this.entry.entry_id);
      } catch (err) {
        /* see above */
      }
      this._refresh();
    }

    async _refresh() {
      const entry = this.entry;
      if (!entry || !this._hass) return;
      const ticket = ++this._ticket;
      const id = entry.entry_id;
      try {
        const status = await this._hass.callWS({ type: `${DOMAIN}/status`, entry_id: id });
        const settings =
          this.settings || (await this._hass.callWS({ type: `${DOMAIN}/settings/get`, entry_id: id }));
        // Another camera was chosen, or a newer answer is already in.
        if (entry !== this.entry || ticket !== this._ticket) return;
        this.status = status;
        this.settings = settings;
        this.problem = null;
      } catch (err) {
        if (entry !== this.entry) return;
        this.problem = (err && err.message) || String(err);
      }
      this._draw();
    }

    callCamera(service, data = {}) {
      const camera = this.entry && this.entry.camera;
      if (!camera) return;
      this.problem = null;
      // `record` answers only once the clip is done: do not wait, the poll tells.
      this._hass.callService(DOMAIN, service, data, { entity_id: camera }).catch((err) => {
        this.problem = (err && err.message) || String(err);
        this._draw();
      });
      window.setTimeout(() => this._refresh(), 1000);
    }

    /* -- drawing -- */

    _currentTab() {
      const path = (this.route && this.route.path) || "";
      return TABS.find((tab) => path === `/${tab.id}` || path.startsWith(`/${tab.id}/`)) || TABS[0];
    }

    _build() {
      const style = document.createElement("style");
      style.textContent = STYLE;
      // Home Assistant's own frame: bar, menu button, narrow layout.
      const frame = document.createElement("hass-tabs-subpage");
      this._body = this.h("div", { className: "body" });
      frame.append(this._body);
      this.shadowRoot.replaceChildren(style, frame);
      this._frame = frame;
    }

    // Ask Home Assistant to load its elements, then wait (not for ever) until
    // they are defined: waiting alone loads nothing, and a cold load of this
    // address may not have pulled them in. loadCardHelpers is the hook Home
    // Assistant gives custom cards for exactly that.
    _whenReady(needs) {
      if (this._waiting) return;
      this._waiting = true;
      if (!this._frame) {
        // Plain text, which needs no element: never a blank page.
        const style = document.createElement("style");
        style.textContent = STYLE;
        const note = document.createElement("p");
        note.className = "loading";
        note.textContent = this.t("loading");
        this.shadowRoot.replaceChildren(style, note);
      }
      this._force(needs);
      let timer;
      const late = new Promise((resolve) => {
        timer = window.setTimeout(resolve, READY_MS);
      });
      const defined = Promise.all(needs.map((name) => customElements.whenDefined(name)));
      Promise.race([defined, late]).then(() => {
        window.clearTimeout(timer);
        for (const name of needs) this._settled.add(name);
        this._waiting = false;
        this._draw();
      });
    }

    // loadCardHelpers() alone only loads the helpers. Building a throwaway card
    // whose code imports the element is what makes Home Assistant fetch it.
    // Never attached, and never allowed to break the page.
    async _force(needs) {
      try {
        if (!window.loadCardHelpers || !needs.includes("ha-camera-stream")) return;
        if (customElements.get("ha-camera-stream")) return;
        const helpers = await window.loadCardHelpers();
        const states = (this._hass && this._hass.states) || {};
        const entity =
          (this.entry && this.entry.camera) || Object.keys(states).find((id) => id.startsWith("camera."));
        if (!entity) return;
        await helpers.createCardElement({ type: "picture-entity", entity });
      } catch (err) {
        /* the wait has its own limit, and the page says what is missing */
      }
    }

    _draw() {
      if (!this._hass) return;
      const needs = [...FRAME_NEEDS, ...(this._currentTab().needs || [])];
      if (needs.some((name) => !this._settled.has(name))) {
        this._whenReady(needs);
        return;
      }
      if (!this._frame) this._build();
      const tab = this._currentTab();
      const frame = this._frame;

      frame.hass = this._hass;
      frame.narrow = this.narrow;
      frame.mainPage = true;
      // The bar highlights from the route; say which tab is current even when
      // the address names none yet.
      frame.route = { prefix: BASE_PATH, path: `/${tab.id}` };
      frame.tabs = TABS.map((each) => ({
        path: `${BASE_PATH}/${each.id}`,
        name: this.t(each.labelKey),
        iconPath: each.icon,
      }));

      const body = this._body;
      const note = !this.entries
        ? ["info", "loading"]
        : !this.entry
          ? ["info", "no_entries"]
          : !this.entry.camera
            ? ["warning", "no_camera"]
            : null;
      if (note) {
        const alert = this.h("ha-alert");
        alert.alertType = note[0];
        alert.textContent = this.t(note[1]);
        body.replaceChildren(alert);
        this._shown = null;
        return;
      }

      const stale = !this._shown || this._shown.tab !== tab.id || this._shown.entry !== this.entry.entry_id;
      if (stale) {
        const content = tab.render(this);
        body.replaceChildren(...(this.entries.length > 1 ? [this._picker(), content] : [content]));
        this._shown = { tab: tab.id, entry: this.entry.entry_id, content };
      }
      if (tab.update) tab.update(this._shown.content, this);
    }

    // One picker for every tab: whichever is open follows the camera.
    _picker() {
      const picker = this.h("ha-select", { className: "picker" });
      picker.label = this.t("camera");
      picker.fixedMenuPosition = true;
      const choices = this.entries.map((e) => ({ value: e.entry_id, label: e.title }));
      // Newer frontends take the choices as data, older ones as list items.
      const select = customElements.get("ha-select");
      if (select && select.elementProperties && select.elementProperties.has("options")) {
        picker.options = choices;
      } else {
        for (const choice of choices) {
          const item = this.h("ha-list-item", {}, choice.label);
          item.setAttribute("value", choice.value);
          picker.append(item);
        }
      }
      picker.value = this.entry.entry_id;
      picker.addEventListener("selected", (ev) => {
        ev.stopPropagation();
        const value = (ev.detail && ev.detail.value) || ev.target.value;
        if (value && value !== this.entry.entry_id) {
          this._select(value);
          this._draw();
        }
      });
      // The menu's own "closed" must not be taken for something around it closing.
      picker.addEventListener("closed", (ev) => ev.stopPropagation());
      return picker;
    }
  }

  ImouVd1Panel.TABS = TABS;

  if (!customElements.get("imou-vd1-panel")) {
    customElements.define("imou-vd1-panel", ImouVd1Panel);
  }
})();
