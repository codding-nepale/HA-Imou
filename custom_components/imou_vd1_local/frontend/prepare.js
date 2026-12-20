/*
 * Warm the peephole up a moment before it is asked for.
 *
 * Measured on this installation: twelve and a half seconds between the click
 * and the first picture, of which ten are the hardware -- five and a half to
 * wake the radio, four more waiting for the keyframe the peephole emits every
 * four seconds. No setting removes those. The only way a click can be
 * instant is for the peephole to be already up when it arrives.
 *
 * So this watches for the moment just before: the pointer coming to rest on
 * the camera's own card, or a finger landing on it. Either one asks the
 * camera to get ready, which brings the whole chain up and holds it for half
 * a minute. Nothing else changes -- whatever the card was configured to do on
 * a tap still happens, navigation included -- and if nobody comes to watch,
 * the peephole goes back to sleep on its own.
 *
 * There is nothing to configure and no second entity to place: the camera
 * publishes a flag in its attributes, and that is what is looked for.
 */

(() => {
  "use strict";

  const FLAG = "prepares_the_live_view";
  const WARMING = "warming_up";
  const DOMAIN = "imou_vd1_local";
  const ACTION = "prepare";
  // Pressing again while the stream is already coming up achieves nothing, so
  // one press per warm-up period is enough. Slightly under the thirty seconds
  // the integration holds it for, so a pointer that lingers keeps it alive.
  const QUIET_PERIOD = 25000;

  const lastPressed = new Map();

  /* A running tally, and a word in the console when something happens.
   *
   * Whether a pointer resting on a card reached the peephole is otherwise
   * invisible from both ends: nothing is drawn, and a warm-up already under
   * way looks exactly like one that never started. So keep count, and say so
   * out loud when an ask actually goes out. Read it with `window.imouVd1`
   * in the browser console.
   */
  const tally = {
    loaded: new Date().toISOString(),
    pointerEvents: 0,
    // Counted apart, because which kind arrives says what kind of screen
    // this is: a touch screen has no hovering to speak of and will only
    // ever show pointerdown.
    byKind: {},
    matched: 0,
    asked: 0,
    heldBack: 0,
    alreadyComing: 0,
    failed: 0,
    lastEntity: null,
    // Every entity the last pointer event passed over, which is the one
    // thing that says whether the card is even being seen.
    lastSeen: [],
    lastError: null,
  };
  try {
    window.imouVd1 = tally;
  } catch (err) {
    /* a sandboxed frame: the counters are a convenience, not the point */
  }

  const say = (level, ...parts) => {
    try {
      (console[level] || console.log)("[imou-vd1]", ...parts);
    } catch (err) {
      /* no console to speak to */
    }
  };

  let cachedRoot = null;

  const hass = () => {
    if (!cachedRoot || !cachedRoot.isConnected) {
      cachedRoot = document.querySelector("home-assistant");
    }
    return cachedRoot && cachedRoot.hass ? cachedRoot.hass : null;
  };

  /* The entity an element stands for, wherever in the interface it is.
   *
   * There is no one place to read it: a card built into Home Assistant
   * hands out the state object it renders, a hand-rolled one keeps its
   * configuration under one of two names, and the rows on the device and
   * entity pages carry either a registry entry or the id on its own. So
   * read all of them, and the pointer works the same on a dashboard, on a
   * device page, and in a list of entities.
   */
  const entityOf = (element) => {
    if (!element || typeof element !== "object") return null;

    const stateObj = element.stateObj;
    if (stateObj && typeof stateObj.entity_id === "string") {
      return stateObj.entity_id;
    }
    for (const key of ["config", "_config"]) {
      const config = element[key];
      if (config && typeof config.entity === "string") return config.entity;
    }
    for (const key of ["entityId", "entity"]) {
      if (typeof element[key] === "string" && element[key].includes(".")) {
        return element[key];
      }
    }
    for (const key of ["entry", "_entry"]) {
      const entry = element[key];
      if (entry && typeof entry.entity_id === "string") return entry.entity_id;
    }
    return null;
  };

  /* Ask the peephole to get ready.
   *
   * Still asked when it is already live, on purpose. The ask costs nothing
   * at the far end -- the cloud is only called when the port is shut, and
   * the log says so: "already awake: no wake-up call spent" -- and what it
   * does is push out the moment the stream is allowed to let go. Skipping
   * it there is exactly the bug that made preparing worse than not: the ask
   * found it live, held nothing, the cool-down ran out two seconds later,
   * and the click that followed paid the full cold start.
   */
  const press = (entityId) => {
    const connection = hass();
    if (!connection) return;

    const now = Date.now();
    const last = lastPressed.get(entityId) || 0;
    if (now - last < QUIET_PERIOD) {
      tally.heldBack += 1;
      return;
    }
    lastPressed.set(entityId, now);
    tally.asked += 1;
    tally.lastEntity = entityId;
    say("info", "pointer on", entityId, "- asking it to get ready");

    // A failure here is not worth a word in the console: a read-only user is
    // simply not allowed to ask, and the view still works, it just waits.
    Promise.resolve(
      connection.callService(DOMAIN, ACTION, {}, { entity_id: entityId })
    ).catch((err) => {
      lastPressed.delete(entityId);
      tally.failed += 1;
      tally.lastError = String((err && err.message) || err);
      say("warn", "the ask was refused:", tally.lastError);
    });
  };

  let lastMatchSaid = 0;

  const onPointer = (event) => {
    const connection = hass();
    if (!connection || !connection.states) return;

    tally.byKind[event.type] = (tally.byKind[event.type] || 0) + 1;

    // Read the element's entity first and look that one up, rather than
    // sweeping every state in the house: this runs on each pass of the
    // pointer from one element to the next, hundreds of times a minute.
    // composedPath() reaches inside the shadow roots every Home Assistant
    // card is built from; the event target alone is usually a bare <div>.
    tally.pointerEvents += 1;
    const path = typeof event.composedPath === "function" ? event.composedPath() : [];
    const seen = [];
    for (const element of path) {
      const entityId = entityOf(element);
      if (!entityId) continue;
      seen.push(entityId);
      const state = connection.states[entityId];
      if (state && state.attributes && state.attributes[FLAG] === true) {
        tally.matched += 1;
        tally.lastSeen = seen;
        // Already on its way up: asking again adds nothing it is not
        // already doing, so spend nothing. (Already *live* is a different
        // matter -- see press().)
        if (state.attributes[WARMING] === true) {
          tally.alreadyComing += 1;
          return;
        }
        const now = Date.now();
        if (now - lastMatchSaid > 2000) {
          lastMatchSaid = now;
          say("info", event.type, "over", entityId);
        }
        press(entityId);
        return;
      }
    }
    if (seen.length) tally.lastSeen = seen;
  };

  // mouseover for a pointer that comes to rest on it, pointerdown for the
  // finger that cannot hover. Both listen on the way down and never stop the
  // event, so the card's own action is untouched.
  const options = { capture: true, passive: true };
  // mouseover for a pointer arriving on it, pointerover for the pens and
  // trackpads that speak only the newer language, mousemove for the pointer
  // that is already resting there when the page settles under it, and
  // pointerdown for the finger that cannot hover at all. All four listen on
  // the way down and never stop the event, so whatever the card does on a
  // tap still happens.
  let lastMove = 0;
  const onMove = (event) => {
    const now = Date.now();
    // A mouse reports its position hundreds of times a second and the work
    // below is wasted on all but a few of them.
    if (now - lastMove < 150) return;
    lastMove = now;
    onPointer(event);
  };
  document.addEventListener("mouseover", onPointer, options);
  document.addEventListener("pointerover", onPointer, options);
  document.addEventListener("mousemove", onMove, options);
  document.addEventListener("pointerdown", onPointer, options);
  say("info", "watching for a pointer resting on a peephole card");
})();

/*
 * The waiting, told as it happens.
 *
 * Hovering buys about twelve seconds; a click that comes sooner than that
 * lands on a view with nothing to show yet. Home Assistant puts the camera's
 * still picture there while it waits, and that picture already carries the
 * figure -- but a picture is fetched once and then sits there, so what you
 * watch is a frozen number over a frozen frame.
 *
 * The figures also travel the connection the interface already holds open,
 * published by the camera while it comes up. So draw them: a ring that turns
 * by itself, a bar that slides, and a number that counts. Laid over the
 * player, never inside its layout, and gone the moment there is video.
 */
(() => {
  "use strict";

  const FLAG = "prepares_the_live_view";
  const WARMING = "warming_up";
  const PERCENT = "warm_up_percent";
  const PHASE = "warm_up_phase";
  const ORANGE = "#e89313";
  const MARK = "vd1-warming";

  let cachedRoot = null;
  const hass = () => {
    if (!cachedRoot || !cachedRoot.isConnected) {
      cachedRoot = document.querySelector("home-assistant");
    }
    return cachedRoot && cachedRoot.hass ? cachedRoot.hass : null;
  };

  /* This camera's player, wherever the dialog has put it.
   *
   * Breadth-first through the shadow roots, bounded: the tag name is stable
   * across versions, the path through the dialog to it is not. The entity
   * is checked as well, because a dashboard may be showing some other
   * camera live at the same moment and that one is not ours to draw on.
   */
  const findPlayer = (entityId) => {
    const root = document.querySelector("home-assistant");
    if (!root || !root.shadowRoot) return null;
    const queue = [root.shadowRoot];
    let seen = 0;
    while (queue.length && seen < 400) {
      const node = queue.shift();
      seen += 1;
      const players = node.querySelectorAll
        ? node.querySelectorAll("ha-camera-stream")
        : [];
      for (const player of players) {
        const shown = player.stateObj && player.stateObj.entity_id;
        if (shown === entityId) return player;
      }
      const kids = node.querySelectorAll ? node.querySelectorAll("*") : [];
      for (const el of kids) if (el.shadowRoot) queue.push(el.shadowRoot);
    }
    return null;
  };

  const styleFor = (root) => {
    if (root.querySelector(`style[data-${MARK}]`)) return;
    const style = document.createElement("style");
    style.setAttribute(`data-${MARK}`, "");
    style.textContent = `
      /* The picture underneath is the camera's own still, and Home
         Assistant paints the very same figures into it -- frozen, since a
         picture is fetched once. Frosting it dissolves that copy into the
         backdrop and leaves one reading of the number, the live one, while
         keeping the last frame behind it. */
      .${MARK} { position: fixed; display: flex; flex-direction: column;
        align-items: center; justify-content: center; gap: 4%;
        background: rgba(0, 0, 0, .35); color: #fff; z-index: 9;
        pointer-events: none; font-family: inherit;
        backdrop-filter: blur(16px) brightness(.75);
        -webkit-backdrop-filter: blur(16px) brightness(.75); }
      /* Without frosting there is no dissolving it, so cover it instead. */
      @supports not ((backdrop-filter: blur(1px)) or
                     (-webkit-backdrop-filter: blur(1px))) {
        .${MARK} { background: #121212; }
      }
      .${MARK} .ring { width: 22%; aspect-ratio: 1; border-radius: 50%;
        border: .35vmin solid rgba(255, 255, 255, .18);
        border-top-color: ${ORANGE}; animation: ${MARK}-spin 2s linear infinite; }
      .${MARK} .count { position: absolute; font-size: 7vmin; font-weight: 600;
        text-shadow: 0 1px 6px rgba(0, 0, 0, .6); }
      .${MARK} .what { font-size: 2.2vmin; opacity: .85; text-align: center;
        max-width: 80%; }
      .${MARK} .bar { width: 50%; height: 1.1vmin; border-radius: 999px;
        background: rgba(255, 255, 255, .22); overflow: hidden; }
      .${MARK} .bar > i { display: block; height: 100%; width: 0;
        border-radius: 999px; background: ${ORANGE};
        transition: width .45s ease-out; }
      @keyframes ${MARK}-spin { to { transform: rotate(360deg); } }
    `;
    root.appendChild(style);
  };

  const build = (root) => {
    styleFor(root);
    const box = document.createElement("div");
    box.className = MARK;
    const ring = document.createElement("div");
    ring.className = "ring";
    const count = document.createElement("div");
    count.className = "count";
    const what = document.createElement("div");
    what.className = "what";
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("i");
    bar.appendChild(fill);
    box.append(ring, count, what, bar);
    root.appendChild(box);
    return { box, count, what, fill };
  };

  // One watcher per camera: opening the view again must not leave two
  // loops drawing over each other.
  const watched = new Set();

  const watch = (entityId) => {
    if (watched.has(entityId)) return;
    watched.add(entityId);
    let parts = null;
    let player = null;
    let frames = 0;

    const drop = () => {
      if (parts) parts.box.remove();
      parts = null;
    };

    const step = () => {
      frames += 1;
      const connection = hass();
      const state = connection && connection.states[entityId];
      const attributes = (state && state.attributes) || {};

      if (!player || !player.isConnected) {
        drop();
        player = findPlayer(entityId);
        if (!player) {
          // The dialog takes a moment to build; after a few seconds with no
          // player there is nothing to draw on, so let go.
          if (frames > 50) {
            watched.delete(entityId);
            return;
          }
          setTimeout(step, 100);
          return;
        }
      }

      if (attributes[WARMING] !== true) {
        drop();
        // Keep an eye out all the same: a stream can fall back to waking on
        // a reconnect while the view is still open. Slowly, though.
        setTimeout(step, 500);
        return;
      }

      const root = player.getRootNode();
      if (!parts || !parts.box.isConnected) parts = build(root);

      const rect = player.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        parts.box.style.left = `${rect.left}px`;
        parts.box.style.top = `${rect.top}px`;
        parts.box.style.width = `${rect.width}px`;
        parts.box.style.height = `${rect.height}px`;
      }
      const percent = Number(attributes[PERCENT]) || 0;
      parts.count.textContent = `${percent}%`;
      parts.what.textContent = String(attributes[PHASE] || "");
      parts.fill.style.width = `${Math.max(0, Math.min(100, percent))}%`;

      // Ten times a second: finer than the figures change, and the ring
      // turns in CSS while the bar slides on a transition, so what is drawn
      // is smooth without a frame being spent on it.
      setTimeout(step, 100);
    };

    step();
  };

  window.addEventListener(
    "hass-more-info",
    (event) => {
      const entityId = event.detail && event.detail.entityId;
      if (!entityId) return;
      const connection = hass();
      const state = connection && connection.states[entityId];
      if (state && state.attributes && state.attributes[FLAG] === true) {
        watch(entityId);
      }
    },
    true
  );
})();

/*
 * The same thing, for a screen that cannot hover.
 *
 * A finger landing on a card is already caught above, but on a touch screen
 * that lands at the same instant as the tap which opens the view, so it buys
 * nothing. What a pointer coming to rest really says is "someone is looking
 * at this", and the touch equivalent of that is the card arriving on screen:
 * a dashboard scrolled to it, or opened on it.
 *
 * So the warm-up starts then -- once per arrival, never again while it sits
 * there, so a screen left on that view does not hold the peephole awake. It
 * is held ready for the usual half minute and goes back to sleep by itself.
 */
(() => {
  "use strict";

  const FLAG = "prepares_the_live_view";
  const DOMAIN = "imou_vd1_local";
  const ACTION = "prepare";
  // Only where there is no hovering to catch. A mouse has already done this
  // by the time the card is on screen, and would ask twice.
  const touchOnly = !window.matchMedia("(hover: hover)").matches;

  let cachedRoot = null;
  const hass = () => {
    if (!cachedRoot || !cachedRoot.isConnected) {
      cachedRoot = document.querySelector("home-assistant");
    }
    return cachedRoot && cachedRoot.hass ? cachedRoot.hass : null;
  };

  const entityOf = (element) => {
    if (!element || typeof element !== "object") return null;
    const stateObj = element.stateObj;
    if (stateObj && typeof stateObj.entity_id === "string") {
      return stateObj.entity_id;
    }
    for (const key of ["config", "_config"]) {
      const config = element[key];
      if (config && typeof config.entity === "string") return config.entity;
    }
    return null;
  };

  const watching = new WeakSet();
  const lastAsked = new Map();

  const ask = (entityId) => {
    const connection = hass();
    if (!connection) return;
    const now = Date.now();
    if (now - (lastAsked.get(entityId) || 0) < 25000) return;
    lastAsked.set(entityId, now);
    try {
      console.info("[imou-vd1] card on screen:", entityId, "- asking it to get ready");
    } catch (err) {
      /* no console to speak to */
    }
    Promise.resolve(
      connection.callService(DOMAIN, ACTION, {}, { entity_id: entityId })
    ).catch(() => lastAsked.delete(entityId));
  };

  const seeing = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const entityId = entityOf(entry.target);
        const connection = hass();
        const state = entityId && connection && connection.states[entityId];
        if (state && state.attributes && state.attributes[FLAG] === true) {
          ask(entityId);
        }
      }
    },
    // A third of the card has to be there: a sliver passing by as the page
    // settles is not someone looking at it.
    { threshold: 0.33 }
  );

  /* Cards come and go as views are switched, so look again now and then.
   * Cheap: a shallow walk, and each card is only ever watched once.
   */
  const sweep = () => {
    const connection = hass();
    if (!connection || !connection.states) return;
    const root = document.querySelector("home-assistant");
    if (!root || !root.shadowRoot) return;

    const queue = [root.shadowRoot];
    let seen = 0;
    while (queue.length && seen < 300) {
      const node = queue.shift();
      seen += 1;
      const kids = node.querySelectorAll ? node.querySelectorAll("*") : [];
      for (const el of kids) {
        const entityId = entityOf(el);
        if (entityId && !watching.has(el)) {
          const state = connection.states[entityId];
          if (state && state.attributes && state.attributes[FLAG] === true) {
            watching.add(el);
            seeing.observe(el);
          }
        }
        if (el.shadowRoot) queue.push(el.shadowRoot);
      }
    }
  };

  if (touchOnly) {
    setInterval(sweep, 3000);
    sweep();
  }
})();
