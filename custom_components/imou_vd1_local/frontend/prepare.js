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
  const DOMAIN = "imou_vd1_local";
  const ACTION = "prepare";
  // Pressing again while the stream is already coming up achieves nothing, so
  // one press per warm-up period is enough. Slightly under the thirty seconds
  // the integration holds it for, so a pointer that lingers keeps it alive.
  const QUIET_PERIOD = 25000;

  const lastPressed = new Map();

  let cachedRoot = null;

  const hass = () => {
    if (!cachedRoot || !cachedRoot.isConnected) {
      cachedRoot = document.querySelector("home-assistant");
    }
    return cachedRoot && cachedRoot.hass ? cachedRoot.hass : null;
  };

  /* The entity a dashboard element stands for, whichever card drew it.
   *
   * Cards differ in where they keep it: the built-in ones expose the state
   * object they render, hand-rolled ones keep their configuration under one
   * of two names. Reading all three covers the tile, button and picture
   * cards as well as the custom button people build their dashboards with.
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
    return null;
  };

  const press = (entityId) => {
    const connection = hass();
    if (!connection) return;

    const now = Date.now();
    const last = lastPressed.get(entityId) || 0;
    if (now - last < QUIET_PERIOD) return;
    lastPressed.set(entityId, now);

    // A failure here is not worth a word in the console: a read-only user is
    // simply not allowed to ask, and the view still works, it just waits.
    Promise.resolve(
      connection.callService(DOMAIN, ACTION, {}, { entity_id: entityId })
    ).catch(() => {
      lastPressed.delete(entityId);
    });
  };

  const onPointer = (event) => {
    const connection = hass();
    if (!connection || !connection.states) return;

    // Read the element's entity first and look that one up, rather than
    // sweeping every state in the house: this runs on each pass of the
    // pointer from one element to the next, hundreds of times a minute.
    // composedPath() reaches inside the shadow roots every Home Assistant
    // card is built from; the event target alone is usually a bare <div>.
    const path = typeof event.composedPath === "function" ? event.composedPath() : [];
    for (const element of path) {
      const entityId = entityOf(element);
      if (!entityId) continue;
      const state = connection.states[entityId];
      if (state && state.attributes && state.attributes[FLAG] === true) {
        press(entityId);
        return;
      }
    }
  };

  // mouseover for a pointer that comes to rest on it, pointerdown for the
  // finger that cannot hover. Both listen on the way down and never stop the
  // event, so the card's own action is untouched.
  const options = { capture: true, passive: true };
  document.addEventListener("mouseover", onPointer, options);
  document.addEventListener("pointerdown", onPointer, options);
})();
