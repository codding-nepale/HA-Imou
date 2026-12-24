/*
 * The Imou page: the peephole live, its clips, and its settings.
 *
 * The frame is Home Assistant's own whenever Home Assistant has it:
 * `hass-tabs-subpage` draws the bar, the menu button, the narrow layout and
 * the transitions, so they follow whatever the next release does with them.
 * But a cold load straight from the sidebar does not define that element --
 * nothing on the way to a custom panel imports it -- so the page draws its
 * own bar out of what such a load does reach, and hands over to the real
 * frame the moment the element turns up. The page is never held up for an
 * element Home Assistant has no reason to load; see LOADERS and LATE below.
 * Nothing here writes a colour: every shade is a theme variable, which is
 * what lets a custom theme, light or dark, apply without this file knowing
 * about it.
 *
 * To add a tab, add one entry to TABS. An entry is
 *     { id, labelKey, icon?, needs?, admin?, clips?, needsCamera?,
 *       render(panel), update?(element, panel), teardown?(element, panel) }
 * `icon` is a raw SVG path string -- what the bar takes as `iconPath`, never
 * an "mdi:" name.
 * `needs` lists the Home Assistant elements the tab builds with (say
 * ["ha-form"]); the page waits for them before drawing the tab, so an element
 * that was never loaded is not silently dead. Waiting is only worth anything
 * for an element some LOADERS entry can actually fetch: for the rest, leave
 * `needs` alone and draw around them with missing() and unavailable().
 * `render` returns the tab's content once per camera; `update`, if present,
 * is called each time Home Assistant or the recorder has something new, and
 * is where a tab refreshes what it shows without rebuilding it; `teardown`,
 * if present, is called as the tab leaves the screen, and is where whatever
 * it left running is stopped.
 * `admin` keeps the tab out of the bar for everybody else, and out of reach
 * even when the address names it. `clips` says the tab lives off the clip
 * list, which is then kept up to date for it. `needsCamera` says the tab is
 * nothing without a camera entity, and is told so in its own place rather
 * than taking the whole page down with it.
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
  // Listing the clips walks the folder on the box, so it is asked for far
  // less often than the state -- and at once after something was kept,
  // deleted or recorded.
  const CLIPS_MS = 12000;
  // How long to wait for Home Assistant to define its lazily loaded elements
  // before drawing with what there is.
  const READY_MS = 5000;
  // The settings are a small stored dict, and a second admin or a second
  // browser tab may have changed them: re-read now and then, not on every poll.
  const SETTINGS_MS = 30000;
  // What the frame itself builds with -- and nothing else: waiting for an
  // element no loader can fetch is five seconds of "Loading…" bought for
  // nothing. A tab lists its own in `needs`.
  const FRAME_NEEDS = ["ha-card", "ha-alert", "ha-button"];
  // Never waited for, because Home Assistant does not load them on the way to
  // a custom panel: the page draws without them, says so where it shows, and
  // takes the real thing the moment Home Assistant defines it for a page of
  // its own. `redo` says how much that costs: the frame is the page's whole
  // shape, so it is built again; the picker is one control, so only that
  // control is replaced -- a half-filled settings form has nothing to do with
  // the camera picker and must not be thrown away for it.
  // `ha-dialog` is left out on purpose: it is looked at when a clip is
  // played, not when the page is drawn, so its arrival changes nothing on
  // screen and redoing anything would only snatch away an open player.
  const LATE = [
    { name: "hass-tabs-subpage", redo: "frame" },
    { name: "ha-select", redo: "picker" },
  ];
  const DEFAULT_CLIP_SECONDS = 30;
  // What the integration will accept, so the form offers it rather than
  // letting a number be typed, saved and only then refused. The one place
  // these really live is `_BOUNDS` in panel.py -- whose seconds are
  // recorder.py's MAX_CLIP_SECONDS -- and they have to be changed there
  // first; this is a copy that must follow, not a second opinion.
  const BOUNDS = {
    clip_seconds: [1, 3600],
    segment_seconds: [1, 3600],
    keep_days: [1, 36500],
    keep_gigabytes: [1, 1000000],
    face_certain: [1, 100],
    face_doubt: [1, 100],
  };
  // A clip is served from /media, which is behind Home Assistant's own
  // authentication: a <video> or a download carries no token, so the path is
  // signed first. An hour outlives both a playback and a download.
  const SIGN_SECONDS = 3600;

  /* -- icons ---------------------------------------------------------------
   *
   * Raw SVG paths from Material Design Icons (the set Home Assistant itself
   * draws from), copied out of the @mdi/js package rather than retyped. A tab
   * icon has to be a path: the bar takes `iconPath`, and so does ha-svg-icon,
   * which is what our own bar draws with. An "mdi:" name would need ha-icon's
   * icon set, which is a fetch of its own.
   */
  // mdiVideo
  const ICON_LIVE =
    "M17,10.5V7A1,1 0 0,0 16,6H4A1,1 0 0,0 3,7V17A1,1 0 0,0 4,18H16A1,1 0 0,0 17,17V13.5L21,17.5V6.5L17,10.5Z";
  // mdiFilmstrip
  const ICON_CLIPS =
    "M18,9H16V7H18M18,13H16V11H18M18,17H16V15H18M8,9H6V7H8M8,13H6V11H8M8,17H6V15H8M18,3V5H16V3H8V5H6V3H4V21H6V19H8V21H16V19H18V21H20V3H18Z";
  // mdiCog
  const ICON_SETTINGS =
    "M12,15.5A3.5,3.5 0 0,1 8.5,12A3.5,3.5 0 0,1 12,8.5A3.5,3.5 0 0,1 15.5,12A3.5,3.5 0 0,1 12,15.5M19.43,12.97C19.47,12.65 19.5,12.33 19.5,12C19.5,11.67 19.47,11.34 19.43,11L21.54,9.37C21.73,9.22 21.78,8.95 21.66,8.73L19.66,5.27C19.54,5.05 19.27,4.96 19.05,5.05L16.56,6.05C16.04,5.66 15.5,5.32 14.87,5.07L14.5,2.42C14.46,2.18 14.25,2 14,2H10C9.75,2 9.54,2.18 9.5,2.42L9.13,5.07C8.5,5.32 7.96,5.66 7.44,6.05L4.95,5.05C4.73,4.96 4.46,5.05 4.34,5.27L2.34,8.73C2.21,8.95 2.27,9.22 2.46,9.37L4.57,11C4.53,11.34 4.5,11.67 4.5,12C4.5,12.33 4.53,12.65 4.57,12.97L2.46,14.63C2.27,14.78 2.21,15.05 2.34,15.27L4.34,18.73C4.46,18.95 4.73,19.03 4.95,18.95L7.44,17.94C7.96,18.34 8.5,18.68 9.13,18.93L9.5,21.58C9.54,21.82 9.75,22 10,22H14C14.25,22 14.46,21.82 14.5,21.58L14.87,18.93C15.5,18.67 16.04,18.34 16.56,17.94L19.05,18.95C19.27,19.03 19.54,18.95 19.66,18.73L21.66,15.27C21.78,15.05 21.73,14.78 21.54,14.63L19.43,12.97Z";
  // mdiMenu -- only our own bar needs it; Home Assistant's frame brings its own.
  const ICON_MENU = "M3,6H21V8H3V6M3,11H21V13H3V11M3,16H21V18H3V16Z";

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
      tab_recordings: "Recordings",
      tab_settings: "Settings",
      // What Home Assistant calls its own tab bar to a screen reader.
      tabs_label: "Pages",
      menu: "Open the menu",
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
      // the clips
      clips_total_one: "{count} clip, {size}",
      clips_total_other: "{count} clips, {size}",
      no_clips: "Nothing has been recorded yet.",
      clips_read_only: "Only an administrator can keep or delete a clip.",
      clip_meta: "{size} · {duration}",
      clip_title: "Clip of {time}",
      play: "Play",
      download: "Download",
      keep: "Keep this clip",
      unkeep: "Stop keeping this clip",
      delete: "Delete",
      cancel: "Cancel",
      delete_title: "Delete this clip?",
      delete_text: "The clip of {time}, {size}, will be deleted from the disk. This cannot be undone.",
      size_bytes: "{value} B",
      size_kilobytes: "{value} kB",
      size_megabytes: "{value} MB",
      size_gigabytes: "{value} GB",
      duration_seconds: "{seconds} s",
      duration_minutes: "{minutes} min {seconds} s",
      // the settings
      save: "Save",
      saved: "Settings saved.",
      set_enabled: "Record by itself",
      set_enabled_hint: "Records a clip when the trigger below reaches its state.",
      set_trigger_entity: "Trigger",
      set_trigger_entity_hint: "What is watched to start a recording.",
      set_trigger_to: "Trigger state",
      set_trigger_to_hint: "The state it has to reach.",
      set_skip_entity: "Skip while",
      set_skip_entity_hint: "What cancels or prevents a recording — someone already at the peephole, for instance.",
      set_skip_when: "Skip state",
      set_skip_when_hint: "The state in which nothing is recorded.",
      set_clip_seconds: "Clip length",
      set_clip_seconds_hint: "How long a clip lasts when nothing asks for another length.",
      set_continuous: "Record continuously",
      set_continuous_hint: "Records one file after another instead of a single clip.",
      // The "two and a half hours" below is not a figure of speech: it is
      // MIN_OBSERVATIONS * MIN_AWAKE_SECONDS out of estimate.py, which is the
      // only place those gates live. Tighten them there and these two
      // sentences, in both languages, have to follow.
      set_continuous_cost: "Records one file after another and keeps the peephole awake. An hour awake has been seen to cost about {low} to {high} % of the battery, whatever it is that holds it awake.",
      set_continuous_cost_unknown: "Records one file after another and keeps the peephole awake. What that costs has not been measured on this peephole: the battery only moves in whole percent, so a figure needs about two and a half hours awake, in stretches of half an hour or more. Short clips never add up to that, so for ordinary use this stays unmeasured.",
      set_segment_seconds: "Segment length",
      set_segment_seconds_hint: "How long each file lasts while recording continuously.",
      set_hold_ready: "Hold ready",
      set_hold_ready_hint: "Keeps the peephole awake so a recording starts at once.",
      set_hold_ready_cost: "Keeps the peephole awake so a recording starts at once. An hour awake has been seen to cost about {low} to {high} % of the battery, whatever it is that holds it awake.",
      set_hold_ready_cost_unknown: "Keeps the peephole awake so a recording starts at once. What that costs has not been measured on this peephole: the battery only moves in whole percent, so a figure needs about two and a half hours awake, in stretches of half an hour or more. Short clips never add up to that, so for ordinary use this stays unmeasured.",
      set_keep_days: "Keep clips for",
      set_keep_days_hint: "A clip older than this goes, unless it is one of the kept ones.",
      set_keep_gigabytes: "Keep at most",
      set_keep_gigabytes_hint: "Once the clips take more room than this, the oldest go first; the kept ones stay.",
      unit_seconds: "s",
      unit_days: "days",
      unit_gigabytes: "GB",
      unit_percent: "%",
      set_face_enabled: "Face recognition (experimental)",
      set_face_enabled_hint:
        "Nothing happens yet: the engine is here, the part that runs it on a picture is not. These settings are kept so that what you choose now survives the release that starts using them.",
      set_face_certain: "Recognised outright above",
      set_face_certain_hint:
        "A match at least this good is taken as the person, with no question asked. Provisional until the thresholds are measured at your own door.",
      set_face_doubt: "Worth asking about above",
      set_face_doubt_hint:
        "Between this and the figure above, a face is plausible and not certain, and that is when you get asked. It must stay below it, or there is no band left to ask about.",
      set_face_accept_undetermined: "Accept an undetermined liveness",
      set_face_accept_undetermined_hint:
        "A person's sensor normally waits for a face judged alive. At night, in infrared, that judgement often cannot be made at all — switch this on if the refusals cost you more than the risk.",
      set_face_debug: "Draw what it saw on the picture",
      set_face_debug_hint:
        "A box around each face, with the verdict and the name when there is one. For working out why a face is missed or mistaken, which no figure in a log explains as well.",
      set_steady_light: "Lift the veil a corridor light leaves",
      set_steady_light_hint:
        "A landing light scatters inside the lens and lays a grey floor over the whole picture — on measured frames from one peephole nothing was darker than 113 of 255, and the walls, the floor and a visitor all vanished into it. This stretches what is left back over the scale, live. It cannot bring back a window already burnt to white, and it costs processor time: a third more for the assistant's encoder, over two thirds more for the live one, measured. Leave it off on a small machine.",
    },
    fr: {
      tab_live: "Direct",
      tab_recordings: "Enregistrements",
      tab_settings: "Réglages",
      tabs_label: "Pages",
      menu: "Ouvrir le menu",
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
      // the clips
      clips_total_one: "{count} clip, {size}",
      clips_total_other: "{count} clips, {size}",
      no_clips: "Rien n'a encore été enregistré.",
      clips_read_only: "Seul un administrateur peut garder ou supprimer un clip.",
      clip_meta: "{size} · {duration}",
      clip_title: "Clip du {time}",
      play: "Lire",
      download: "Télécharger",
      keep: "Garder ce clip",
      unkeep: "Ne plus garder ce clip",
      delete: "Supprimer",
      cancel: "Annuler",
      delete_title: "Supprimer ce clip ?",
      delete_text: "Le clip du {time}, {size}, sera supprimé du disque. C'est définitif.",
      size_bytes: "{value} o",
      size_kilobytes: "{value} ko",
      size_megabytes: "{value} Mo",
      size_gigabytes: "{value} Go",
      duration_seconds: "{seconds} s",
      duration_minutes: "{minutes} min {seconds} s",
      // the settings
      save: "Enregistrer les réglages",
      saved: "Réglages enregistrés.",
      set_enabled: "Enregistrer tout seul",
      set_enabled_hint: "Enregistre un clip quand le déclencheur ci-dessous atteint son état.",
      set_trigger_entity: "Déclencheur",
      set_trigger_entity_hint: "Ce qui est surveillé pour lancer un enregistrement.",
      set_trigger_to: "État déclencheur",
      set_trigger_to_hint: "L'état qu'il doit atteindre.",
      set_skip_entity: "Ne pas enregistrer si",
      set_skip_entity_hint: "Ce qui annule ou empêche un enregistrement — quelqu'un déjà au judas, par exemple.",
      set_skip_when: "État à ignorer",
      set_skip_when_hint: "L'état dans lequel rien n'est enregistré.",
      set_clip_seconds: "Durée d'un clip",
      set_clip_seconds_hint: "La durée d'un clip quand rien ne demande une autre durée.",
      set_continuous: "Enregistrer sans interruption",
      set_continuous_hint: "Enregistre un fichier après l'autre au lieu d'un seul clip.",
      set_continuous_cost: "Enregistre un fichier après l'autre et garde le judas réveillé. Une heure passée réveillé a coûté environ {low} à {high} % de batterie, quelle que soit la raison qui le tient réveillé.",
      set_continuous_cost_unknown: "Enregistre un fichier après l'autre et garde le judas réveillé. Ce que cela coûte n'a pas été mesuré sur ce judas : la batterie ne bouge que par pourcents entiers, il faut donc qu'il reste réveillé environ deux heures et demie, par tranches d'au moins une demi-heure. De courts clips n'y suffisent jamais : en usage ordinaire, cela reste non mesuré.",
      set_segment_seconds: "Durée d'un segment",
      set_segment_seconds_hint: "La durée de chaque fichier pendant l'enregistrement sans interruption.",
      set_hold_ready: "Garder prêt",
      set_hold_ready_hint: "Garde le judas réveillé pour qu'un enregistrement démarre tout de suite.",
      set_hold_ready_cost: "Garde le judas réveillé pour qu'un enregistrement démarre tout de suite. Une heure passée réveillé a coûté environ {low} à {high} % de batterie, quelle que soit la raison qui le tient réveillé.",
      set_hold_ready_cost_unknown: "Garde le judas réveillé pour qu'un enregistrement démarre tout de suite. Ce que cela coûte n'a pas été mesuré sur ce judas : la batterie ne bouge que par pourcents entiers, il faut donc qu'il reste réveillé environ deux heures et demie, par tranches d'au moins une demi-heure. De courts clips n'y suffisent jamais : en usage ordinaire, cela reste non mesuré.",
      set_keep_days: "Garder les clips",
      set_keep_days_hint: "Un clip plus vieux que cela s'en va, sauf s'il fait partie de ceux qui sont gardés.",
      set_keep_gigabytes: "Garder au plus",
      set_keep_gigabytes_hint: "Dès que les clips prennent plus de place que cela, les plus vieux s'en vont d'abord ; ceux qui sont gardés restent.",
      unit_seconds: "s",
      unit_days: "jours",
      unit_gigabytes: "Go",
      unit_percent: "%",
      set_face_enabled: "Reconnaissance faciale (expérimental)",
      set_face_enabled_hint:
        "Rien ne se passe encore : le moteur est là, ce qui le fait tourner sur une image ne l'est pas. Ces réglages sont conservés pour que votre choix d'aujourd'hui survive à la version qui s'en servira.",
      set_face_certain: "Reconnu d'emblée au-dessus de",
      set_face_certain_hint:
        "Une correspondance au moins aussi bonne est prise pour la personne, sans question. Provisoire tant que les seuils n'ont pas été mesurés devant votre porte.",
      set_face_doubt: "Vaut la peine de demander au-dessus de",
      set_face_doubt_hint:
        "Entre ce chiffre et celui du dessus, un visage est plausible sans être certain, et c'est là qu'on vous demande. Il doit rester en dessous, sinon il ne reste aucune marge où demander.",
      set_face_accept_undetermined: "Accepter une vivacité indéterminée",
      set_face_accept_undetermined_hint:
        "Le capteur d'une personne attend normalement un visage jugé vivant. La nuit, en infrarouge, ce jugement est souvent impossible — activez ceci si les refus vous coûtent plus que le risque.",
      set_face_debug: "Dessiner ce qu'il a vu sur l'image",
      set_face_debug_hint:
        "Un cadre par visage, avec le verdict et le nom s'il y en a un. Pour comprendre pourquoi un visage est manqué ou confondu, ce qu'aucun chiffre dans un journal n'explique aussi bien.",
      set_steady_light: "Lever le voile que laisse la lumière du couloir",
      set_steady_light_hint:
        "La minuterie du palier diffuse dans l'objectif et pose un plancher gris sur toute l'image — sur des images mesurées d'un judas, rien n'était plus sombre que 113 sur 255, et les murs, le sol et un visiteur disparaissaient dedans. Ceci réétale ce qui reste sur toute l'échelle, en direct. Cela ne ramène pas une fenêtre déjà brûlée en blanc, et cela coûte du processeur : un tiers de plus pour l'encodeur de l'assistant, plus des deux tiers pour celui du direct, mesuré. À laisser éteint sur une petite machine.",
    },
  };

  /* -- the live tab -------------------------------------------------------- */

  const liveTab = {
    id: "live",
    labelKey: "tab_live",
    icon: ICON_LIVE,
    needs: ["ha-camera-stream"],
    needsCamera: true,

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

      // ha-camera-stream asks Home Assistant for the stream itself and takes
      // nothing but the entity's state object. Hand it that once: re-handing
      // it on every state change would restart the picture.
      if (r.camera !== entity || !r.stream.stateObj) {
        r.camera = entity;
        r.stream.stateObj = hass.states[entity];
      }

      const recording = !!(status && status.recording);
      r.dot.classList.toggle("on", recording);
      r.title.textContent = !status ? t("loading") : recording ? t("recording") : t("idle");

      // No moment, no line: a missing date formats as the epoch, and "since
      // 1 January 1970" is an invention.
      r.since.hidden = !recording || !status.since;
      if (!r.since.hidden) r.since.textContent = t("since", { time: panel.when(status.since) });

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

  /* -- the recordings tab -------------------------------------------------- */

  // A round icon button where Home Assistant has one, a plain named button
  // where it has not: the action keeps its name either way, and nothing on
  // the row is a drawing without a word behind it.
  function actionButton(panel, { icon, label, className, disabled, onClick }) {
    const { h } = panel;
    const plain = panel.missing("ha-icon-button");
    const button = h(plain ? "ha-button" : "ha-icon-button", className ? { className } : {});
    // ha-icon-button names itself from `label`, for the tooltip and for a
    // screen reader alike; the plain one wears the word.
    button.label = label;
    button.disabled = !!disabled;
    if (!plain && !panel.missing("ha-icon")) {
      button.append(h("ha-icon", { icon }));
    } else {
      button.append(label);
    }
    button.addEventListener("click", () => {
      if (!button.disabled) onClick();
    });
    return button;
  }

  // Home Assistant's own dialog when it is there. When it never loaded -- the
  // usual case on this page -- the clip plays in a place of its own above the
  // list, never inside a row that the next poll may rebuild under it, and the
  // page says why. One clip plays at a time, whichever way it is shown.
  async function openClip(panel, clip, slot) {
    const { h, t } = panel;
    // Play on the clip that is already playing closes it.
    if (panel.closePlayer(clip)) return;
    // Two quick clicks are one player: the second is dropped while the first
    // is still being signed.
    if (panel.opening) return;
    panel.opening = true;
    let url;
    try {
      url = await panel.signed(clip);
    } catch (err) {
      panel.noteProblem(err);
      return;
    } finally {
      panel.opening = false;
    }
    panel.closePlayer();

    const video = h("video", {
      className: "player",
      src: url,
      controls: true,
      autoplay: true,
      playsInline: true,
    });
    const title = t("clip_title", { time: panel.when(clip.when) });

    if (panel.missing("ha-dialog")) {
      const name = h("div", { className: "playing-title" });
      name.textContent = title;
      const box = h("div", { className: "inline" }, name, panel.unavailable("ha-dialog"), video);
      slot.replaceChildren(box);
      panel.holdPlayer(clip, box, video);
      return;
    }

    const dialog = h("ha-dialog", {}, video);
    dialog.headerTitle = title;
    // `headerTitle` is today's dialog; `heading` was the one before it, and an
    // install that has not caught up still reads that one.
    dialog.heading = title;
    dialog.addEventListener("closed", (ev) => {
      ev.stopPropagation();
      panel.closePlayer(clip);
    });
    panel.shadowRoot.append(dialog);
    panel.holdPlayer(clip, dialog, video);
    dialog.open = true;
  }

  // What is about to be deleted is named: which clip, when it was recorded
  // and how much room it takes.
  async function askDelete(panel, clip) {
    const { t } = panel;
    const sure = await panel.confirm({
      title: t("delete_title"),
      text: t("delete_text", { time: panel.when(clip.when), size: panel.size(clip.size) }),
      confirmText: t("delete"),
      dismissText: t("cancel"),
    });
    if (sure) panel.clipAction("delete", { name: clip.name });
  }

  function clipRow(panel, clip, watch, slot) {
    const { h, t } = panel;
    const when = h("div", { className: "clip-when" });
    when.textContent = panel.when(clip.when);
    const meta = h("div", { className: "clip-meta" });
    // A length is shown once the file has given one, and not before.
    const paint = () => {
      const seconds = panel.durations.get(clip.name);
      meta.textContent = seconds
        ? t("clip_meta", { size: panel.size(clip.size), duration: panel.duration(seconds) })
        : panel.size(clip.size);
    };
    paint();

    const row = h(
      "div",
      { className: clip.kept ? "clip kept" : "clip" },
      h("div", { className: "clip-text" }, when, meta),
      h(
        "div",
        { className: "clip-actions" },
        // The list can be rebuilt between the paint and the click, so what a
        // button acts on is the clip as the page has it now -- not the one it
        // was drawn from, whose pin may already have been turned by somebody
        // else.
        actionButton(panel, {
          icon: clip.kept ? "mdi:pin" : "mdi:pin-outline",
          label: clip.kept ? t("unkeep") : t("keep"),
          className: "keep",
          disabled: !panel.isAdmin,
          onClick: () => {
            const now = panel.clipNow(clip);
            panel.clipAction("keep", { name: now.name, keep: !now.kept });
          },
        }),
        actionButton(panel, {
          icon: "mdi:play",
          label: t("play"),
          onClick: () => openClip(panel, panel.clipNow(clip), slot),
        }),
        actionButton(panel, {
          icon: "mdi:download",
          label: t("download"),
          onClick: () => panel.download(panel.clipNow(clip)),
        }),
        actionButton(panel, {
          icon: "mdi:delete",
          label: t("delete"),
          disabled: !panel.isAdmin,
          onClick: () => askDelete(panel, panel.clipNow(clip)),
        }),
      ),
    );
    row._clip = clip;
    row._paint = paint;
    if (watch) watch.observe(row);
    return row;
  }

  // The clip list says nothing about how long a clip runs: the integration
  // does not store it. The file's own header does, and the browser reads it
  // once the row is in view -- so no file is fetched for a row nobody looks
  // at, and a clip whose file will not say keeps its length to itself.
  function durationWatcher(panel) {
    if (typeof IntersectionObserver !== "function") return null;
    return new IntersectionObserver((entries, observer) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        observer.unobserve(entry.target);
        const row = entry.target;
        panel.probeDuration(row._clip, row._paint);
      }
    });
  }

  const recordingsTab = {
    id: "recordings",
    labelKey: "tab_recordings",
    icon: ICON_CLIPS,
    // ha-dialog is not here: nothing Home Assistant loads on the way to this
    // page defines it, so waiting for it would only cost the five seconds and
    // still end in the same inline player. openClip asks missing() instead.
    needs: ["ha-icon-button", "ha-icon"],
    clips: true,

    render(panel) {
      const { h } = panel;
      const total = h("div", { className: "total" });
      const alert = h("ha-alert", { hidden: true });
      alert.alertType = "error";
      // Where a clip plays when there is no dialog to play it in: inside the
      // card, outside the list, so rebuilding the list leaves it alone.
      const player = h("div", { className: "playing" });
      const list = h("div", { className: "clips" });
      const note = h("div", { className: "hint", hidden: true });

      const el = h(
        "div",
        { className: "tab" },
        h("ha-card", {}, h("div", { className: "card-content" }, total, alert, player, list)),
        note,
      );
      el._refs = { total, alert, player, list, note, key: null, watch: null };
      panel.refreshClips(true);
      return el;
    },

    // The rows are about to go: stop watching them for a length nobody will
    // read, and let the observer go with them.
    teardown(el) {
      const r = el._refs;
      if (r && r.watch) {
        r.watch.disconnect();
        r.watch = null;
      }
    },

    update(el, panel) {
      const r = el._refs;
      const { t } = panel;

      r.alert.hidden = !panel.clipsProblem;
      if (panel.clipsProblem) r.alert.textContent = t("error", { message: panel.clipsProblem });

      r.note.hidden = panel.isAdmin;
      if (!panel.isAdmin) r.note.textContent = t("clips_read_only");

      const clips = panel.clips;
      if (!clips) {
        r.total.textContent = t("loading");
        return;
      }
      const bytes = clips.reduce((sum, clip) => sum + clip.size, 0);
      r.total.textContent = clips.length
        ? panel.plural("clips_total", clips.length, {
            count: panel.num(clips.length, 0),
            size: panel.size(bytes),
          })
        : t("no_clips");

      // Rebuilt only when the list itself changed: nothing is redrawn under
      // the user's hand for a poll that brought nothing new. What is playing
      // is not in the list at all, so a rebuild cannot touch it.
      const key = clips.map((clip) => `${clip.name}${clip.kept ? "*" : ""}`).join("|");
      if (r.key === key) return;
      r.key = key;
      if (r.watch) r.watch.disconnect();
      r.watch = durationWatcher(panel);
      r.list.replaceChildren(...clips.map((clip) => clipRow(panel, clip, r.watch, r.player)));
    },
  };

  /* -- the settings tab ---------------------------------------------------- */

  // One form, built the way Home Assistant builds its own: a selector per
  // setting, so the entity fields are its entity picker and the states are
  // the states that entity really has.
  function settingsSchema(panel) {
    const { t } = panel;
    // Both ends of what the integration takes, handed to the field itself:
    // the bound is then part of the control the user is looking at, instead
    // of something they find out by being refused. `box` keeps it a typed
    // number -- a slider over 36500 days would be useless.
    const number = (name, unit) => ({
      name,
      selector: {
        number: {
          min: BOUNDS[name][0],
          max: BOUNDS[name][1],
          step: 1,
          mode: "box",
          unit_of_measurement: unit,
        },
      },
    });
    return [
      { name: "enabled", selector: { boolean: {} } },
      { name: "trigger_entity", selector: { entity: {} } },
      { name: "trigger_to", selector: { state: {} }, context: { filter_entity: "trigger_entity" } },
      { name: "skip_entity", selector: { entity: {} } },
      { name: "skip_when", selector: { state: {} }, context: { filter_entity: "skip_entity" } },
      number("clip_seconds", t("unit_seconds")),
      { name: "continuous", selector: { boolean: {} } },
      number("segment_seconds", t("unit_seconds")),
      { name: "hold_ready", selector: { boolean: {} } },
      number("keep_days", t("unit_days")),
      number("keep_gigabytes", t("unit_gigabytes")),
      { name: "face_enabled", selector: { boolean: {} } },
      number("face_certain", t("unit_percent")),
      number("face_doubt", t("unit_percent")),
      { name: "face_accept_undetermined", selector: { boolean: {} } },
      { name: "face_debug", selector: { boolean: {} } },
      { name: "steady_light", selector: { boolean: {} } },
    ];
  }

  // What each setting costs the battery, said next to the setting itself.
  // This is the screen that warns about draining the battery, so it may not
  // invent a figure: a camera without a battery is told nothing, and a cost
  // nobody has observed is said to be unobserved.
  function hintFor(panel, name) {
    const { t } = panel;
    if (name === "continuous" || name === "hold_ready") {
      // Four answers, and only one of them is a figure.
      //  - no battery to drain: the plain hint, and not a word about cost.
      //  - nothing asked yet, or /status failing: still the plain hint. "Not
      //    measured" is itself a finding about this battery, and before the
      //    first answer the page has not even asked.
      //  - asked and told null: the settled sentence. It is the normal and
      //    permanent answer for normal use, not a wait.
      //  - a pair of figures: the figures.
      if (!panel.entry || !panel.entry.has_battery) return t(`set_${name}_hint`);
      if (!panel.status) return t(`set_${name}_hint`);
      const cost = panel.status.battery_cost;
      if (!Array.isArray(cost) || cost.length !== 2) return t(`set_${name}_cost_unknown`);
      // Whatever the integration measured, written out as it is. Two decimals
      // because a real figure can be 0.04, and rounding that to a tenth would
      // print a number nobody measured -- in the direction that flatters the
      // setting, which is the worst direction to be wrong in here.
      return t(`set_${name}_cost`, { low: panel.num(cost[0], 2), high: panel.num(cost[1], 2) });
    }
    const key = `set_${name}_hint`;
    const text = t(key);
    return text === key ? "" : text;
  }

  async function saveSettings(panel, el) {
    const r = el._refs;
    const { t } = panel;
    // Nothing was ever read, so nothing can be compared, so nothing can be
    // sent: Save stays out of reach until the settings are in, and this is
    // the guard behind that.
    if (!panel.settings) return;
    const settings = panel.settings;
    const changes = {};
    for (const key of Object.keys(settings)) {
      // A field the user emptied comes back as nothing at all, or as an empty
      // string; the integration knows "nothing" as null.
      const chosen = r.draft[key];
      const value = chosen === undefined || chosen === "" ? null : chosen;
      if (value !== settings[key]) changes[key] = value;
    }
    if (!Object.keys(changes).length) {
      r.dirty = false;
      panel.redraw();
      return;
    }
    r.busy = true;
    r.save.disabled = true;
    const problem = await panel.saveSettings(changes);
    r.busy = false;
    if (problem) {
      // Whatever the integration refused, in its own words.
      r.message = { type: "error", text: t("error", { message: problem }) };
    } else {
      r.dirty = false;
      r.message = { type: "success", text: t("saved") };
    }
    panel.redraw();
  }

  const settingsTab = {
    id: "settings",
    labelKey: "tab_settings",
    icon: ICON_SETTINGS,
    needs: ["ha-form"],
    admin: true,

    render(panel) {
      const { h } = panel;
      if (panel.missing("ha-form")) {
        const el = h("div", { className: "tab" }, panel.unavailable("ha-form"));
        el._refs = null;
        return el;
      }

      const form = h("ha-form", { className: "form" });
      form.schema = settingsSchema(panel);
      // Something to read from before the settings are in: ha-form reads its
      // data for every field it draws.
      form.data = {};
      form.computeLabel = (schema) => panel.t(`set_${schema.name}`);
      form.computeHelper = (schema) => hintFor(panel, schema.name);
      form.addEventListener("value-changed", (ev) => {
        ev.stopPropagation();
        const refs = el._refs;
        refs.draft = ev.detail.value;
        refs.dirty = true;
        refs.message = null;
        panel.redraw();
      });

      const save = h("ha-button");
      save.addEventListener("click", () => saveSettings(panel, el));
      const alert = h("ha-alert", { hidden: true });
      const motion = h("div", { className: "sub" });

      const el = h(
        "div",
        { className: "tab" },
        h("ha-card", {}, h("div", { className: "card-content" }, form)),
        h("div", { className: "actions" }, save),
        alert,
        motion,
      );
      el._refs = {
        form,
        save,
        alert,
        motion,
        draft: {},
        settings: undefined, // never equal to "no settings yet", which is null
        dirty: false,
        busy: false,
        message: null,
      };
      return el;
    },

    update(el, panel) {
      const r = el._refs;
      if (!r) return; // ha-form was never loaded; the page says so instead
      const { t } = panel;

      r.form.hass = panel.hass;
      // While the form is being edited it keeps what is in it: a poll must
      // not type over the user.
      if (!r.dirty && r.settings !== panel.settings) {
        r.settings = panel.settings;
        r.draft = { ...(panel.settings || {}) };
        r.form.data = r.draft;
      }

      r.save.textContent = t("save");
      // With no settings read there is nothing to compare a change against,
      // so there is nothing Save could send: it stays off rather than doing
      // nothing quietly.
      r.save.disabled = !r.dirty || r.busy || !panel.settings;

      // What a save said, or -- when the page could not read the settings at
      // all -- why the form is empty. Without this the tab shows a blank form
      // and not one word about the connection that failed under it.
      const message =
        r.message ||
        (panel.problem ? { type: "error", text: t("error", { message: panel.problem }) } : null);
      r.alert.hidden = !message;
      if (message) {
        r.alert.alertType = message.type;
        r.alert.textContent = message.text;
      }

      r.motion.hidden = !panel.status;
      if (panel.status) {
        r.motion.textContent = panel.status.last_motion
          ? t("last_motion", { time: panel.when(panel.status.last_motion) })
          : t("no_motion");
      }
    },
  };

  // The extension point: one entry per tab, in the order of the bar.
  const TABS = [liveTab, recordingsTab, settingsTab];

  /* -- making Home Assistant load an element ------------------------------- */

  // loadCardHelpers() alone only loads the helpers. What makes Home Assistant
  // fetch an element is building a throwaway card whose own code imports it:
  // a picture card reaches ha-camera-stream, and an entities card and its
  // editor reach the card pieces, ha-icon-button, ha-icon, ha-svg-icon,
  // ha-switch and ha-form. Both are chains through Home Assistant's own
  // imports, so a release that rearranges them leaves the page saying what is
  // missing rather than breaking.
  //
  // `brings` is what each chain was seen to define. A tab that needs
  // something no entry here brings would wait for it in vain: give it a line
  // of its own, or leave it out of `needs` and draw around it. Nothing in
  // this table is ever attached, and nothing in it may break the page.
  const LOADERS = [
    {
      brings: ["ha-camera-stream"],
      async load(panel, helpers) {
        const states = (panel.hass && panel.hass.states) || {};
        const entity =
          (panel.entry && panel.entry.camera) ||
          Object.keys(states).find((id) => id.startsWith("camera."));
        if (entity) await helpers.createCardElement({ type: "picture-entity", entity });
      },
    },
    {
      brings: [
        "ha-card",
        "ha-alert",
        "ha-button",
        "ha-icon-button",
        "ha-icon",
        "ha-svg-icon",
        "ha-switch",
        "ha-form",
      ],
      async load(panel, helpers) {
        await helpers.createCardElement({ type: "entities", entities: [] });
        await customElements.whenDefined("hui-entities-card");
        const card = customElements.get("hui-entities-card");
        // The editor is the one that reaches ha-form.
        if (card && card.getConfigElement) await card.getConfigElement();
      },
    },
  ];

  /* -- styles: theme variables only --------------------------------------- */

  const STYLE = `
    :host { display: block; }
    .body { display: flex; flex-direction: column; gap: 16px; padding: 16px;
      max-width: 720px; margin: 0 auto; box-sizing: border-box; }
    .tab { display: flex; flex-direction: column; gap: 16px; }
    .loading { margin: 0; padding: 16px; color: var(--secondary-text-color);
      font-size: var(--ha-font-size-m, 0.875rem); }
    .unavailable { margin: 0; color: var(--secondary-text-color); }

    /* The frame the page draws for itself when Home Assistant's own was never
       loaded. Every measurement and every shade is one Home Assistant uses
       for the same thing in hass-tabs-subpage and ha-tab, so a theme moves
       this bar with the rest of the sidebar. */
    .frame { display: flex; flex-direction: column; }
    .content { flex: 1 1 auto; }
    .toolbar { display: flex; align-items: center; box-sizing: border-box;
      padding: 8px 12px; padding-top: var(--safe-area-inset-top, 0px);
      height: calc(var(--header-height, 56px) + var(--safe-area-inset-top, 0px));
      background-color: var(--sidebar-background-color);
      border-bottom: 1px solid var(--divider-color);
      font-size: var(--ha-font-size-xl, 1.25rem);
      font-weight: var(--ha-font-weight-normal, 400); }
    .menu-slot { flex: none; display: flex; }
    .menu-slot:empty { display: none; }
    .menu { flex: none; color: var(--sidebar-icon-color);
      margin-inline-end: 24px; }
    .tabbar { display: flex; flex: 1; justify-content: center; overflow: hidden;
      font-size: var(--ha-font-size-m, 0.875rem); }
    .tab-link { display: flex; align-items: center; justify-content: center;
      gap: var(--ha-space-2, 8px); box-sizing: border-box; overflow: hidden;
      max-width: 45%; padding: 0 32px; height: var(--header-height, 56px);
      color: var(--sidebar-text-color); text-decoration: none; cursor: pointer;
      border-bottom: 2px solid transparent; }
    .tab-link[aria-current] { color: var(--primary-color);
      border-bottom-color: var(--primary-color); }
    .tab-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .frame.narrow .tabbar { position: fixed; bottom: 0; left: 0; width: 100%;
      z-index: 2; justify-content: space-around; box-sizing: border-box;
      background-color: var(--sidebar-background-color);
      border-top: 1px solid var(--divider-color);
      font-size: var(--ha-font-size-s, 0.75rem);
      padding: 0 calc(16px + var(--safe-area-inset-right, 0px))
        var(--safe-area-inset-bottom, 0px)
        calc(16px + var(--safe-area-inset-left, 0px)); }
    .frame.narrow .tab-link { flex-direction: column; gap: 0; padding: 0;
      width: 25%; max-width: none; border-bottom: none; }
    .frame.narrow .content { margin-bottom:
      calc(var(--header-height, 56px) + var(--safe-area-inset-bottom, 0px)); }

    .picker { display: block; width: 100%; }
    .picker-group { display: flex; flex-direction: column; gap: 8px; }
    .picker-label { color: var(--secondary-text-color);
      font-size: var(--ha-font-size-s, 0.75rem); }
    .picker-choices { display: flex; flex-wrap: wrap; gap: 8px; }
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
    .sub[hidden], ha-alert[hidden], .hint[hidden], .total[hidden] { display: none; }
    ha-alert { display: block; margin-top: 8px; }
    .actions { display: flex; flex-wrap: wrap; gap: 12px; }
    .actions ha-button { flex: 1 1 12em; --ha-button-height: 48px; }
    .hint { color: var(--secondary-text-color); font-size: var(--ha-font-size-s, 0.75rem); }
    .total { color: var(--primary-text-color);
      font-weight: var(--ha-font-weight-medium, 500); padding-bottom: 8px; }
    .clips { display: flex; flex-direction: column; }
    .clip { display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
      padding: 4px 0; border-top: 1px solid var(--divider-color); }
    .clip:first-child { border-top: none; }
    .clip-text { flex: 1 1 10em; min-width: 0; }
    .clip-when { color: var(--primary-text-color); }
    .clip-meta { color: var(--secondary-text-color); font-size: var(--ha-font-size-s, 0.75rem); }
    .clip-actions { display: flex; flex: none; align-items: center; }
    .clip.kept .keep { color: var(--primary-color); }
    .playing:empty { display: none; }
    .playing { padding-bottom: 8px; }
    .playing-title { color: var(--primary-text-color);
      font-weight: var(--ha-font-weight-medium, 500); }
    .inline { display: flex; flex-direction: column; gap: 8px; }
    .player { display: block; width: 100%; max-height: 70vh;
      background: var(--secondary-background-color);
      border-radius: var(--ha-card-border-radius, 12px); }
    .form { display: block; }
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
      this._loading = null;
      this.panel = null;
      this.entries = null;
      this.entry = null;
      this.status = null;
      this.settings = null;
      this.problem = null;
      this.clips = null;
      this.clipsProblem = null;
      // What a clip's file said about its own length, and the signed paths
      // its playback and its download are fetched with.
      this.durations = new Map();
      this._signed = new Map();
      this._clipsAt = 0;
      this._clipsTicket = 0;
      this._settingsAt = 0;
      this._shown = null;
      this._note = null;
      this._timer = null;
      this._wake = null;
      this._ticket = 0;
      this._gone = false;
      this._late = false;
      this._pickerLate = false;
      this._watching = false;
      // The files being read for a clip's length, so none is left being read.
      this._probes = new Set();
      // The one clip playing, and whether another is on its way to the screen.
      this._player = null;
      this.opening = false;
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
      this._settingsAt = Date.now();
      // A read asked for before this write is now out of date, whatever its
      // own staleness check thought: it would put the values from before the
      // save back on the screen, under a green "Settings saved." Taking the
      // ticket is what makes the answer to it be dropped.
      this._ticket += 1;
      this._draw();
    }

    // For a tab that changed something and wants the page to say so.
    redraw() {
      this._draw();
    }

    connectedCallback() {
      this._gone = false;
      this._timer = window.setInterval(() => {
        if (!document.hidden) this._refresh();
      }, POLL_MS);
      this._watchLate();
      if (!this._hass) return;
      // Put back on the page after being taken off it: there is nothing left
      // on screen, so draw it again rather than wait for the next poll.
      if (this.entries) this._draw();
      else this._load();
    }

    // The page is leaving. Everything it started stops here: a clip left
    // playing is a stream left open on a camera that runs on a battery, a
    // timer that outlives the page wakes a peephole for nobody, and a probe
    // still holding a file is a fetch nobody will read.
    disconnectedCallback() {
      this._gone = true;
      window.clearInterval(this._timer);
      this._timer = null;
      window.clearTimeout(this._wake);
      this._wake = null;
      this._release();
      this._dropProbes();
      // Nothing of the old page is on screen any more, and the elements it
      // was waiting on may have been defined while it was away: the next
      // draw has to build it all again, and the watch has to be set again.
      this._shown = null;
      this._note = null;
      this._watching = false;
    }

    // Home Assistant does not load these on the way here, so nothing waits for
    // them -- but it does load them for pages of its own, and the moment one
    // turns up the page takes it. Never anything's gate, and never more of a
    // redraw than the element is worth.
    _watchLate() {
      if (this._watching) return;
      this._watching = true;
      for (const late of LATE) {
        if (!this.missing(late.name)) continue;
        customElements.whenDefined(late.name).then(() => {
          if (this._gone) return;
          if (late.redo === "frame") this._late = true;
          else this._pickerLate = true;
          this._draw();
        });
      }
    }

    // Let go of the probe files still being read. Their rows are gone, so
    // nobody will read a length off them.
    _dropProbes() {
      for (const probe of this._probes) {
        probe.removeAttribute("src");
        probe.load();
      }
      this._probes.clear();
    }

    // Stop what the tab on screen left running, and whatever is playing.
    _release() {
      const shown = this._shown;
      if (shown && shown.content) {
        const tab = TABS.find((each) => each.id === shown.tab);
        if (tab && tab.teardown) tab.teardown(shown.content, this);
      }
      this.closePlayer();
    }

    // The clip playing right now, and where it is playing.
    holdPlayer(clip, node, video) {
      this._player = { name: clip.name, node, video };
    }

    // Stop it. Given a clip, only that clip's own player is closed, and the
    // answer says whether it was -- which is what makes Play a toggle.
    closePlayer(clip) {
      const open = this._player;
      if (!open || (clip && open.name !== clip.name)) return false;
      this._player = null;
      // Let go of the file, not just the picture: the element may outlive the
      // page by a frame, and nothing should still be fetching by then.
      open.video.pause();
      open.video.removeAttribute("src");
      open.video.load();
      if ("open" in open.node) open.node.open = false;
      open.node.remove();
      return true;
    }

    // The clip under that name as the page has it now. A row drawn a poll ago
    // may be acting on a pin somebody else has since turned.
    clipNow(clip) {
      return (this.clips || []).find((each) => each.name === clip.name) || clip;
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
      const text = this._table()[key] || WORDS.en[key] || key;
      return text.replace(/\{(\w+)\}/g, (_, name) => (name in vars ? vars[name] : ""));
    }

    _table() {
      const language = this._language();
      return WORDS[language] || WORDS[language.split("-")[0]] || WORDS.en;
    }

    _language() {
      const hass = this._hass;
      return (hass && ((hass.locale && hass.locale.language) || hass.language)) || "en";
    }

    // One for one thing, the other for every other count, as the language
    // counts them.
    plural(key, count, vars = {}) {
      let kind = "other";
      try {
        kind = new Intl.PluralRules(this._language()).select(count);
      } catch (err) {
        /* a language Intl does not know counts like English here */
      }
      return this.t(`${key}_${kind === "one" ? "one" : "other"}`, vars);
    }

    // A number in the user's language: 2.3 where they write it so, 2,3 where
    // they do not.
    num(value, digits = 0) {
      try {
        return new Intl.NumberFormat(this._language(), {
          maximumFractionDigits: digits,
        }).format(value);
      } catch (err) {
        return String(value);
      }
    }

    // A size, in the step the integration itself counts in: retention.py reads
    // "keep at most N GB" as N * 1024**3, so the page counts the same way. A
    // page that said GiB while the limit meant 1024**3 would be pedantically
    // right and practically wrong -- the two numbers have to be the same one.
    size(bytes) {
      const steps = [
        ["size_gigabytes", 1024 ** 3],
        ["size_megabytes", 1024 ** 2],
        ["size_kilobytes", 1024],
      ];
      for (const [key, unit] of steps) {
        if (bytes >= unit) return this.t(key, { value: this.num(bytes / unit, 1) });
      }
      return this.t("size_bytes", { value: this.num(bytes, 0) });
    }

    duration(seconds) {
      const whole = Math.round(seconds);
      if (whole < 60) return this.t("duration_seconds", { seconds: this.num(whole, 0) });
      return this.t("duration_minutes", {
        minutes: this.num(Math.floor(whole / 60), 0),
        seconds: this.num(whole % 60, 0),
      });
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
      this._settingsAt = 0;
      // A camera is being opened, so whatever went wrong on the last one is
      // past. With no camera to open, nothing is past: the message from the
      // call that failed is the only thing the page has to say, and clearing
      // it here is how "Connection lost" became "no camera is set up yet".
      if (this.entry) this.problem = null;
      // Clips, lengths and signatures all belong to the camera that was open.
      this.clips = null;
      this.clipsProblem = null;
      this.durations.clear();
      this._signed.clear();
      this._clipsAt = 0;
      this.closePlayer();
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
      if (!entry || !this._hass || this._gone) return;
      const ticket = ++this._ticket;
      const id = entry.entry_id;
      if (this._currentTab().clips) this.refreshClips(false);
      // The settings are not only ours to change: another administrator, or
      // this one in another browser tab, moves them too. Read them again now
      // and then rather than once and for ever -- but not on every poll, which
      // would double the traffic for a dict that rarely moves.
      const stale = !this.settings || Date.now() - this._settingsAt >= SETTINGS_MS;
      try {
        const status = await this._hass.callWS({ type: `${DOMAIN}/status`, entry_id: id });
        const settings = stale
          ? await this._hass.callWS({ type: `${DOMAIN}/settings/get`, entry_id: id })
          : this.settings;
        // Another camera was chosen, or a newer answer is already in.
        if (entry !== this.entry || ticket !== this._ticket) return;
        this.status = status;
        this.settings = settings;
        if (stale) this._settingsAt = Date.now();
        this.problem = null;
      } catch (err) {
        if (entry !== this.entry) return;
        this.problem = (err && err.message) || String(err);
      }
      this._draw();
    }

    // The clip list, asked for at most every CLIPS_MS unless something just
    // changed it.
    async refreshClips(force) {
      const entry = this.entry;
      if (!entry || !this._hass) return;
      const now = Date.now();
      if (!force && now - this._clipsAt < CLIPS_MS) return;
      this._clipsAt = now;
      const ticket = ++this._clipsTicket;
      try {
        const clips = await this._hass.callWS({
          type: `${DOMAIN}/clips`,
          entry_id: entry.entry_id,
        });
        if (entry !== this.entry || ticket !== this._clipsTicket) return;
        this.clips = clips;
        this.clipsProblem = null;
      } catch (err) {
        if (entry !== this.entry || ticket !== this._clipsTicket) return;
        this.clipsProblem = (err && err.message) || String(err);
      }
      this._draw();
    }

    // Keeping and deleting: both only an administrator's to do, both followed
    // by a fresh list.
    async clipAction(action, payload) {
      const entry = this.entry;
      if (!entry || !this._hass) return;
      let problem = null;
      try {
        await this._hass.callWS({
          type: `${DOMAIN}/clips/${action}`,
          entry_id: entry.entry_id,
          ...payload,
        });
      } catch (err) {
        problem = (err && err.message) || String(err);
      }
      await this.refreshClips(true);
      // A list that came back fine does not answer a refusal: what was
      // refused is still what the page has to say. But a refresh that failed
      // has a word of its own, and a success here must not take it away --
      // the list on screen would then be stale with nothing said about it.
      if (entry !== this.entry || !problem) return;
      this.clipsProblem = problem;
      this._draw();
    }

    noteProblem(err) {
      this.clipsProblem = (err && err.message) || String(err);
      this._draw();
    }

    // Home Assistant's own question box, which loads itself when asked; the
    // browser's own as a last resort, so nothing is ever deleted unasked.
    async confirm({ title, text, confirmText, dismissText }) {
      try {
        if (window.loadCardHelpers) {
          const helpers = await window.loadCardHelpers();
          if (helpers && helpers.showConfirmationDialog) {
            return await helpers.showConfirmationDialog(this, {
              title,
              text,
              confirmText,
              dismissText,
              destructive: true,
            });
          }
        }
      } catch (err) {
        /* its dialog could not be had; the browser's own is asked below */
      }
      return window.confirm(text);
    }

    // The clip's own address, signed: /media is behind Home Assistant's
    // authentication, and neither a <video> nor a download sends a token.
    async signed(clip) {
      const known = this._signed.get(clip.name);
      if (known && known.until > Date.now()) return known.path;
      const answer = await this._hass.callWS({
        type: "auth/sign_path",
        path: clip.url,
        expires: SIGN_SECONDS,
      });
      const path = (answer && answer.path) || clip.url;
      // Let go of it a minute early rather than hand out one that just died.
      this._signed.set(clip.name, { path, until: Date.now() + (SIGN_SECONDS - 60) * 1000 });
      return path;
    }

    async download(clip) {
      let url;
      try {
        url = await this.signed(clip);
      } catch (err) {
        this.noteProblem(err);
        return;
      }
      const link = this.h("a", { href: url, download: clip.name.split("/").join("-") });
      this.shadowRoot.append(link);
      link.click();
      link.remove();
    }

    // Ask one file how long it runs. Asked once per clip, and only ever
    // answered by the file itself.
    probeDuration(clip, done) {
      if (this.durations.has(clip.name)) {
        done();
        return;
      }
      this.durations.set(clip.name, null); // asked for, nothing said yet
      this.signed(clip)
        .then((url) => {
          // The page went while the path was being signed: do not start a
          // read for a row that is not there any more.
          if (this._gone) {
            this.durations.delete(clip.name);
            return;
          }
          const probe = document.createElement("video");
          probe.preload = "metadata";
          probe.muted = true;
          this._probes.add(probe);
          let settled = false;
          const finish = (seconds) => {
            if (settled) return;
            settled = true;
            this._probes.delete(probe);
            this.durations.set(clip.name, seconds);
            probe.removeAttribute("src");
            probe.load();
            done();
          };
          probe.addEventListener("loadedmetadata", () => {
            const seconds = probe.duration;
            finish(Number.isFinite(seconds) && seconds > 0 ? seconds : null);
          });
          probe.addEventListener("error", () => finish(null));
          probe.src = url;
        })
        .catch((err) => {
          // The signature is what the probe, the player and the download all
          // need, so a failure here is not "a clip with no length": it is a
          // clip that cannot be reached, and it is said. Forgetting the entry
          // again matters -- left in place it would read as "asked and
          // answered", and no later row would ever try that clip again.
          this.durations.delete(clip.name);
          done();
          this.noteProblem(err);
        });
    }

    // The answer is the new settings, or the message the integration refused
    // them with -- never swallowed, it is the only thing that says why.
    async saveSettings(changes) {
      const entry = this.entry;
      if (!entry || !this._hass) return null;
      try {
        const settings = await this._hass.callWS({
          type: `${DOMAIN}/settings/set`,
          entry_id: entry.entry_id,
          changes,
        });
        if (entry === this.entry) this.setSettings(settings);
        return null;
      } catch (err) {
        return (err && err.message) || String(err);
      }
    }

    callCamera(service, data = {}) {
      const camera = this.entry && this.entry.camera;
      if (!camera) return;
      this.problem = null;
      // `record` answers only once the clip is done: do not wait, the poll tells.
      this._hass.callService(DOMAIN, service, data, { entity_id: camera }).catch((err) => {
        if (this._gone) return;
        this.problem = (err && err.message) || String(err);
        this._draw();
      });
      // One early look, so the state moves before the next poll -- and one
      // that is called off when the page goes, rather than firing at a
      // peephole whose page nobody is on.
      window.clearTimeout(this._wake);
      this._wake = window.setTimeout(() => {
        this._wake = null;
        this._refresh();
      }, 1000);
    }

    /* -- drawing -- */

    // The settings are an administrator's business, the way Home Assistant
    // leaves its own Settings out of the menu for everybody else.
    _tabs() {
      return TABS.filter((tab) => !tab.admin || this.isAdmin);
    }

    _currentTab() {
      const tabs = this._tabs();
      const path = (this.route && this.route.path) || "";
      // An address naming a tab this user may not open falls back to the first.
      return tabs.find((tab) => path === `/${tab.id}` || path.startsWith(`/${tab.id}/`)) || tabs[0];
    }

    _build() {
      const style = document.createElement("style");
      style.textContent = STYLE;
      this._body = this.h("div", { className: "body" });
      this._barKey = null;
      this._lit = null;
      this._links = [];
      this._native = !this.missing("hass-tabs-subpage");
      if (this._native) {
        // Home Assistant's own frame: bar, menu button, narrow layout, and
        // whatever the next release makes of them.
        const frame = document.createElement("hass-tabs-subpage");
        frame.append(this._body);
        this._bar = null;
        this._frame = frame;
        this.shadowRoot.replaceChildren(style, frame);
        return;
      }
      // It is not loaded, and nothing on the way to a custom panel loads it.
      // Mounting the page inside an element the browser does not know would
      // still show the content -- unknown elements render their children --
      // but with no bar at all, which leaves Recordings and Settings with no
      // way in. So the page wears a bar of its own, built out of what a cold
      // load does bring and dressed in the variables Home Assistant dresses
      // its own with. This is the degraded path, not the normal one.
      const bar = this.h("nav", { className: "tabbar" });
      // Where the menu button goes when there is one to show. Empty is the
      // ordinary case on a desktop, and the style makes an empty one take up
      // no room.
      const menu = this.h("div", { className: "menu-slot" });
      const frame = this.h(
        "div",
        { className: "frame" },
        this.h("div", { className: "toolbar" }, menu, bar),
        this.h("div", { className: "content" }, this._body),
      );
      this._bar = bar;
      this._menu = menu;
      this._frame = frame;
      this.shadowRoot.replaceChildren(style, frame);
    }

    // Home Assistant's own menu button comes with its frame; this is the one
    // the page draws when it has to draw the frame itself. `hass-toggle-menu`
    // is the event Home Assistant's button fires and its main layout listens
    // for -- without it, a narrow screen has no way back to the sidebar.
    //
    // Shown under the condition ha-menu-button shows itself, all three parts
    // of it: not in kiosk mode, not inside a companion app that draws the
    // sidebar itself, and either narrow or a sidebar the user keeps hidden.
    // A desktop with the sidebar docked has no menu button on any other page,
    // and in the phone app Home Assistant hides its own because the app
    // supplies one -- the narrow phone app being exactly where this page is
    // most used, and exactly where a second hamburger would show. The
    // optional steps are what keep an installation without any of this
    // answering as before.
    _wantsMenu() {
      const hass = this._hass;
      if (!hass || hass.kioskMode) return false;
      if (hass.auth?.external?.config?.hasSidebar === true) return false;
      return !!(this.narrow || hass.dockedSidebar === "always_hidden");
    }

    _menuButton() {
      const plain = this.missing("ha-icon-button");
      const button = this.h(plain ? "button" : "ha-icon-button", { className: "menu" });
      button.label = this.t("menu");
      if (plain) button.textContent = this.t("menu");
      else button.path = ICON_MENU;
      button.addEventListener("click", () => {
        this.dispatchEvent(new CustomEvent("hass-toggle-menu", { bubbles: true, composed: true }));
      });
      return button;
    }

    // What is drawn around a tab, and which tab the bar lights up. The bar
    // itself is made again only when it would come out different: a poll
    // arrives every three seconds, and neither our links nor Home Assistant's
    // should be remade for news that has nothing to do with them.
    _dress(tab) {
      const tabs = this._tabs();
      const here = `${BASE_PATH}/${tab.id}`;
      if (!this._native) this._frame.className = this.narrow ? "frame narrow" : "frame";
      const key = [
        this._language(),
        this.narrow ? "narrow" : "wide",
        this._wantsMenu() ? "menu" : "nomenu",
        ...tabs.map((each) => each.id),
      ].join("|");
      if (this._barKey !== key) {
        this._barKey = key;
        const pages = tabs.map((each) => ({
          path: `${BASE_PATH}/${each.id}`,
          name: this.t(each.labelKey),
          iconPath: each.icon,
        }));
        if (this._native) {
          // Neither `hass` nor `narrow` is read any more: the element takes
          // the language, the config and the viewport from Home Assistant's
          // own contexts. `mainPage` is what puts the menu button in the bar.
          this._frame.mainPage = true;
          this._frame.tabs = pages;
        } else {
          this._bar.setAttribute("aria-label", this.t("tabs_label"));
          this._menu.replaceChildren(...(this._wantsMenu() ? [this._menuButton()] : []));
          this._links = pages.map((page) => this._tabLink(page));
          this._bar.replaceChildren(...this._links);
        }
      }

      // Which one is lit, said apart from the building of them. Nothing is
      // replaced to say it, so a link just opened with the keyboard keeps the
      // focus -- as the anchors in Home Assistant's own bar do.
      if (this._lit === here) return;
      this._lit = here;
      if (this._native) {
        // The bar highlights from the route; say which tab is current even
        // when the address names none yet.
        this._frame.route = { prefix: BASE_PATH, path: `/${tab.id}` };
        return;
      }
      for (const link of this._links) {
        if (link._path === here) link.setAttribute("aria-current", "page");
        else link.removeAttribute("aria-current");
      }
    }

    // One tab of our own bar: a real link, so it can be opened in a new tab or
    // copied, with the same icon the native bar would have drawn.
    _tabLink(page) {
      const link = this.h("a", { className: "tab-link", href: page.path });
      // Kept as its own property: in a browser `a.href` reads back as a whole
      // address, which is not what the bar compares against.
      link._path = page.path;
      if (page.iconPath && !this.missing("ha-svg-icon")) {
        const icon = this.h("ha-svg-icon");
        icon.path = page.iconPath;
        link.append(icon);
      }
      const name = this.h("span", { className: "tab-name" });
      name.textContent = page.name;
      link.append(name);
      link.addEventListener("click", (ev) => this._go(page.path, ev));
      return link;
    }

    // An address that names a tab this user may not open shows the first tab
    // instead -- so the address is put right, rather than left saying
    // "/settings" over a page that is Live. Written in place and with nothing
    // told: nothing navigated, the address was simply wrong. An address that
    // names no tab at all is left alone; it is not wrong, only short.
    _canonical(tab) {
      const path = (this.route && this.route.path) || "";
      if (!path || path === `/${tab.id}` || path.startsWith(`/${tab.id}/`)) return;
      const want = `${BASE_PATH}/${tab.id}`;
      if (window.location.pathname === want) return;
      window.history.replaceState(window.history.state, "", want);
    }

    // What Home Assistant's own tabs do with a click: write the address, then
    // tell the router. A click with a modifier is left to the browser, so the
    // link stays a link. The panel is not in an iframe (embed_iframe is off),
    // so this window is the one the router listens on.
    _go(path, ev) {
      if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey) return;
      ev.preventDefault();
      // Replace rather than push, as Home Assistant's own bar does: a bar is
      // one page, and Back should leave it rather than walk back along it.
      window.history.replaceState(window.history.state, "", path);
      window.dispatchEvent(
        new CustomEvent("location-changed", {
          detail: { replace: true },
          bubbles: true,
          composed: true,
        }),
      );
    }

    // Ask Home Assistant to load its elements, then wait (not for ever) until
    // they are defined: waiting alone loads nothing, and a cold load of this
    // address may not have pulled them in. loadCardHelpers is the hook Home
    // Assistant gives custom cards for exactly that.
    _whenReady(needs, tab) {
      // Said every time, not only on the first draw: switching to a tab whose
      // elements are not loaded yet must not leave the tab before it on
      // screen, frozen and without a word.
      this._sayLoading(tab);
      if (this._waiting) return;
      this._waiting = true;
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

    _sayLoading(tab) {
      if (this._loading === tab.id) return;
      this._loading = tab.id;
      // This is the other way a tab leaves the screen, and it drops the
      // content without going through the stale branch -- so what the old tab
      // left running has to be stopped here, or it is never stopped at all: a
      // clip would go on playing behind "Loading…", and every first visit to a
      // tab would leak the row observer of the one before it.
      this._release();
      const note = this.h("p", { className: "loading" });
      note.textContent = this.t("loading");
      if (this._frame && this._body) {
        // The frame stays, so the bar follows the tab that is being opened.
        this._dress(tab);
        this._body.replaceChildren(note);
        this._shown = null;
        return;
      }
      // Plain text, which needs no element: never a blank page.
      const style = document.createElement("style");
      style.textContent = STYLE;
      this.shadowRoot.replaceChildren(style, note);
    }

    // Run the loaders that bring something still wanted. loadCardHelpers is
    // the hook Home Assistant gives custom cards for exactly this; the rest
    // is LOADERS, up by the tabs, where a new tab's needs can be added to it.
    async _force(needs) {
      const want = needs.filter((name) => !customElements.get(name));
      if (!want.length || !window.loadCardHelpers) return;
      let helpers;
      try {
        helpers = await window.loadCardHelpers();
      } catch (err) {
        return; // the wait has its own limit, and the page says what is missing
      }
      for (const loader of LOADERS) {
        if (!want.some((name) => loader.brings.includes(name))) continue;
        try {
          await loader.load(this, helpers);
        } catch (err) {
          /* a chain that no longer reaches it: the page says what is missing */
        }
      }
    }

    _draw() {
      // The page is gone. An answer that was already in flight when the user
      // left must not draw on a detached element -- and must not reach
      // _canonical, which writes the browser's address: a dashboard on screen
      // under the Imou page's address is wrong in the bookmark, the refresh
      // and the share alike.
      if (this._gone || !this._hass) return;
      // Something the page had drawn around has turned up after all: build it
      // all again, so Home Assistant's own frame takes over from ours.
      if (this._late) {
        this._late = false;
        this._release();
        this._frame = null;
        this._bar = null;
        this._body = null;
        this._shown = null;
      }
      const tab = this._currentTab();
      const needs = [...FRAME_NEEDS, ...(tab.needs || [])];
      if (needs.some((name) => !this._settled.has(name))) {
        this._whenReady(needs, tab);
        return;
      }
      this._loading = null;
      if (!this._frame) this._build();
      this._dress(tab);
      this._canonical(tab);
      // ha-select turned up: the camera picker gets the native control, where
      // it stands. Nothing else is touched, so whatever the user was in the
      // middle of typing on the tab below is still there.
      if (this._pickerLate) {
        this._pickerLate = false;
        this._swapPicker();
      }

      const body = this._body;
      // Only a tab that is nothing without a camera is stopped by a missing
      // one: turning the camera entity off is one click in Home Assistant,
      // and it must not take the clips already recorded with it -- nor the
      // settings, which are where recording is turned off in the first place.
      const note = !this.entries
        ? { type: "info", text: this.t("loading") }
        : !this.entry
          ? this.problem
            ? { type: "error", text: this.t("error", { message: this.problem }) }
            : { type: "info", text: this.t("no_entries") }
          : tab.needsCamera && !this.entry.camera
            ? { type: "warning", text: this.t("no_camera") }
            : null;
      if (note) {
        // Redrawn only when it says something else: a poll that brought the
        // same bad news must not swap the camera buttons out from under a
        // finger reaching for them.
        const key = `${note.type}|${note.text}|${this.entry ? this.entry.entry_id : ""}`;
        if (this._note !== key) {
          this._note = key;
          this._release();
          const alert = this.h("ha-alert");
          alert.alertType = note.type;
          alert.textContent = note.text;
          // The other camera may well have one: leave the way to it open.
          const several = this.entry && this.entries.length > 1;
          body.replaceChildren(...(several ? [this._picker(), alert] : [alert]));
        }
        this._shown = null;
        return;
      }
      this._note = null;

      const stale = !this._shown || this._shown.tab !== tab.id || this._shown.entry !== this.entry.entry_id;
      if (stale) {
        // What is on screen is about to go: stop whatever it left running.
        this._release();
        const content = tab.render(this);
        body.replaceChildren(...(this.entries.length > 1 ? [this._picker(), content] : [content]));
        this._shown = { tab: tab.id, entry: this.entry.entry_id, content };
      }
      if (tab.update) tab.update(this._shown.content, this);
    }

    // Put the camera picker back where the old one stands, whatever it is
    // standing next to.
    _swapPicker() {
      if (!this._body || !this.entry || !this.entries || this.entries.length < 2) return;
      const old = this._body.querySelector(".picker-group") || this._body.querySelector(".picker");
      if (old) old.replaceWith(this._picker());
    }

    // One picker for every tab: whichever is open follows the camera.
    _picker() {
      const choose = (value) => {
        if (!value || value === this.entry.entry_id) return;
        this._select(value);
        this._draw();
      };
      const choices = this.entries.map((e) => ({ value: e.entry_id, label: e.title }));

      if (!this.missing("ha-select")) {
        const picker = this.h("ha-select", { className: "picker" });
        picker.label = this.t("camera");
        picker.options = choices;
        picker.value = this.entry.entry_id;
        picker.addEventListener("selected", (ev) => {
          ev.stopPropagation();
          choose((ev.detail && ev.detail.value) || ev.target.value);
        });
        // The menu's own "closed" must not be taken for something around it closing.
        picker.addEventListener("closed", (ev) => ev.stopPropagation());
        return picker;
      }

      // ha-select is not loaded on the way to this page. An undefined
      // <ha-select> is not a control at all: the browser paints the camera
      // names as plain text and nothing switches, with nothing said about it.
      // Buttons are plainer and they work -- and this is the one way to the
      // other camera, for its clips and its settings as much as its picture.
      const label = this.h("div", { className: "picker-label" });
      label.textContent = this.t("camera");
      const row = this.h("div", { className: "picker-choices" });
      for (const choice of choices) {
        const current = choice.value === this.entry.entry_id;
        const button = this.h("ha-button");
        button.setAttribute("appearance", current ? "accent" : "outlined");
        button.ariaPressed = current ? "true" : "false";
        button.textContent = choice.label;
        button.addEventListener("click", () => choose(choice.value));
        row.append(button);
      }
      return this.h("div", { className: "picker-group" }, label, row);
    }
  }

  ImouVd1Panel.TABS = TABS;

  if (!customElements.get("imou-vd1-panel")) {
    customElements.define("imou-vd1-panel", ImouVd1Panel);
  }
})();
