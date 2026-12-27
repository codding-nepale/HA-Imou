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
  // How far down the bar may be dragged by hand. Below this the detector
  // starts answering about the corridor rather than about a face: measured
  // at one door, 0.3 was where boxes began appearing on 39 pictures of 144
  // in which nothing readable stood.
  const FACE_THRESHOLD_FLOOR = 0.3;
  // What SFace aligns a face to. A face smaller than this was
  // enlarged to reach it, and the page says so beside the score.
  const FACE_ALIGNS_TO = 112;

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
  // mdiFaceRecognition
  const ICON_FACES =
    "M9,11.75A1.25,1.25 0 0,0 7.75,13A1.25,1.25 0 0,0 9,14.25A1.25,1.25 0 0,0 10.25,13A1.25,1.25 0 0,0 9,11.75M15,11.75A1.25,1.25 0 0,0 13.75,13A1.25,1.25 0 0,0 15,14.25A1.25,1.25 0 0,0 16.25,13A1.25,1.25 0 0,0 15,11.75M12,2A10,10 0 0,0 2,12A10,10 0 0,0 12,22A10,10 0 0,0 22,12A10,10 0 0,0 12,2M12,20A8,8 0 0,1 4,12C3.97,11.71 3.97,11.43 4,11.14C6.38,10.1 8.27,8.17 9.26,5.77C11.13,8.42 14.17,10 17.42,10C18.18,10 18.93,9.91 19.67,9.74C20.92,14 18.5,18.43 14.26,19.67C13.5,19.89 12.76,20 12,20M0,2A2,2 0 0,1 2,0H6V2H2V6H0V2M24,22A2,2 0 0,1 22,24H18V22H22V18H24V22M2,24A2,2 0 0,1 0,22V18H2V22H6V24H2M22,0A2,2 0 0,1 24,2V6H22V2H18V0H22Z";
  // mdiMenu -- only our own bar needs it; Home Assistant's frame brings its own.
  const ICON_MENU = "M3,6H21V8H3V6M3,11H21V13H3V11M3,16H21V18H3V16Z";

  /* -- words --------------------------------------------------------------
   *
   * The page's words live where the rest of the integration's words live: a
   * "panel" section of strings.json, translated beside the config flow's and
   * the entities' in translations/<language>.json. Home Assistant serves it
   * to the browser itself -- frontend/get_translations takes its category as
   * a free string, the backend builds resources out of whatever sections a
   * file holds, and it lays English underneath whatever the chosen language
   * leaves out. Adding a language is adding wording to a file there, and
   * nothing in this file has to change for it.
   *
   * FLOOR is not that, and is not the source of truth. It is a copy of the
   * English, kept for the three moments there is no answer to speak from:
   * before one arrives, if the websocket refuses one, and if one arrives
   * with a key missing. It is written as plain JSON so that a test can read
   * it back and hold it against en.json word for word -- wording is changed
   * in strings.json and en.json, and this follows.
   *
   * Two things about the wording that JSON itself has nowhere to say:
   *  - `tabs_label` is what Home Assistant calls its own tab bar to a screen
   *    reader, and is a label rather than anything on the screen.
   *  - the "two and a half hours" in `set_continuous_cost_unknown` and
   *    `set_hold_ready_cost_unknown` is not a figure of speech: it is
   *    MIN_OBSERVATIONS * MIN_AWAKE_SECONDS out of estimate.py, which is the
   *    only place those gates live. Tighten them there and those sentences,
   *    in every language that has them, have to follow.
   */
  const FLOOR = {
    "tab_live": "Live",
    "tab_recordings": "Recordings",
    "tab_settings": "Settings",
    "tabs_label": "Pages",
    "menu": "Open the menu",
    "camera": "Camera",
    "no_entries": "No Imou camera is set up yet.",
    "no_camera": "This entry has no camera entity.",
    "loading": "Loading…",
    "recording": "Recording",
    "since": "Since {time}",
    "idle": "Not recording",
    "last_motion": "Last motion {time}",
    "no_motion": "No motion seen since Home Assistant started",
    "prepare": "Get ready",
    "prepare_hint": "Wakes the peephole so the picture appears sooner.",
    "record": "Record {seconds} s",
    "stop": "Stop recording",
    "error": "Something went wrong: {message}",
    "last_error": "The last recording failed on {time}: {message}",
    "unavailable": "Home Assistant did not load “{name}”, so this part cannot be shown. Reload the page or open a dashboard first.",
    "clips_total_one": "{count} clip, {size}",
    "clips_total_other": "{count} clips, {size}",
    "no_clips": "Nothing has been recorded yet.",
    "clips_read_only": "Only an administrator can keep or delete a clip.",
    "clip_meta": "{size} · {duration}",
    "clip_title": "Clip of {time}",
    "play": "Play",
    "download": "Download",
    "keep": "Keep this clip",
    "unkeep": "Stop keeping this clip",
    "delete": "Delete",
    "cancel": "Cancel",
    "delete_title": "Delete this clip?",
    "delete_text": "The clip of {time}, {size}, will be deleted from the disk. This cannot be undone.",
    "size_bytes": "{value} B",
    "size_kilobytes": "{value} kB",
    "size_megabytes": "{value} MB",
    "size_gigabytes": "{value} GB",
    "duration_seconds": "{seconds} s",
    "duration_minutes": "{minutes} min {seconds} s",
    "save": "Save",
    "saved": "Settings saved.",
    "set_enabled": "Record by itself",
    "set_enabled_hint": "Records a clip when the trigger below reaches its state.",
    "set_trigger_entity": "Trigger",
    "set_trigger_entity_hint": "What is watched to start a recording.",
    "set_trigger_to": "Trigger state",
    "set_trigger_to_hint": "The state it has to reach.",
    "set_skip_entity": "Skip while",
    "set_skip_entity_hint": "What cancels or prevents a recording — someone already at the peephole, for instance.",
    "set_skip_when": "Skip state",
    "set_skip_when_hint": "The state in which nothing is recorded.",
    "set_clip_seconds": "Clip length",
    "set_clip_seconds_hint": "How long a clip lasts when nothing asks for another length.",
    "set_continuous": "Record continuously",
    "set_continuous_hint": "Records one file after another instead of a single clip.",
    "set_continuous_cost": "Records one file after another and keeps the peephole awake. An hour awake has been seen to cost about {low} to {high} % of the battery, whatever it is that holds it awake.",
    "set_continuous_cost_unknown": "Records one file after another and keeps the peephole awake. What that costs has not been measured on this peephole: the battery only moves in whole percent, so a figure needs about two and a half hours awake, in stretches of half an hour or more. Short clips never add up to that, so for ordinary use this stays unmeasured.",
    "set_segment_seconds": "Segment length",
    "set_segment_seconds_hint": "How long each file lasts while recording continuously.",
    "set_hold_ready": "Hold ready",
    "set_hold_ready_hint": "Keeps the peephole awake so a recording starts at once.",
    "set_hold_ready_cost": "Keeps the peephole awake so a recording starts at once. An hour awake has been seen to cost about {low} to {high} % of the battery, whatever it is that holds it awake.",
    "set_hold_ready_cost_unknown": "Keeps the peephole awake so a recording starts at once. What that costs has not been measured on this peephole: the battery only moves in whole percent, so a figure needs about two and a half hours awake, in stretches of half an hour or more. Short clips never add up to that, so for ordinary use this stays unmeasured.",
    "set_keep_days": "Keep clips for",
    "set_keep_days_hint": "A clip older than this goes, unless it is one of the kept ones.",
    "set_keep_gigabytes": "Keep at most",
    "set_keep_gigabytes_hint": "Once the clips take more room than this, the oldest go first; the kept ones stay.",
    "unit_seconds": "s",
    "unit_days": "days",
    "unit_gigabytes": "GB",
    "unit_percent": "%",
    "set_face_enabled": "Face recognition (experimental)",
    "set_face_enabled_hint": "Nothing happens yet: the engine is here, the part that runs it on a picture is not. These settings are kept so that what you choose now survives the release that starts using them.",
    "set_face_certain": "Recognised outright above",
    "set_face_certain_hint": "A match at least this good is taken as the person, with no question asked. Provisional until the thresholds are measured at your own door.",
    "set_face_doubt": "Worth asking about above",
    "set_face_doubt_hint": "Between this and the figure above, a face is plausible and not certain, and that is when you get asked. It must stay below it, or there is no band left to ask about.",
    "set_face_accept_undetermined": "Accept an undetermined liveness",
    "set_face_accept_undetermined_hint": "A person's sensor normally waits for a face judged alive. At night, in infrared, that judgement often cannot be made at all — switch this on if the refusals cost you more than the risk.",
    "set_face_debug": "Add a face debug camera",
    "set_face_debug_hint": "A separate diagnostic camera for working out why a face is missed or mistaken. Boxes, the verdict and the name are drawn on its picture and on no other, so whatever takes its picture takes the name along. Nothing is drawn on it yet, as nothing runs the recogniser so far. Switching this reloads the integration: the live view blinks and a recording in progress stops.",
    "set_steady_light": "Lift the veil a strong light leaves",
    "set_steady_light_hint": "A bright light in view — a ceiling lamp, a street light, daylight at the end of a corridor — scatters inside the lens and lays a grey floor over the whole picture: nothing in it is truly dark any more, and walls, floor and people dissolve into it. This stretches what is left back over the scale, live. It cannot bring back what is already burnt to white, and it costs processor time: a third more for the assistants' encoder, over two thirds more for the live one, measured. Leave it off on a small machine.",
    "tab_faces": "Faces",
    "addon_title": "Recognition engine",
    "addon_what": "Face recognition can run in an add-on of its own, on a Debian container: 19.9 times faster on the face detector, and a 6.5-second look at the door falls from 27 seconds of thinking to 2.5. It downloads about 78 MB and holds about 238 MB of memory instead of 134 while it runs. Without it everything works just the same, on the slower engine inside Home Assistant.",
    "addon_install": "Install the faster engine",
    "addon_working": "Downloading and starting it. This takes a few minutes.",
    "addon_running": "The faster engine is installed and running.",
    "addon_failed": "It could not be installed; the reason is in Home Assistant's log. Face recognition goes on working on the slower engine.",
    "addon_manual": "The add-on store would not take this repository on our word. Add it yourself, once: Settings, Add-ons, Add-on store, the three-dot menu, Repositories — and paste this address: {repository}",
    "faces_where": "Faces are kept on this machine, under Home Assistant's own configuration folder, and nothing about them is ever sent anywhere. Both the photograph and the measurements taken from it are kept: the photograph so that everybody can be enrolled again by themselves when the models change, and so that you can see what you are about to delete.",
    "cal_title": "Calibration",
    "cal_none": "Not calibrated. The detector is using the figure its model was shipped with, 0.90, chosen for portraits facing a camera in good light. At a door that misses most of what walks up to it.",
    "cal_start": "Calibrate",
    "cal_again": "Calibrate again",
    "cal_cost": "It takes about two minutes, wakes the peephole twice, and someone has to stand at the door.",
    "cal_near_ask": "Stand in front of the peephole and look at the lens. Stay still until this says it is done.",
    "cal_far_ask": "Now walk to the far end of the corridor and stay there. Do not leave: the measurement needs you visible but too far away for your face to be read.",
    "cal_go": "I am there",
    "cal_working": "Watching the door and measuring. Do not move away.",
    "cal_near_done": "Measured {frames} pictures close up.",
    "cal_near_blank": "Measured {frames} pictures close up, and found no face in any of them. Going on is unlikely to help: check the corridor light and start again.",
    "cal_result": "Threshold {threshold}, at {size} px.",
    "cal_seen": "The face was seen on {seen} of {near} pictures where you stood at the door, and nothing at all was raised on {far} pictures where you stood at the far end.",
    "cal_refused": "Nothing was measured that could be trusted, so nothing has been changed. {why}",
    "cal_accept": "Keep this",
    "cal_retry": "Start again",
    "cal_measured": "Measured at your door on {at}.",
    "cal_by_hand": "Set by hand. Nothing was measured for this figure.",
    "cal_how_far_ask": "While you are here: how far away were the two stands? A metre stick, a count of floor tiles, the corridor measured once with a tape. Nothing is taken again — the eyes were measured with every face found on the way.",
    "cal_how_far_near": "At the door (m)",
    "cal_how_far_far": "At the far end (m)",
    "cal_how_far_go": "Fit the distance",
    "cal_how_far_done": "Fitted from {near} m and {far} m: {focal} px at a metre, missing by {residual}. The distance sensor will be offered once this measurement is kept.",
    "cal_how_far_refused": "No distance could be fitted from those two stands: {why}",
    "cal_how_far_forget": "Forget the distance",
    "cal_distance_measured": "Distance fitted at your door on {at}.",
    "cal_threshold": "Threshold",
    "cal_size": "Input size",
    "cal_size_note": "{size} px. The smaller costs a quarter of the larger and hands the recogniser the same face, because the picture it is cut from is the full-size one.",
    "cal_edit_warn": "Moving this by hand clears the measurement behind it.",
    "name_cal_title": "Naming",
    "name_cal_none": "How sure this door must be before it says a name has never been measured here. The two figures below come from the model's own benchmark, which was photographs rather than a corridor.",
    "name_cal_cost": "It reads this door's own clips and compares every face it finds with the people you have enrolled. A few minutes, and nobody has to stand anywhere.",
    "name_cal_start": "Measure the naming",
    "name_cal_working": "Reading this door's clips and weighing every face against the people enrolled. A few minutes.",
    "name_cal_result": "A name from {certain}%, and a question from {doubt}%. {why}",
    "name_cal_refused": "Nothing could be measured, so nothing has been changed. {why}",
    "name_cal_measured": "Measured at your door on {at}.",
    "try_face": "Test the recogniser",
    "try_title": "What the recogniser made of this clip",
    "try_working": "Running the whole recogniser over this clip. A few seconds.",
    "try_close": "Close",
    "try_outcome_known_live": "{name} — known, and a living person.",
    "try_outcome_known_spoof": "A picture of {name}, not {name}. Not a living person.",
    "try_outcome_known_undetermined": "{name} — known. Whether they were really there could not be decided.",
    "try_outcome_stranger_live": "A living person nobody here knows.",
    "try_outcome_stranger_spoof": "A picture of somebody nobody here knows.",
    "try_outcome_stranger_undetermined": "Nobody here knows them, and whether they were there could not be decided.",
    "try_outcome_several": "People were there, but never one alone to be judged.",
    "try_outcome_nobody": "No face in this clip.",
    "try_resembles": "Closest enrolled face: {score}.",
    "try_face_small": "The face measured {px} px across, where the recogniser aligns to 112. Every score here comes from an enlarged crop. Measured at this door, that costs about 0.02 of resemblance — small, but it is not nothing.",
    "try_detail": "{frames} pictures weighed. {spread}.",
    "try_title_live": "The door, live",
    "live_go": "Watch the door live",
    "live_what": "What the recogniser sees at the door right now, with a box on every face. It runs for at least 30 seconds, and goes on while anything is moving. Only in always-on video.",
    "try_watching_live": "The door, live, with a box on every face the detector finds. It stops when nothing has moved for a while.",
    "try_judging_elsewhere": "Another clip is being judged right now. Judging holds the one engine the door itself uses, so it is done one at a time; open this clip again in a moment.",
    "try_judge": "Judge this clip",
    "try_judging": "Judging. This holds the engine the door uses, for about half a minute.",
    "try_watching": "The clip, with a box on every face the detector finds as it plays. The verdict below takes a few seconds longer.",
    "try_no_video": "The clip could not be replayed here. The verdict below is still coming.",
    "try_failed": "This clip could not be tried: {why}",
    "faces_models_ready": "The models are installed, so a photograph offered here is measured before it is kept.",
    "faces_models_missing": "The recognition models are not installed on this machine yet, so a photograph cannot be checked — and an unchecked photograph is not kept.",
    "faces_models_unreadable": "The recognition models are installed but cannot be opened, so a photograph cannot be checked — and an unchecked photograph is not kept.",
    "faces_not_live": "A photograph chosen from a file is not checked for being a living person: a file is a picture, whoever took it. Only a face standing at the peephole can be.",
    "faces_record_unreadable": "The record of who is enrolled could not be read, so this does not know who is on this machine — which is not the same as nobody being. Nothing has been deleted and nothing can be added until the record is put back, because saving over it would make the photographs already here look abandoned and they would be swept at the next restart.",
    "face_why_record_unreadable": "The record of who is enrolled could not be read, so nothing may be changed until it is put back.",
    "faces_wanted": "Face the camera, head level, eyes uncovered, in even light, with nobody else in the picture.",
    "faces_none": "Nobody is enrolled yet.",
    "faces_add_person": "Add a person",
    "faces_name": "Name",
    "faces_add": "Add",
    "faces_photos_one": "{count} photograph",
    "faces_photos_other": "{count} photographs",
    "faces_no_photos": "No photograph yet.",
    "faces_add_photo": "Add a photograph",
    "faces_checking": "Measuring the photograph…",
    "faces_photo_kept": "The photograph was kept.",
    "faces_photo_refused": "This photograph was not kept:",
    "faces_unreadable_file": "This browser could not read that file as a picture.",
    "faces_photo_missing": "Picture missing",
    "faces_remove_photo": "Remove this photograph",
    "faces_remove_person": "Remove this person",
    "faces_remove": "Remove",
    "faces_remove_photo_title": "Remove this photograph?",
    "faces_remove_photo_text": "The photograph and what was measured from it will be deleted from this machine. This cannot be undone.",
    "faces_remove_person_title": "Remove {name}?",
    "faces_remove_person_text_one": "{name}, {count} photograph and what was measured from it will be deleted from this machine. This cannot be undone.",
    "faces_remove_person_text_other": "{name}, {count} photographs and what was measured from them will be deleted from this machine. This cannot be undone.",
    "faces_reading": "{what}: {value}, which has to be {bar}",
    "faces_reading_band": "{what}: {value}, which has to be between {low} and {high}",
    "faces_unmeasured": "{what} could not be measured on this photograph at all.",
    "face_why_no_models": "The models are not installed, so nothing about this photograph could be checked. Nothing was kept.",
    "face_why_models_unreadable": "The models are installed but cannot be opened, so nothing about this photograph could be checked. Nothing was kept.",
    "face_why_engine_failed": "The models could not be run on this photograph, so nothing about it could be checked. Nothing was kept.",
    "face_why_not_an_image": "That file is not a picture.",
    "face_why_too_large": "That picture is too big to open safely.",
    "face_why_too_small": "That picture is too small to hold a face.",
    "face_why_image_too_big": "That picture is too heavy to send. Choose a smaller one.",
    "face_why_not_an_id": "The page asked about somebody it no longer knows. Reload it.",
    "face_why_name_blank": "A person needs a name.",
    "face_why_name_too_long": "That name is too long.",
    "face_why_name_unprintable": "That name carries characters that cannot be shown.",
    "face_why_too_many_people": "As many people are enrolled as this keeps.",
    "face_why_too_many_photos": "There are as many photographs of this person as this keeps.",
    "face_why_one_face": "There has to be exactly one face in the photograph — not none, and nobody standing behind.",
    "face_check_one_face": "How many faces there are",
    "face_why_in_frame": "The face runs off the edge of the photograph. Frame the whole head.",
    "face_check_in_frame": "Whether the whole face is in the picture",
    "face_why_size": "The face is too small to read. Come closer, or use a photograph taken closer.",
    "face_check_size": "How wide the face is",
    "face_why_turn": "The head is turned too far to one side. Face the camera.",
    "face_check_turn": "How far the head is turned",
    "face_why_tilt": "The head is leaning too far. Hold it level.",
    "face_check_tilt": "How far the head leans",
    "face_why_sharp": "The face is blurred. Hold still, and choose a photograph in focus.",
    "face_check_sharp": "How sharp the face is",
    "face_why_lit": "The face is too dark or too bright. Light it better and try again.",
    "face_check_lit": "How light the face is",
    "face_why_even": "The face is lit from one side only. Put some light on the other side.",
    "face_check_even": "How evenly the light falls",
    "face_why_eyes": "The eyes cannot be made out. Take off dark glasses, and anything shadowing them.",
    "face_check_eyes": "How much can be seen of the eyes",
    "face_why_mouth": "The mouth cannot be made out. Take off a mask or a scarf.",
    "face_check_mouth": "How much can be seen of the mouth",
    "face_why_agrees": "This does not look like the person already enrolled under that name. Add it to the right person, or take it again.",
    "face_check_agrees": "How much it resembles the same person",
    "try_name_title": "Give this face a name",
    "try_name_why": "A face the peephole took is the sample it will be compared against every day: this lens, this height, this corridor's light. A photograph from a phone is none of those.",
    "try_name_which": "Who is this?",
    "try_name_keep": "Keep this face",
    "try_name_working": "Keeping it…",
    "try_name_kept": "Kept. This face is now one of the samples that person is recognised by.",
    "try_name_nobody": "Add the person on the Faces tab first, then try this clip again.",
    "face_why_sighting_gone": "This face is no longer being held: it is kept only while the answer it belongs to is on screen. Try the clip again and name the face from the new answer.",
    "face_why_spoof": "The engine called this a picture held up to the lens rather than somebody standing there. It is never kept as anybody's face: a fake kept is a key cut for whoever held it up.",
    "face_why_unbound": "This run never settled on one face — a gap in the track, or more than one person in shot — so there is nothing here that can honestly be given a name.",
    "face_why_same_sighting": "The frame fetched back out of the recording does not carry the face that was judged. Nothing was kept.",
    "face_check_same_sighting": "How much the frame kept resembles the face that was judged"
  };

  // The one message the page sends for its words, written whole so that the
  // test which hands it to Home Assistant's own schema is reading the very
  // message the page sends.
  function wordsRequest(language) {
    return { type: "frontend/get_translations", language, category: "panel", integration: DOMAIN };
  }

  // What Home Assistant flattens that section's keys to on the way out.
  const WORDS_PREFIX = `component.${DOMAIN}.panel.`;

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

  /* -- the recogniser, tried on a clip --------------------------------------
   *
   * The debug camera's other half. That one draws what the engine makes of
   * somebody at the door; this draws what it would have made of somebody in
   * a recording -- the same engine, the same drawing, from the same module,
   * so that one algorithm is never looked at through two pictures.
   */
  async function watchLive(panel) {
    return tryFace(panel, null);
  }

  async function tryFace(panel, clip) {
    const { h, t } = panel;
    const body = h("div", { className: "try-body" });
    body.append(h("div", { className: "cal-line", textContent: t("try_working") }));
    const close = h("ha-button", {}, t("try_close"));
    const dialog = h(
      "ha-dialog",
      { open: true, heading: t(clip ? "try_title" : "try_title_live") },
      body,
      Object.assign(close, { slot: "primaryAction" }),
    );
    // Closing has to stop the video, not merely hide it. A removed
    // `<img>` whose source is still a stream can leave the connection
    // open, and the far end goes on decoding, detecting and drawing for
    // a page nobody is looking at -- which was how watching a clip and
    // leaving left the engine busy for the next person at the door.
    //
    // **And "closing" is not only the cross.** A tab put in the
    // background, a page navigated away from, the panel left for another
    // one: none of them press anything, and all of them mean nobody is
    // watching. So the same stop is registered for each.
    const stop = () => {
      for (const node of body.querySelectorAll("img.try-live")) {
        node.removeAttribute("src");
        node.remove();
      }
      panel.streams.delete(stop);
      if (dialog.parentNode) dialog.remove();
    };
    panel.streams.add(stop);
    close.addEventListener("click", stop);
    dialog.addEventListener("closed", stop);
    document.body.append(dialog);

    // The names, so a face can be given one without leaving the dialog.
    panel.refreshPeople(false).catch(() => {});

    // The clip, playing, with a box drawn on every face as the engine
    // finds them -- before the verdict, which takes seconds. Waiting in
    // front of a line of text was the complaint this answers.
    try {
      const where = await panel._hass.callWS({
        type: `${DOMAIN}/face/watch`,
        entry_id: panel.entry.entry_id,
        // No name is the door itself, live.
        ...(clip ? { name: clip.name } : {}),
      });
      if (!dialog.parentNode) return;
      body.textContent = "";
      body.append(
        h("img", { className: "try-live", alt: "", src: where.url }),
        h("div", {
          className: "cal-note",
          textContent: t(clip ? "try_watching" : "try_watching_live"),
        }),
      );
    } catch (err) {
      // No replay is a reason to say so, not a reason to stop: the
      // verdict below is the answer and it is still coming.
      body.append(
        h("div", { className: "cal-note", textContent: t("try_no_video") }),
      );
    }

    // **The verdict comes on its own, and only ever one at a time.**
    // Judging holds the one engine the door uses for the better part of
    // half a minute, and closing a window does not stop it: Home
    // Assistant drops a command only when the connection itself goes. So
    // two windows and two openings was all it took to be told the worker
    // was busy -- and for a visitor at the door behind them to be turned
    // away. A page-wide latch is the whole fix: the second window waits
    // its turn instead of queueing behind the first.
    const said = h("div", { className: "cal-note" });
    body.append(said);
    if (panel.judging) {
      said.textContent = t("try_judging_elsewhere");
      return;
    }
    panel.judging = true;
    said.textContent = t("try_judging");
    let found = null;
    let problem = null;
    try {
      found = await panel._hass.callWS({
        type: `${DOMAIN}/face/try`,
        entry_id: panel.entry.entry_id,
        name: clip.name,
      });
    } catch (err) {
      problem = (err && err.message) || String(err);
    } finally {
      panel.judging = false;
    }
    if (!dialog.parentNode) return; // closed while it ran
    said.remove();
    body.append(
      problem
        ? h("ha-alert", {
            alertType: "error",
            textContent: t("try_failed", { why: problem }),
          })
        : h("div", {}, ...tryResult(panel, found)),
    );
  }

  // What the answer looks like, laid out. The outcome first and in its own
  // words -- "a picture of maman, not maman" must never read like "maman".
  function tryResult(panel, found) {
    const { h, t } = panel;
    const shown = [];
    if (found.picture) {
      shown.push(
        h("img", {
          className: "try-shot",
          alt: "",
          src: `data:image/jpeg;base64,${found.picture}`,
        }),
      );
    }
    const name = found.person || found.maybe_person || "";
    shown.push(
      h("div", {
        className: found.outcome === "known_spoof" ? "try-outcome alarming" : "try-outcome",
        textContent: t(`try_outcome_${found.outcome}`, { name }),
      }),
      h("div", {
        className: "cal-note",
        textContent: t("try_resembles", { score: panel.num(found.resembles, 2) }),
      }),
      ...(found.face_px && found.face_px < FACE_ALIGNS_TO
        ? [
            h("div", {
              className: "cal-note",
              textContent: t("try_face_small", {
                px: panel.num(found.face_px, 0),
              }),
            }),
          ]
        : []),
      h("div", {
        className: "cal-note",
        textContent: t("try_detail", {
          frames: panel.num(found.frames, 0),
          spread: found.spread || "",
        }),
      }),
      // Said every time. The one thing nobody must conclude from a clip is
      // that the liveness layer is broken.
      h("ha-alert", { alertType: "info", textContent: found.caveat || "" }),
      h("div", { className: "cal-note", textContent: found.why || "" }),
    );
    for (const [what, said] of Object.entries(found.words || {})) {
      shown.push(h("div", { className: "cal-note", textContent: `${what}: ${said}` }));
    }
    if (found.sighting) shown.push(nameTheFace(panel, found));
    return shown;
  }

  // Giving the face a name.
  //
  // This is the sample worth having: this lens, this angle, this corridor's
  // light. A photograph from a phone is a different camera at a different
  // height, and it cannot be checked for being a living person at all.
  //
  // The picture itself never comes to the page. What the page holds is a
  // token; the frame stays in Home Assistant, at the recording's own size,
  // and is enrolled from there.
  function nameTheFace(panel, found) {
    const { h, t } = panel;
    const people = (panel.people || []).filter((one) => one && one.id);
    const box = h("div", { className: "try-name" });
    if (!people.length) {
      box.append(h("div", { className: "cal-note", textContent: t("try_name_nobody") }));
      return box;
    }
    const pick = h("ha-select", { label: t("try_name_which") });
    for (const one of people) {
      pick.append(h("mwc-list-item", { value: one.id }, one.name || one.id));
    }
    const said = h("div", { className: "cal-note" });
    const keep = h("ha-button", {}, t("try_name_keep"));
    keep.addEventListener("click", async () => {
      const person = pick.value;
      if (!person) {
        said.textContent = t("try_name_which");
        return;
      }
      keep.disabled = true;
      said.textContent = t("try_name_working");
      const answer = await panel.peopleAction("photo/from_sighting", {
        entry_id: panel.entry.entry_id,
        person_id: person,
        sighting: found.sighting,
      });
      keep.disabled = false;
      if (answer.problem) {
        said.textContent = panel.wordFor("face_why_", answer.problem);
        return;
      }
      if (!answer.result || !answer.result.accepted) {
        // The same words a file gets when it is refused, from the same
        // place: where a face came from changes nothing about whether it
        // is a good enough sample.
        said.textContent = refusal(panel, answer.result);
        return;
      }
      said.textContent = t("try_name_kept");
      await panel.refreshPeople(true);
    });
    box.append(
      h("div", { className: "cal-line", textContent: t("try_name_title") }),
      h("div", { className: "cal-note", textContent: t("try_name_why") }),
      pick,
      keep,
      said,
    );
    return box;
  }

  /** Listen, where the host has somewhere to listen. */
  function _on(where, what, call) {
    if (where && typeof where.addEventListener === "function") {
      where.addEventListener(what, call);
    }
  }

  function _off(where, what, call) {
    if (where && typeof where.removeEventListener === "function") {
      where.removeEventListener(what, call);
    }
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
        // Only while the debug camera is on. It is the same switch, because
        // it is the same thing being asked for: show me what the recogniser
        // sees. One of them does it live, the other on a recording.
        ...(panel.settings && panel.settings.face_debug && panel.isAdmin
          ? [
              actionButton(panel, {
                icon: "mdi:face-recognition",
                label: t("try_face"),
                onClick: () => tryFace(panel, panel.clipNow(clip)),
              }),
            ]
          : []),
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

  // Which tab offers which setting. The five that are about faces live on
  // the Faces tab, beside the people they are about, rather than in the
  // middle of a long list about recording; the rest stay here. A setting
  // named in neither list is a setting nobody can reach.
  const GENERAL_SETTINGS = [
    "enabled",
    "trigger_entity",
    "trigger_to",
    "skip_entity",
    "skip_when",
    "clip_seconds",
    "continuous",
    "segment_seconds",
    "hold_ready",
    "keep_days",
    "keep_gigabytes",
    "steady_light",
  ];
  const FACE_SETTINGS = [
    "face_enabled",
    "face_certain",
    "face_doubt",
    "face_accept_undetermined",
    "face_debug",
  ];

  // One form, built the way Home Assistant builds its own: a selector per
  // setting, so the entity fields are its entity picker and the states are
  // the states that entity really has.
  function settingsSchema(panel, names) {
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
    const fields = {
      enabled: { name: "enabled", selector: { boolean: {} } },
      trigger_entity: { name: "trigger_entity", selector: { entity: {} } },
      trigger_to: { name: "trigger_to", selector: { state: {} }, context: { filter_entity: "trigger_entity" } },
      skip_entity: { name: "skip_entity", selector: { entity: {} } },
      skip_when: { name: "skip_when", selector: { state: {} }, context: { filter_entity: "skip_entity" } },
      clip_seconds: number("clip_seconds", t("unit_seconds")),
      continuous: { name: "continuous", selector: { boolean: {} } },
      segment_seconds: number("segment_seconds", t("unit_seconds")),
      hold_ready: { name: "hold_ready", selector: { boolean: {} } },
      keep_days: number("keep_days", t("unit_days")),
      keep_gigabytes: number("keep_gigabytes", t("unit_gigabytes")),
      steady_light: { name: "steady_light", selector: { boolean: {} } },
      face_enabled: { name: "face_enabled", selector: { boolean: {} } },
      face_certain: number("face_certain", t("unit_percent")),
      face_doubt: number("face_doubt", t("unit_percent")),
      face_accept_undetermined: { name: "face_accept_undetermined", selector: { boolean: {} } },
      face_debug: { name: "face_debug", selector: { boolean: {} } },
    };
    return names.map((name) => fields[name]);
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

  /* -- the engine the recogniser runs on -------------------------------------
   *
   * Inside Home Assistant the models run in this project's own numpy graph
   * interpreter, because Home Assistant OS is Alpine and onnxruntime
   * publishes nothing for musl. An add-on is a container of its own and need
   * not be Alpine. What that buys and what it costs were measured on 26
   * December (docs/superpowers/records/2026-12-26-onnx-against-numpy.md) and
   * the figures are in the wording, not in this file: 19.9x on the detector,
   * 27 s of analysis down to 2.5, 78 MB to download and 238 MB of memory held
   * instead of 134.
   *
   * The offer is made here as well as in the config flow, because an owner
   * who said no then -- or who set the peephole up before this existed --
   * would otherwise have no way back to it.
   */

  // What is said for each answer the integration can give. `null` is "still
  // an offer": the add-on is not there, or it is there and stopped, and
  // either way the button below installs and starts it.
  const ADDON_SAID = {
    not_installed: null,
    not_running: null,
    unknown: null,
    installing: "addon_working",
    running: "addon_running",
    repository_refused: "addon_manual",
    not_in_store: "addon_manual",
    install_failed: "addon_failed",
    start_failed: "addon_failed",
  };

  function drawAddon(panel, box) {
    const { h, t } = panel;
    const addon = panel.addon;
    box.textContent = "";
    if (!addon) return; // not asked yet, or the asking failed
    const note = (text, className) =>
      h("div", { className: className || "cal-line", textContent: text });
    const said = ADDON_SAID[addon.why || addon.state];
    if (said === "addon_running") {
      box.append(note(t("addon_running")));
      return;
    }
    // What it buys and what it costs, every time, above whatever happened
    // last: a figure nobody can see is a figure nobody weighed.
    box.append(note(t("addon_what"), "cal-note"));
    if (said === "addon_manual") {
      box.append(
        note(t("addon_manual", { repository: addon.repository || "" })),
      );
    } else if (said) {
      box.append(note(t(said)));
    }
    if (said !== "addon_working") {
      const go = h("ha-button", { textContent: t("addon_install") });
      go.addEventListener("click", () => panel.installAddon());
      box.append(h("div", { className: "actions" }, go));
    }
  }

  /* -- calibrating the detector at this door --------------------------------
   *
   * The threshold the detector should use is a property of the doorway, not
   * of the model: the figure the model ships with, 0.90, was chosen for
   * portraits facing a camera, and at one real door it found the face on 19
   * pictures of 140 where 0.50 found it on 82 with no false alarm at all.
   * So it is measured where the software is installed.
   *
   * Two phases. Close up, where a face is there by construction; then the
   * far end of the same corridor, the same light and the same furniture,
   * with only the face out of reach. The second is not an empty corridor on
   * purpose: a door must not react to somebody passing at a distance, and a
   * radiator that scores highly is still there during it.
   */
  function drawCalibration(panel, box) {
    const { h, t } = panel;
    const cal = panel.cal;
    const settings = panel.settings || {};
    box.textContent = "";

    const line = (text, className) =>
      h("div", { className: className || "cal-line", textContent: text });
    const button = (label, onClick, disabled) => {
      const node = h("ha-button", { disabled: !!disabled }, label);
      node.addEventListener("click", onClick);
      return node;
    };
    const actions = (...kids) => h("div", { className: "actions" }, ...kids);

    if (cal.error) {
      box.append(h("ha-alert", { alertType: "error", textContent: cal.error }));
    }

    // Watching the door itself. Behind the same switch as everything else
    // that shows the engine's work, and admin-only like the rest: it is a
    // live picture of a landing.
    if (settings.face_debug && panel.isAdmin && !cal.busy) {
      box.append(
        line(t("live_what"), "cal-note"),
        actions(button(t("live_go"), () => watchLive(panel))),
      );
    }
    if (cal.busy) {
      box.append(line(t("cal_working")));
      return;
    }
    const alsoNaming = () => box.append(naming(panel, line, button, actions));

    if (cal.step === "near" || cal.step === "far") {
      box.append(
        line(t(cal.step === "near" ? "cal_near_ask" : "cal_far_ask")),
        // Said again before the second phase: whoever walked away from the
        // screen to stand at the door cannot read it from there.
        cal.step === "far" && cal.near
          ? line(
              t(cal.near.anything_seen ? "cal_near_done" : "cal_near_blank", {
                frames: panel.num(cal.near.frames, 0),
              }),
              "cal-note",
            )
          : line(t("cal_cost"), "cal-note"),
        actions(
          button(t("cal_go"), () => panel.calibrate(cal.step)),
          button(t("cal_retry"), () => panel.calibrateReset()),
        ),
      );
      return;
    }

    if (cal.step === "result") {
      const choice = cal.result || {};
      if (!choice.measured) {
        box.append(
          h("ha-alert", {
            alertType: "warning",
            textContent: t("cal_refused", { why: choice.why || "" }),
          }),
          actions(button(t("cal_retry"), () => panel.calibrateReset())),
        );
        return;
      }
      const found = (choice.evidence && choice.evidence.by_size) || {};
      const seen = (found[choice.size] || {}).seen_at_threshold;
      box.append(
        line(
          t("cal_result", {
            threshold: panel.num(choice.threshold, 2),
            size: panel.num(choice.size, 0),
          }),
        ),
        line(
          t("cal_seen", {
            seen: panel.num(seen, 0),
            near: panel.num(cal.near ? cal.near.frames : 0, 0),
            far: panel.num(cal.far ? cal.far.frames : 0, 0),
          }),
          "cal-note",
        ),
        howFar(panel, line, button, actions),
        actions(
          button(t("cal_accept"), () => panel.calibrateKeep()),
          button(t("cal_retry"), () => panel.calibrateReset()),
        ),
      );
      return;
    }

    // Idle: either nothing has been measured, or something has.
    const threshold = settings.face_detect_threshold;
    const evidence = settings.face_detect_calibration;
    if (threshold == null) {
      box.append(
        line(t("cal_none")),
        line(t("cal_cost"), "cal-note"),
        actions(button(t("cal_start"), () => panel.calibrateReset("near"))),
      );
      alsoNaming();
      return;
    }
    box.append(
      line(
        t("cal_result", {
          threshold: panel.num(threshold, 2),
          size: panel.num(settings.face_detect_size, 0),
        }),
      ),
      // Measured or typed, and never the one wearing the other's clothes.
      line(
        evidence && evidence.at
          ? t("cal_measured", { at: panel.when(evidence.at) })
          : t("cal_by_hand"),
        "cal-note",
      ),
      slider(panel, threshold),
      actions(button(t("cal_again"), () => panel.calibrateReset("near"))),
    );
    const fit = settings.face_distance_fit;
    if (fit && fit.at) {
      box.append(
        line(t("cal_distance_measured", { at: panel.when(fit.at) }), "cal-note"),
        actions(
          button(t("cal_how_far_forget"), () => panel.calibrateForgetDistance()),
        ),
      );
    }
    // The other question, which has nothing to do with standing anywhere.
    box.append(naming(panel, line, button, actions));
  }

  // How sure before a name is said.
  //
  // A separate card because it is a separate question, and because it
  // costs nothing of the household: no stand, no walk, no waking the
  // peephole. The evidence is already on the disk.
  function naming(panel, line, button, actions) {
    const { h, t } = panel;
    const settings = panel.settings || {};
    const state = panel.nameCal;
    const box = h("div", { className: "cal-naming" });
    box.append(h("h4", { textContent: t("name_cal_title") }));
    if (state.error) {
      box.append(h("ha-alert", { alertType: "error", textContent: state.error }));
    }
    if (state.busy) {
      box.append(line(t("name_cal_working")));
      return box;
    }
    if (state.bars) {
      const bars = state.bars;
      box.append(
        line(
          bars.measured
            ? t("name_cal_result", {
                certain: panel.num(bars.certain, 0),
                doubt: panel.num(bars.doubt, 0),
                why: bars.why,
              })
            : t("name_cal_refused", { why: bars.why }),
        ),
      );
      box.append(
        actions(
          ...(bars.measured
            ? [button(t("cal_accept"), () => panel.namingKeep())]
            : []),
          button(t("cal_retry"), () => panel.namingReset()),
        ),
      );
      return box;
    }
    const measured = settings.face_naming_calibration;
    box.append(
      line(
        measured && measured.at
          ? t("name_cal_measured", { at: panel.when(measured.at) })
          : t("name_cal_none"),
        measured && measured.at ? "cal-note" : undefined,
      ),
      line(t("name_cal_cost"), "cal-note"),
      actions(
        button(
          t(measured && measured.at ? "cal_again" : "name_cal_start"),
          () => panel.measureNaming(),
        ),
      ),
    );
    return box;
  }

  // Asking how far the two stands were.
  //
  // Offered here and nowhere else because this is where the two stands
  // still exist: accepting the measurement writes the fit and lets the
  // walk go. A peephole is a fisheye and nobody's eyes are the average,
  // so neither number can be shipped in a file -- it is measured at the
  // door, like the threshold, or it is not offered at all.
  function howFar(panel, line, button, actions) {
    const { h, t } = panel;
    const box = h("div", { className: "cal-howfar" });
    // A real label around a real input: a placeholder is not a label, and
    // this is a number somebody is reading off a tape measure.
    const field = (words) => {
      const input = h("input", {
        type: "number",
        className: "cal-metres",
        min: "0.1",
        max: "25",
        step: "0.1",
        inputMode: "decimal",
      });
      return [h("label", { className: "cal-field" }, words, input), input];
    };
    const [nearField, near] = field(t("cal_how_far_near"));
    const [farField, far] = field(t("cal_how_far_far"));
    const answer = panel.cal.howFar;
    box.append(
      line(t("cal_how_far_ask"), "cal-note"),
      nearField,
      farField,
      actions(
        button(t("cal_how_far_go"), () =>
          panel.calibrateHowFar(Number(near.value), Number(far.value)),
        ),
      ),
    );
    if (answer) {
      const got = answer.fit;
      box.append(
        got && got.good
          ? line(
              t("cal_how_far_done", {
                near: panel.num(answer.near.metres, 1),
                far: panel.num(answer.far.metres, 1),
                focal: panel.num(got.focal_px, 0),
                residual: panel.num(got.residual, 3),
              }),
              "cal-note",
            )
          : h("ha-alert", {
              alertType: "warning",
              textContent: t("cal_how_far_refused", { why: answer.why || "" }),
            }),
      );
    }
    return box;
  }

  // A plain range input, not an `ha-` element: this card has to work on a
  // page whose component set the integration does not choose, and a slider
  // is the one control here simple enough to owe nothing to one.
  function slider(panel, threshold) {
    const { h, t } = panel;
    const readout = h("span", {
      className: "cal-readout",
      textContent: panel.num(threshold, 2),
    });
    const input = h("input", {
      type: "range",
      className: "cal-slider",
      min: String(FACE_THRESHOLD_FLOOR),
      max: "0.95",
      step: "0.01",
      value: String(threshold),
    });
    input.addEventListener("input", () => {
      readout.textContent = panel.num(Number(input.value), 2);
    });
    // On `change`, not `input`: dragging a slider would otherwise write a
    // setting -- and clear a measurement -- once per pixel crossed.
    input.addEventListener("change", () => {
      panel.saveSettings({ face_detect_threshold: Number(input.value) });
    });
    return h(
      "div",
      { className: "cal-edit" },
      h("label", { className: "cal-label", textContent: t("cal_threshold") }),
      input,
      readout,
      h("div", { className: "cal-note", textContent: t("cal_edit_warn") }),
    );
  }

  // The form itself, which two tabs now build: the same control per setting
  // and the same rules about what a poll may do to it. `getRefs` is a
  // function because the element holding them is made after the form is.
  function buildForm(panel, names, getRefs) {
    const { h } = panel;
    const form = h("ha-form", { className: "form" });
    form.schema = settingsSchema(panel, names);
    // Something to read from before the settings are in: ha-form reads its
    // data for every field it draws.
    form.data = {};
    form.computeLabel = (schema) => panel.t(`set_${schema.name}`);
    form.computeHelper = (schema) => hintFor(panel, schema.name);
    form.addEventListener("value-changed", (ev) => {
      ev.stopPropagation();
      const refs = getRefs();
      refs.draft = ev.detail.value;
      refs.dirty = true;
      refs.message = null;
      panel.redraw();
    });
    return form;
  }

  function formRefs(form, save, alert, names) {
    return {
      form,
      save,
      alert,
      names,
      draft: {},
      settings: undefined, // never equal to "no settings yet", which is null
      dirty: false,
      busy: false,
      message: null,
    };
  }

  async function saveSettings(panel, r) {
    const { t } = panel;
    // Nothing was ever read, so nothing can be compared, so nothing can be
    // sent: Save stays out of reach until the settings are in, and this is
    // the guard behind that.
    if (!panel.settings) return;
    const settings = panel.settings;
    const changes = {};
    // Only the settings this form carries. The other tab's are in the draft
    // too -- it is a copy of the whole dict -- but they are not on this form
    // and were never offered to anybody here.
    for (const key of r.names) {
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

  // What every tab with a form does on each redraw.
  function updateForm(panel, r) {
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

      const form = buildForm(panel, GENERAL_SETTINGS, () => el._refs);
      const save = h("ha-button");
      save.addEventListener("click", () => saveSettings(panel, el._refs));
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
      el._refs = { ...formRefs(form, save, alert, GENERAL_SETTINGS), motion };
      return el;
    },

    update(el, panel) {
      const r = el._refs;
      if (!r) return; // ha-form was never loaded; the page says so instead
      const { t } = panel;
      updateForm(panel, r);

      r.motion.hidden = !panel.status;
      if (panel.status) {
        r.motion.textContent = panel.status.last_motion
          ? t("last_motion", { time: panel.when(panel.status.last_motion) })
          : t("no_motion");
      }
    },
  };

  /* -- the faces tab -------------------------------------------------------
   *
   * The people this household knows by face, and the five settings about
   * recognising them. The faces themselves are kept on the machine Home
   * Assistant runs on and nowhere else; `people.py` says exactly where, and
   * the tab says so too, because somebody handing over a photograph of
   * their family is owed that in writing.
   *
   * Nothing here builds markup from anything a person typed: a name is set
   * with textContent, a thumbnail is a data URL this integration encoded
   * itself, and every id in a message is one the integration generated.
   */

  // Shrunk before it is sent. A photograph off a phone is several megabytes
  // and Home Assistant's websocket drops a message over four; redrawing it
  // through a canvas also means what leaves is pixels, not the file -- so
  // where it was taken, and on what, stays on the phone. The long side
  // mirrors MAX_SIDE in portrait.py, which shrinks to the same bound before
  // measuring: sending more would only be thrown away.
  const SEND_LONG_SIDE = 1600;
  const SEND_QUALITY = 0.92;
  const THUMBNAIL = "data:image/jpeg;base64,";
  // What the models answer when they cannot be had, and the sentence for it.
  const MODEL_WORDS = {
    no_models: "faces_models_missing",
    models_unreadable: "faces_models_unreadable",
  };

  function readPicture(file) {
    if (typeof createImageBitmap === "function") return createImageBitmap(file);
    // Older browsers, and anything that refuses a bitmap: an ordinary image
    // element reads the same file.
    return new Promise((resolve, reject) => {
      const address = URL.createObjectURL(file);
      const picture = new Image();
      picture.onload = () => {
        URL.revokeObjectURL(address);
        resolve(picture);
      };
      picture.onerror = () => {
        URL.revokeObjectURL(address);
        reject(new Error("not a picture"));
      };
      picture.src = address;
    });
  }

  async function asBase64Jpeg(file) {
    const picture = await readPicture(file);
    const width = picture.naturalWidth || picture.width;
    const height = picture.naturalHeight || picture.height;
    if (!width || !height) throw new Error("not a picture");
    const fit = Math.min(1, SEND_LONG_SIDE / Math.max(width, height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(width * fit));
    canvas.height = Math.max(1, Math.round(height * fit));
    const paper = canvas.getContext("2d");
    if (!paper) throw new Error("no canvas");
    paper.drawImage(picture, 0, 0, canvas.width, canvas.height);
    if (picture.close) picture.close();
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(
        (made) => (made ? resolve(made) : reject(new Error("no picture"))),
        "image/jpeg",
        SEND_QUALITY,
      );
    });
    const bytes = new Uint8Array(await blob.arrayBuffer());
    // In pieces: one call with a megabyte of arguments overflows the stack.
    let binary = "";
    for (let at = 0; at < bytes.length; at += 0x8000) {
      binary += String.fromCharCode.apply(null, bytes.subarray(at, at + 0x8000));
    }
    return btoa(binary);
  }

  // What one reading says, in words, with the number behind it. A bar is
  // either a floor or a band, and the band has to say both ends or the
  // number means nothing.
  function readingOf(panel, name, reading) {
    const { t } = panel;
    const what = panel.t(`face_check_${name}`);
    if (!reading || what === `face_check_${name}`) return "";
    if (reading.value === null || reading.value === undefined) return "";
    const value = panel.num(reading.value, 2);
    if (Array.isArray(reading.bar)) {
      return t("faces_reading_band", {
        what,
        value,
        low: panel.num(reading.bar[0], 2),
        high: panel.num(reading.bar[1], 2),
      });
    }
    return t("faces_reading", { what, value, bar: panel.num(reading.bar, 2) });
  }

  // Why a photograph was not kept, check by check. A check that could not be
  // measured at all says so, in place of the advice it cannot honestly give:
  // "the face is blurred" and "sharpness could not be measured" are
  // different answers, and only one of them is about the photograph.
  function refusal(panel, result) {
    const { t } = panel;
    const lines = [t("faces_photo_refused")];
    if (result && result.why) lines.push(panel.wordFor("face_why_", result.why));
    const measured = (result && result.measured) || {};
    for (const name of (result && result.failed) || []) {
      const reading = measured[name];
      const what = panel.t(`face_check_${name}`);
      const unmeasured = !reading || reading.value === null || reading.value === undefined;
      if (unmeasured && what !== `face_check_${name}`) {
        lines.push(t("faces_unmeasured", { what }));
        continue;
      }
      lines.push(panel.wordFor("face_why_", name));
      const said = readingOf(panel, name, reading);
      if (said) lines.push(said);
    }
    return lines.join("\n");
  }

  async function addPerson(panel, refs) {
    const { t } = panel;
    const name = (refs.field.value || "").trim();
    if (!name) {
      refs.message = { type: "error", text: t("face_why_name_blank") };
      panel.redraw();
      return;
    }
    refs.busy = true;
    refs.message = null;
    panel.redraw();
    const answer = await panel.peopleAction("add", { name });
    refs.busy = false;
    if (answer.problem) {
      refs.message = { type: "error", text: panel.wordFor("face_why_", answer.problem) };
    } else {
      refs.field.value = "";
    }
    await panel.refreshPeople(true);
    panel.redraw();
  }

  async function removePerson(panel, person, refs) {
    const { t } = panel;
    const count = person.photos.length;
    const sure = await panel.confirm({
      title: t("faces_remove_person_title", { name: person.name }),
      text: panel.plural("faces_remove_person_text", count, {
        name: person.name,
        count: panel.num(count, 0),
      }),
      confirmText: t("faces_remove"),
      dismissText: t("cancel"),
    });
    if (!sure) return;
    const answer = await panel.peopleAction("remove", { person_id: person.id });
    refs.message = answer.problem
      ? { type: "error", text: panel.wordFor("face_why_", answer.problem) }
      : null;
    await panel.refreshPeople(true);
    panel.redraw();
  }

  async function removePhoto(panel, person, photo, refs) {
    const { t } = panel;
    const sure = await panel.confirm({
      title: t("faces_remove_photo_title"),
      text: t("faces_remove_photo_text"),
      confirmText: t("faces_remove"),
      dismissText: t("cancel"),
    });
    if (!sure) return;
    const answer = await panel.peopleAction("photo/remove", {
      person_id: person.id,
      photo_id: photo.id,
    });
    refs.message = answer.problem
      ? { type: "error", text: panel.wordFor("face_why_", answer.problem) }
      : null;
    await panel.refreshPeople(true);
    panel.redraw();
  }

  async function offerPhoto(panel, person, file, refs) {
    const { t } = panel;
    if (!file || refs.busy) return;
    refs.busy = true;
    refs.message = { type: "info", text: t("faces_checking") };
    panel.redraw();
    let image = null;
    try {
      image = await asBase64Jpeg(file);
    } catch (err) {
      refs.busy = false;
      refs.message = { type: "error", text: t("faces_unreadable_file") };
      panel.redraw();
      return;
    }
    // The integration's own bound, said here rather than discovered by
    // having the connection closed under the message.
    const bound = panel.limits && panel.limits.image;
    if (bound && image.length > bound) {
      refs.busy = false;
      refs.message = { type: "error", text: t("face_why_image_too_big") };
      panel.redraw();
      return;
    }
    const answer = await panel.peopleAction("photo/add", {
      person_id: person.id,
      image,
    });
    refs.busy = false;
    if (answer.problem) {
      refs.message = { type: "error", text: panel.wordFor("face_why_", answer.problem) };
    } else if (answer.result && answer.result.accepted) {
      refs.message = { type: "success", text: t("faces_photo_kept") };
    } else {
      refs.message = { type: "error", text: refusal(panel, answer.result) };
    }
    await panel.refreshPeople(true);
    panel.redraw();
  }

  function photoTile(panel, person, photo, refs) {
    const { h, t } = panel;
    const tile = h("div", { className: "face-tile" });
    const address = photo.thumbnail;
    // Only ever a picture this integration encoded itself, and checked as
    // one here as well: nothing else is put into a src.
    if (typeof address === "string" && address.startsWith(THUMBNAIL)) {
      const picture = h("img", {
        className: "face-thumb",
        src: address,
        alt: "",
        loading: "lazy",
        draggable: false,
      });
      tile.append(picture);
    } else {
      const gone = h("div", { className: "face-thumb face-gone" });
      gone.textContent = t("faces_photo_missing");
      tile.append(gone);
    }
    tile.append(
      actionButton(panel, {
        icon: "mdi:delete",
        label: t("faces_remove_photo"),
        className: "face-remove",
        disabled: refs.busy,
        onClick: () => removePhoto(panel, person, photo, refs),
      }),
    );
    return tile;
  }

  function personRow(panel, person, refs) {
    const { h, t } = panel;
    const name = h("div", { className: "person-name" });
    // The name as text, never as markup: it is whatever somebody typed.
    name.textContent = person.name;
    const count = h("div", { className: "sub" });
    count.textContent = person.photos.length
      ? panel.plural("faces_photos", person.photos.length, {
          count: panel.num(person.photos.length, 0),
        })
      : t("faces_no_photos");

    const strip = h("div", { className: "faces-strip" });
    for (const photo of person.photos) {
      strip.append(photoTile(panel, person, photo, refs));
    }

    const picker = h("input", {
      type: "file",
      accept: "image/jpeg,image/png,image/webp",
      className: "file",
    });
    picker.addEventListener("change", () => {
      const file = picker.files && picker.files[0];
      // Cleared, so that choosing the same file again is still a change.
      picker.value = "";
      offerPhoto(panel, person, file, refs);
    });
    const add = h("ha-button");
    add.setAttribute("appearance", "outlined");
    add.textContent = t("faces_add_photo");
    add.disabled = !!refs.busy;
    add.addEventListener("click", () => {
      if (!add.disabled) picker.click();
    });

    return h(
      "div",
      { className: "person" },
      h(
        "div",
        { className: "person-head" },
        h("div", { className: "person-text" }, name, count),
        actionButton(panel, {
          icon: "mdi:delete",
          label: t("faces_remove_person"),
          disabled: refs.busy,
          onClick: () => removePerson(panel, person, refs),
        }),
      ),
      strip,
      h("div", { className: "person-actions" }, add, picker),
    );
  }

  const facesTab = {
    id: "faces",
    labelKey: "tab_faces",
    icon: ICON_FACES,
    needs: ["ha-form", "ha-icon-button", "ha-icon"],
    admin: true,
    needsFaces: true,

    render(panel) {
      const { h, t } = panel;
      const where = h("div", { className: "hint" });
      where.textContent = t("faces_where");
      const models = h("ha-alert", { hidden: true });
      // Whether the empty list below means "nobody" or "I could not find
      // out who". Shown above everything, because the obvious thing to do
      // with an empty list is to start adding to it, and that is the one
      // action that would cost the household their photographs.
      const record = h("ha-alert", { hidden: true });
      const live = h("div", { className: "hint" });
      live.textContent = t("faces_not_live");
      const wanted = h("div", { className: "hint" });
      wanted.textContent = t("faces_wanted");
      const alert = h("ha-alert", { hidden: true });
      const list = h("div", { className: "people" });

      // Home Assistant's own text field where it is loaded, a plain one
      // where it is not -- nothing on the way to this page fetches it. The
      // length is the integration's own bound on a name, so that it is the
      // field that stops at it rather than the save.
      const plainField = panel.missing("ha-textfield");
      const field = plainField
        ? h("input", { className: "name-plain", type: "text", maxLength: 64 })
        : h("ha-textfield", { className: "name" });
      if (plainField) field.placeholder = t("faces_name");
      else field.label = t("faces_name");
      // Named for a screen reader either way: a placeholder is not a label.
      field.setAttribute("aria-label", t("faces_name"));
      const add = h("ha-button");
      add.textContent = t("faces_add");

      const el = h("div", { className: "tab faces" });
      const refs = {
        models,
        record,
        alert,
        list,
        field,
        add,
        settings: null,
        listKey: null,
        message: null,
        busy: false,
      };
      el._refs = refs;
      add.addEventListener("click", () => addPerson(panel, refs));

      el.append(
        h(
          "ha-card",
          {},
          h(
            "div",
            { className: "card-content" },
            where,
            record,
            models,
            live,
            wanted,
            alert,
            list,
            h("div", { className: "add-person" }, field, add),
          ),
        ),
      );

      // Which engine the recogniser runs on, and the offer to make it the
      // fast one. Above the calibration because it is the thing a new
      // installation meets first, and because measuring a door on an engine
      // you are about to replace is work done twice.
      refs.addon = h("div", { className: "cal-body" });
      el.append(
        h(
          "ha-card",
          { header: panel.t("addon_title") },
          h("div", { className: "card-content" }, refs.addon),
        ),
      );

      // The calibration, above the settings and not among them: it takes
      // minutes, sends the owner away from the screen twice, and can end
      // by deciding nothing. None of that fits a row in a form.
      refs.calibration = h("div", { className: "cal-body" });
      el.append(
        h(
          "ha-card",
          { header: panel.t("cal_title") },
          h("div", { className: "card-content" }, refs.calibration),
        ),
      );

      // The five settings, on the tab they are about rather than in the
      // middle of a list about recording.
      if (panel.missing("ha-form")) {
        el.append(panel.unavailable("ha-form"));
      } else {
        const form = buildForm(panel, FACE_SETTINGS, () => el._refs.settings);
        const save = h("ha-button");
        const formAlert = h("ha-alert", { hidden: true });
        save.addEventListener("click", () => saveSettings(panel, el._refs.settings));
        refs.settings = formRefs(form, save, formAlert, FACE_SETTINGS);
        el.append(
          h("ha-card", {}, h("div", { className: "card-content" }, form)),
          h("div", { className: "actions" }, save),
          formAlert,
        );
      }

      panel.refreshPeople(true);
      panel.refreshAddon(true);
      return el;
    },

    update(el, panel) {
      const r = el._refs;
      const { t } = panel;
      if (r.settings) updateForm(panel, r.settings);
      if (r.addon) drawAddon(panel, r.addon);
      if (r.calibration) drawCalibration(panel, r.calibration);

      // Whether the gate can guard at all, said where a photograph is
      // chosen and not only after one has been refused.
      const state = panel.models;
      r.models.hidden = !state;
      if (state) {
        r.models.alertType = state.ready ? "info" : "warning";
        const key = MODEL_WORDS[state.why];
        r.models.textContent = state.ready
          ? t("faces_models_ready")
          : key
            ? t(key)
            : String(state.why || "");
      }

      // The record itself. An empty list because nobody is enrolled and an
      // empty list because the record could not be read look identical, and
      // only one of them may be added to.
      const lost = !!(panel.record && panel.record.readable === false);
      r.record.hidden = !lost;
      if (lost) {
        r.record.alertType = "error";
        r.record.textContent = t("faces_record_unreadable");
      }

      r.add.disabled = !!r.busy || lost;
      const message =
        r.message ||
        (panel.peopleProblem
          ? { type: "error", text: t("error", { message: panel.peopleProblem }) }
          : null);
      r.alert.hidden = !message;
      if (message) {
        r.alert.alertType = message.type;
        r.alert.textContent = message.text;
      }

      const people = panel.people;
      if (!people) {
        if (r.listKey !== "loading") {
          r.listKey = "loading";
          const note = panel.h("div", { className: "sub" });
          note.textContent = t("loading");
          r.list.replaceChildren(note);
        }
        return;
      }
      // Rebuilt only when it would come out different, so that a redraw for
      // a message does not snatch a button out from under a finger.
      const key = JSON.stringify([
        r.busy,
        people.map((person) => [
          person.id,
          person.name,
          person.photos.map((photo) => [photo.id, !!photo.thumbnail]),
        ]),
      ]);
      if (r.listKey === key) return;
      r.listKey = key;
      if (!people.length) {
        const note = panel.h("div", { className: "sub" });
        note.textContent = t("faces_none");
        r.list.replaceChildren(note);
        return;
      }
      r.list.replaceChildren(...people.map((person) => personRow(panel, person, r)));
    },
  };

  // The extension point: one entry per tab, in the order of the bar.
  const TABS = [liveTab, recordingsTab, facesTab, settingsTab];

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

    /* The faces tab. A refusal is several lines -- one per check that
       failed, with what it read -- so the alert there keeps its newlines. */
    .faces ha-alert { white-space: pre-line; }
    .people { display: flex; flex-direction: column; }
    .person { display: flex; flex-direction: column; gap: 8px;
      padding: 12px 0; border-top: 1px solid var(--divider-color); }
    .person:first-child { border-top: none; }
    .person-head { display: flex; align-items: center; gap: 8px; }
    .person-text { flex: 1 1 auto; min-width: 0; }
    .person-name { color: var(--primary-text-color);
      font-weight: var(--ha-font-weight-medium, 500);
      overflow-wrap: anywhere; }
    .person-actions { display: flex; flex-wrap: wrap; gap: 8px; }
    /* A gallery, not a strip: the tiles fill the width and grow with the
       panel -- but never past 192px, which is the side a thumbnail is
       encoded at (people.py, THUMB_SIDE). Past that the browser would be
       inventing pixels, and a blurred face is worse than a small one. */
    .faces-strip { display: grid; gap: 10px; justify-content: start;
      grid-template-columns: repeat(auto-fill, minmax(104px, 192px)); }
    .faces-strip:empty { display: none; }
    .face-tile { position: relative; aspect-ratio: 1; }
    .face-thumb { display: block; inline-size: 100%; block-size: 100%;
      object-fit: cover; border-radius: var(--ha-card-border-radius, 12px);
      background: var(--secondary-background-color); }
    .face-gone { display: flex; align-items: center; justify-content: center;
      text-align: center; padding: 4px; box-sizing: border-box;
      block-size: 100%;
      color: var(--secondary-text-color);
      font-size: var(--ha-font-size-s, 0.75rem); }
    .face-remove { position: absolute; top: 0; right: 0;
      color: var(--text-primary-color);
      background: rgba(0, 0, 0, 0.45); border-radius: 50%; }
    /* Out of the way until the pointer or the keyboard asks for it -- and
       only where there is a pointer that hovers. A touch screen has no
       hover, so there it stays where a finger can find it. */
    @media (hover: hover) {
      .face-remove { opacity: 0; transition: opacity .12s ease; }
      .face-tile:hover .face-remove,
      .face-tile:focus-within .face-remove { opacity: 1; }
    }
    @media (prefers-reduced-motion: reduce) {
      .face-remove { transition: none; }
    }
    .try-body { display: grid; gap: 10px; max-inline-size: 42em; }
    .try-shot { inline-size: 100%; block-size: auto; border-radius: 8px; }
    .try-outcome { font-size: 1.1em; line-height: 1.4; }
    /* A picture of somebody known is the attack this whole layer is for.
       It never shares a colour with that person walking up. */
    /* Fitted to the clip rather than to the dialog: a peephole is wide,
       but nothing says the next camera will be, and a tall one would
       push the verdict off the bottom of the screen. */
    .try-live { display: block; margin-inline: auto;
      inline-size: auto; max-inline-size: 100%;
      block-size: auto; max-block-size: 55vh; object-fit: contain;
      border-radius: var(--ha-card-border-radius, 12px);
      background: #000; }
    .try-body { max-block-size: 80vh; overflow-y: auto; }
    .try-outcome.alarming { color: var(--error-color, #db4437); font-weight: 500; }
    .cal-body { display: grid; gap: 10px; }
    .cal-line { line-height: 1.5; }
    .cal-note { color: var(--secondary-text-color); font-size: 0.9em;
      line-height: 1.45; }
    .cal-edit { display: grid; grid-template-columns: auto 1fr auto;
      align-items: center; gap: 10px; padding-top: 4px; }
    .cal-edit .cal-note { grid-column: 1 / -1; }
    .cal-label { color: var(--secondary-text-color); }
    /* The figure beside the slider: tabular, so dragging it does not make
       the rest of the line jump about as the digits change width. */
    .cal-readout { font-variant-numeric: tabular-nums; min-inline-size: 3ch;
      text-align: end; }
    .cal-slider { inline-size: 100%; accent-color: var(--primary-color); }
    .cal-howfar { display: flex; flex-wrap: wrap; align-items: end; gap: 8px;
      padding-top: 12px; }
    .cal-howfar > .cal-note { flex: 1 1 100%; }
    .cal-field { display: flex; flex-direction: column; gap: 4px;
      flex: 1 1 10em; font-size: 0.9em; color: var(--secondary-text-color); }
    .cal-metres { font: inherit; padding: 8px;
      color: var(--primary-text-color);
      background: var(--card-background-color);
      border: 1px solid var(--divider-color);
      border-radius: var(--ha-card-border-radius, 12px); }
    .add-person { display: flex; flex-wrap: wrap; align-items: center;
      gap: 8px; padding-top: 12px; }
    .name { flex: 1 1 12em; }
    .name-plain { flex: 1 1 12em; font: inherit; padding: 8px;
      color: var(--primary-text-color);
      background: var(--card-background-color);
      border: 1px solid var(--divider-color);
      border-radius: var(--ha-card-border-radius, 12px); }
    .file { display: none; }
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
      // A calibration in hand, if one is. `idle` covers both "never
      // measured" and "measured and done": what the card shows then comes
      // from the settings, which outlive the page.
      this.cal = {
        step: "idle", busy: false, near: null, far: null, result: null, error: null,
      };
      // The naming measurement, which is a different question -- whose
      // face, not whether there is one -- and needs nobody to stand
      // anywhere. `bars` is what was measured, until it is accepted.
      this.nameCal = { busy: false, bars: null, error: null };
      // The household's enrolled people, whether the models that check a
      // photograph are installed, and the bounds the integration keeps.
      // People belong to the instance and not to a camera, so none of this
      // is thrown away when another peephole is chosen.
      // Every live picture the page has open, and how to stop each one.
      // **Closing is not only the cross**: a tab put in the background, a
      // page navigated away from, the panel left for another one -- none
      // of them press anything, and all of them mean nobody is watching.
      // A stream nobody watches goes on decoding, detecting and drawing,
      // and holds a battery peephole awake while it does.
      this.streams = new Set();
      // Whether a clip is being judged somewhere on this page. One at a
      // time, for the whole page: see `tryFace`.
      this.judging = false;
      this.people = null;
      this.peopleProblem = null;
      this.models = null;
      // Whether the integration understood its record of who is enrolled.
      this.record = null;
      this.limits = null;
      this._peopleTicket = 0;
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
      // The words Home Assistant was asked for, and the language they were
      // asked for in. Until they land -- and if they never do -- the page
      // speaks from FLOOR.
      this._words = null;
      this._wordsAt = null;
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
      // Asked for here and not awaited anywhere: the page is painted from
      // the floor and drawn again when the answer lands. A round trip to
      // the websocket is not allowed to stand between a click on the
      // sidebar and a picture of the doorstep.
      this._fetchWords();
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

    /** Stops every live picture this page has open. */
    stopWatching() {
      for (const stop of [...this.streams]) stop();
    }

    connectedCallback() {
      this._gone = false;
      // Registered here and dropped on the way out, so a page that comes
      // back does not end up with two of each.
      // Only where the host really offers them. The page is also run
      // headless, against a `window` that is barely one, and a feature
      // that is not there is not a reason to fail to draw anything.
      this._leaving = () => this.stopWatching();
      this._hiding = () => {
        if (document.hidden) this.stopWatching();
      };
      _on(window, "pagehide", this._leaving);
      _on(document, "visibilitychange", this._hiding);
      this._timer = window.setInterval(() => {
        if (!document.hidden) this._refresh();
      }, POLL_MS);
      this._watchLate();
      if (!this._hass) return;
      // Back on the page without ever having been told its words: the
      // connection that refused them may well be up again now.
      if (!this._words) {
        this._wordsAt = null;
        this._fetchWords();
      }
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
      this.stopWatching();
      if (this._leaving) {
        _off(window, "pagehide", this._leaving);
        this._leaving = null;
      }
      if (this._hiding) {
        _off(document, "visibilitychange", this._hiding);
        this._hiding = null;
      }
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
      // Three steps down, and the last two are what keep a key off the
      // screen: what Home Assistant was asked for, the English underneath
      // it, and only then the key itself, which is a fault in this file
      // rather than a missing translation. An empty string falls through
      // too, on purpose -- a blank label says less than an English one.
      const text = (this._words && this._words[key]) || FLOOR[key] || key;
      return text.replace(/\{(\w+)\}/g, (_, name) => (name in vars ? vars[name] : ""));
    }

    // Asked for once per language, and never waited for. A refusal counts as
    // an answer: a page that cannot reach the websocket would otherwise ask
    // again on every state change -- three seconds apart, for as long as it
    // is left open -- and coming back to the page is what tries again.
    async _fetchWords() {
      const language = this._language();
      if (this._wordsAt === language) return;
      this._wordsAt = language;
      let answer;
      try {
        answer = await this._hass.callWS(wordsRequest(language));
      } catch (err) {
        return; // FLOOR stands, which is what it is there for.
      }
      // Gone from the screen, or asked again for another language since.
      if (this._gone || this._wordsAt !== language) return;
      const words = {};
      for (const [key, text] of Object.entries((answer && answer.resources) || {})) {
        if (key.startsWith(WORDS_PREFIX)) words[key.slice(WORDS_PREFIX.length)] = text;
      }
      this._words = words;
      // What is on the screen was built from the floor, and both the bar's
      // labels and a tab's own are settled where they are built: they are
      // built again rather than left in a language nobody asked for.
      this._barKey = null;
      this._shown = null;
      this._draw();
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

    /* -- the calibration, which is a conversation rather than a setting ----
     *
     * It lives here rather than in a form because it takes minutes, asks
     * the person to walk away from the screen twice, and can end by
     * deciding nothing -- none of which a row in a settings list can say.
     */

    calibrateReset(step = "idle") {
      this.cal = {
        step, busy: false, near: null, far: null, result: null, error: null,
        // The distance, fitted from the two stands just walked. It lives
        // here and not in the settings until the measurement is accepted,
        // because accepting is what writes both of them.
        howFar: null,
      };
      this._draw();
    }

    namingReset() {
      this.nameCal = { busy: false, bars: null, error: null };
      this._draw();
    }

    // Reads this door's own clips. Minutes, and the page may be left in
    // the meantime -- so what comes back is thrown away if another
    // peephole has been chosen since, rather than written into a card
    // nobody is looking at.
    async measureNaming() {
      const entry = this.entry;
      if (!entry || this.nameCal.busy) return;
      this.nameCal = { busy: true, bars: null, error: null };
      this._draw();
      let answer = null;
      let problem = null;
      try {
        answer = await this._hass.callWS({
          type: `${DOMAIN}/face/calibrate/naming`,
          entry_id: entry.entry_id,
        });
      } catch (err) {
        problem = (err && err.message) || String(err);
      }
      if (entry !== this.entry) return;
      this.nameCal = { busy: false, bars: answer, error: problem };
      this._draw();
    }

    async namingKeep() {
      const entry = this.entry;
      if (!entry || this.nameCal.busy) return;
      this.nameCal.busy = true;
      this._draw();
      try {
        const settings = await this._hass.callWS({
          type: `${DOMAIN}/face/calibrate/naming/accept`,
          entry_id: entry.entry_id,
        });
        if (entry !== this.entry) return;
        this.setSettings(settings);
        this.namingReset();
        return;
      } catch (err) {
        if (entry !== this.entry) return;
        this.nameCal.error = (err && err.message) || String(err);
      }
      this.nameCal.busy = false;
      this._draw();
    }

    // How far away the two stands were. Nothing is taken and nothing is
    // woken: the eyes were returned with every face found on the way, so
    // this is the one number only the person who walked it knows.
    async calibrateHowFar(near, far) {
      const entry = this.entry;
      if (!entry || this.cal.busy) return;
      this.cal.busy = true;
      this.cal.error = null;
      this._draw();
      try {
        const answer = await this._hass.callWS({
          type: `${DOMAIN}/face/calibrate/distance`,
          entry_id: entry.entry_id,
          near_metres: near,
          far_metres: far,
        });
        if (entry !== this.entry) return;
        this.cal.howFar = answer;
      } catch (err) {
        if (entry !== this.entry) return;
        this.cal.error = (err && err.message) || String(err);
      }
      this.cal.busy = false;
      this._draw();
    }

    async calibrateForgetDistance() {
      const entry = this.entry;
      if (!entry || this.cal.busy) return;
      this.cal.busy = true;
      this._draw();
      try {
        const settings = await this._hass.callWS({
          type: `${DOMAIN}/face/calibrate/distance/forget`,
          entry_id: entry.entry_id,
        });
        if (entry !== this.entry) return;
        this.setSettings(settings);
      } catch (err) {
        if (entry !== this.entry) return;
        this.cal.error = (err && err.message) || String(err);
      }
      this.cal.busy = false;
      this._draw();
    }

    async calibrate(phase) {
      const entry = this.entry;
      if (!entry || this.cal.busy) return;
      this.cal.busy = true;
      this.cal.error = null;
      this._draw();
      let answer = null;
      let problem = null;
      try {
        answer = await this._hass.callWS({
          type: `${DOMAIN}/face/calibrate/phase`,
          entry_id: entry.entry_id,
          phase,
        });
      } catch (err) {
        problem = (err && err.message) || String(err);
      }
      // The page may have been left, or another peephole chosen, during the
      // minute this took. Writing into it then would move a card nobody is
      // looking at and lose the one they are.
      if (entry !== this.entry) return;
      this.cal.busy = false;
      if (problem) {
        this.cal.error = problem;
      } else if (phase === "near") {
        this.cal.near = answer;
        this.cal.step = "far";
      } else {
        this.cal.far = answer;
        this.cal.result = answer.choice;
        this.cal.step = "result";
      }
      this._draw();
    }

    async calibrateKeep() {
      const entry = this.entry;
      if (!entry || this.cal.busy) return;
      this.cal.busy = true;
      this._draw();
      try {
        const settings = await this._hass.callWS({
          type: `${DOMAIN}/face/calibrate/accept`,
          entry_id: entry.entry_id,
        });
        if (entry !== this.entry) return;
        this.setSettings(settings);
        this.calibrateReset();
        return;
      } catch (err) {
        if (entry !== this.entry) return;
        this.cal.error = (err && err.message) || String(err);
      }
      this.cal.busy = false;
      this._draw();
    }

    // The people, their photographs and whether the models are installed.
    // Never polled: nothing but this page changes any of it, and every
    // thumbnail travels with the answer -- asking again every few seconds
    // would send the household's faces over and over for news that cannot
    // have happened. It is asked for when the tab opens and after every
    // change made on it.
    async refreshPeople(force) {
      if (!this._hass || this._gone) return;
      if (!force && this.people) return;
      const ticket = ++this._peopleTicket;
      try {
        const answer = await this._hass.callWS({ type: `${DOMAIN}/people` });
        if (ticket !== this._peopleTicket || this._gone) return;
        this.people = (answer && answer.people) || [];
        this.models = (answer && answer.models) || null;
        this.record = (answer && answer.record) || null;
        this.limits = (answer && answer.limits) || null;
        this.peopleProblem = null;
      } catch (err) {
        if (ticket !== this._peopleTicket || this._gone) return;
        this.peopleProblem = (err && err.message) || String(err);
      }
      this._draw();
    }

    // What the add-on is doing. Asked when the faces tab opens and again
    // after an install; never polled, because nothing but this page and the
    // add-on store itself changes it, and a question a second apart would
    // list the Supervisor's whole store each time.
    async refreshAddon(force) {
      if (!this._hass || this._gone || !this.isAdmin) return;
      if (!force && this.addon) return;
      try {
        this.addon = await this._hass.callWS({ type: `${DOMAIN}/face/addon` });
      } catch (err) {
        // Not knowing is not a failure the owner has to read about: the
        // engine inside Home Assistant works either way, and the card
        // simply stays empty until the next time the tab is opened.
        this.addon = null;
      }
      if (this._gone) return;
      this._draw();
    }

    // Downloading a container is minutes, so the page says so while it
    // waits rather than going quiet.
    async installAddon() {
      if (!this._hass || this._addonBusy) return;
      this._addonBusy = true;
      this.addon = { ...(this.addon || {}), state: "installing", why: null };
      this._draw();
      try {
        this.addon = await this._hass.callWS({
          type: `${DOMAIN}/face/addon/install`,
        });
      } catch (err) {
        this.addon = { ...(this.addon || {}), state: "install_failed", why: null };
      }
      this._addonBusy = false;
      if (this._gone) return;
      this._draw();
    }

    // One call, and what it refused if it refused. The message is a code
    // the page has wording for, so it is never swallowed and never shown
    // raw when there is a sentence for it.
    async peopleAction(action, payload) {
      if (!this._hass) return { result: null, problem: null };
      try {
        const result = await this._hass.callWS({
          type: `${DOMAIN}/people/${action}`,
          ...payload,
        });
        return { result, problem: null };
      } catch (err) {
        return { result: null, problem: (err && err.message) || String(err) };
      }
    }

    // A code from the integration, in the user's language. A code nobody
    // has wording for is shown as it came rather than as its own key: the
    // owner can at least read it to somebody.
    wordFor(prefix, code) {
      if (!code) return "";
      const key = `${prefix}${code}`;
      const text = this.t(key);
      return text === key ? String(code) : text;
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
    // And a tab about a feature this installation cannot have is not on the
    // bar at all. Home Assistant Container and Core have no Supervisor, so
    // no add-on and no face recognition; the owner asked for the option to
    // be gone there rather than present and refusing, and a tab that opens
    // to say "not here" is still an option on the screen.
    _tabs() {
      return TABS.filter(
        (tab) =>
          (!tab.admin || this.isAdmin) && (!tab.needsFaces || this.facesPossible),
      );
    }

    // Carried by the entry listing rather than by the settings: it is the
    // first thing the page is told, and on an installation with no add-on
    // the settings have no face key in them to read an answer off. Unknown
    // reads as "not yet", so the tab appears when the answer arrives rather
    // than flashing up and being taken away.
    get facesPossible() {
      return !!(this.entry && this.entry.faces);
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
  // The one part of the faces tab that is pure words rather than drawing,
  // put where a test can reach it without a browser.
  ImouVd1Panel.FACES = { refusal, readingOf };

  if (!customElements.get("imou-vd1-panel")) {
    customElements.define("imou-vd1-panel", ImouVd1Panel);
  }
})();
