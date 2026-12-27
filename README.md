# Imou (local) — Home Assistant integration

**Local** live view for **Imou** cameras — written for and measured on the
**VD1** door viewer, and no longer restricted to it: the setup lists every
camera on your account, because what decides whether one can be watched
locally is whether it answers on its own video port, not what the model is
called. Only the VD1 has been tested; another model may well work, and the
setup will tell you plainly if it does not.

With **automatic wake-up and sleep**: the peephole sleeps, wakes when you open the camera, and
goes back to sleep when nobody is watching — just like the app, without
draining the battery.

> At install time you only enter your **App ID** and **App Secret** from the
> Imou Open Platform. The integration discovers the VD1, retrieves and
> decrypts its local password, and configures everything automatically.

## What is local, what is not

| Function | Path |
|---|---|
| **Live video** | 100% local (port 8086, H.265 from the device, never through the cloud) |
| **Wake-up** | Imou cloud (one API call per viewing — the only possible path on this hardware) |
| **Events** (doorbell, motion) | Cloud push to a Home Assistant webhook |
| **Status, battery** | Cloud read, every 30 min |

The VD1 exposes **no RTSP and no ONVIF**, and **cannot** be woken locally
(verified: Wake-on-LAN, Dahua discovery, etc. — nothing works). Cloud wake-up
is therefore structural, not a design choice. It costs one API call per
viewing, negligible against the monthly free tier.

## Requirements

- Home Assistant 2024.11 or newer (bundled go2rtc).
- `ffmpeg` available (shipped with Home Assistant OS).
- An **Imou Open Platform** account (open.imoulife.com) with an app, for the
  App ID and App Secret.
- For **push events**: Home Assistant reachable from the internet (Nabu Casa,
  reverse proxy, Cloudflare Tunnel…). Local live view works without it.

The integration installs **numpy** for every user, whether or not face
recognition is ever switched on. Home Assistant normally ships it already.

It is required as `numpy>=1.26.0`, and must not be pinned with `==`: Home
Assistant fixes its own numpy version (1.26.4 in 2024.11, 2.3.2 later), a pin
that differs from it cannot be installed, and `hassfest` rejects `==` in a
custom integration on a package Home Assistant ships. A floor lets numpy
follow Home Assistant.

## Entities

- **Camera** — the local live view (H.264, full 2880×1620 by default; see
  *Video format* below).
- **Camera "… assistants"** — the same view at 1280×720 with a silent AAC
  track, for Alexa, Google and HomeKit. Hidden, and kept off the device
  page; see *Voice assistants* below.
- **Sensors** — status (`online`/`sleep`/`offline`), battery, wake-ups over
  the rolling hour (diagnostic).
- **Buttons** — Wake now, Reboot.
- **Action** — *Prepare live view*, on the camera itself; see below.
- **Event** — Doorbell. **Binary sensor** — Motion. *(Via cloud push; the
  exact doorbell event type is confirmed under real conditions.)*

## Why the first click takes a dozen seconds, and how to spend them early

Measured on a real installation, from the click to the first picture:

| | |
|---|---|
| probing the local port | 0.6 s |
| **the cloud waking the peephole** | **5.6 s** |
| local session and ffmpeg | 0.7 s |
| **waiting for the peephole's keyframe** (it emits one every four seconds) | **4.2 s** |
| ffmpeg's first output | 1.4 s |
| **total** | **≈ 12.5 s** |

Ten of those twelve seconds are the hardware: a battery peephole has to bring
its radio up, and then it only starts a decodable picture at its next
keyframe. No setting shortens either. WebRTC is not the problem — it waits
patiently and answers the moment video exists.

So the only way a click can feel instant is for the peephole to be already up
when it arrives. That is what **Prepare live view** is for. It is an action on
the camera, not a button beside it: `imou_vd1_local.prepare`, targeting the
camera entity. It brings the whole chain up and holds it ready for thirty
seconds, and the thumbnail shows how far along it is. If nobody comes to
watch, the peephole goes back to sleep on its own — nothing stays lit by
accident.

**On a dashboard you never have to call it.** The integration adds a small
script to the interface which watches for the moment just before the click,
on any card bound to the camera — the card you were going to click anyway, so
there is nothing to place and nothing to configure:

- **with a mouse**, the pointer coming to rest on that card starts the warm-up;
- **on a phone**, where nothing can hover, the finger landing on it does, and
  whatever the card was already configured to do on a tap still happens,
  navigation included.

Hovering buys about twelve seconds, so a click that comes sooner still lands
on a view with nothing to show yet. The camera publishes how far along it is
while it comes up — `warming_up`, `warm_up_percent`, `warm_up_phase` — and the
same script draws them over the player: a ring that turns, a bar that slides,
a number that counts, and the step being waited on. They travel the connection
the interface already holds open, so unlike the still picture behind them they
are never a frozen number over a frozen frame. The moment there is video they
are gone.

The same applies to voice assistants: the warm-up now starts on the *first*
word Alexa says — the directive asking for a stream — instead of when it
first fetches a segment. An Echo Show that found an empty playlist used to
report the camera unavailable and come back a minute later, cold again.

## Turn "Preload stream" OFF

In *Settings → Devices & Services → Entities → the camera → cog → Advanced*,
leave **Preload stream** disabled.

The VD1 is a battery peephole that sleeps. Preloading tells Home Assistant and
go2rtc to hold the stream open permanently: the peephole never sleeps, the
battery drains, and every failed reconnection wakes it again. It also makes
go2rtc's `preload.enable` call time out, because this stream only comes up
once something asks for it.

## Going back to sleep

The peephole sleeps a few seconds after the **last viewer** disconnects. Only
real viewers count — Home Assistant's stream worker and go2rtc. The thumbnail
refresher reads the stream as a *tap*: it takes whatever is already flowing,
never starts the pipeline and never defers the sleep. Otherwise a dashboard
left open, refreshing its thumbnail every few seconds, would reset the
shutdown timer forever and the peephole would never sleep.

The delay is the **cool-down** in the integration options (10 s by default).
Expect up to half a minute on top, which is go2rtc and Home Assistant letting
go of their own ends.

## When the peephole is off the door

Charging a VD1 means lifting it off its mount, and for that hour there is no
camera at the doorway. What that used to look like from here was a live view
that turned a spinner for twenty-eight seconds and then failed, recordings
missed with "the camera did not come up", and — once — eleven hours in which
only reloading the integration brought the peephole back.

Two things changed.

**A run that produces no picture is given up on.** The pipeline has a budget
of its own from the moment ffmpeg starts, and the awaits that could outlive
it (the cloud call for the local password, the connection to port 8086) are
bounded. A run that comes to nothing is torn down and said out loud, so the
next viewer starts clean instead of attaching to a pipeline that will never
speak. That is what needed the reload.

**Two empty runs in a row and the peephole is left alone for a minute.** The
live view then refuses immediately, with the reason in the body of the
answer and in the camera's `not_watching_because` attribute; recordings are
given up at once with the same words, where they used to cost two wake-ups
and seventy-five seconds of waiting first. The first run that does produce a
picture opens everything again, with nothing to press.

The rule the code keeps, and tests: **only something measured ever refuses.
Not knowing never does.** A peephole that will not show the doorway because
it is unsure would be worse than one that shows a stall.

### Telling "on charge" from "off the door"

They are not the same thing, and only the first looks answerable. This
peephole declares a `power.mode.changed` event ("supply mode changed") and
reports `power.battery.info` to the webhook about once a minute while it is
awake, free, in rows of `category`, `type` and `elecPercent`. What those
fields read while it is on a charger is the one thing nobody has measured —
the library underneath keeps the percentage and discards the rest — so
nothing here blocks on them yet. `charge.py` writes down each new shape it
sees, once, with nothing in the line that could be a secret; a charge should
therefore produce the reading, and filling in `CHARGE_FIELD` is the whole of
turning it on.

Nothing the device declares answers the second question at all: there is no
tamper event, no dismount event, no mount state. The failure half above is
what covers it today, by noticing that the door cannot be seen rather than
by being told why.

## Recording to this Home Assistant

The VD1 has a card slot but no card, and Imou's cloud storage is a
subscription. So the integration records to **this Home Assistant's own
disk**, and adds an **Imou** entry to the sidebar — *Live*, *Recordings*,
*Settings* — to drive it.

**Nothing is recorded until you choose what should start a recording.** There
is no default trigger, no default schedule and nothing to switch off: a fresh
install writes no file, ever, until someone picks an entity on the *Settings*
tab. The notification you get after installing says the same thing.

What you can choose there:

- **An entity and the state it has to reach.** Motion is offered first
  because it is the common case, but anything Home Assistant knows about
  works — a button, a presence sensor, another camera's detection.

  > **On a battery peephole, check the device first.** A VD1 left in a
  > saving mode sleeps and watches nothing: it analyses nothing, reports
  > nothing, and the motion sensor here will never move, however the
  > trigger is set. Detection runs only in always-on video, and that is
  > paid for in battery — weeks of life rather than months.
  >
  > The **Always-on video** switch turns it on from here, on a device
  > that says it has the setting. Turning it off goes by whatever door
  > the peephole actually has, and that is the device's answer rather
  > than ours. First choice is to put the power mode back to what it
  > was. **A VD1 accepts exactly one value there — always-on video —**
  > so that door does not open.
  >
  > The second door is an *action* rather than a setting:
  > `power.mode.switch` says which supply the peephole is living on, and
  > the mode follows from that. Where a device offers it, that is what
  > gets used, and the mode it reports back is the one shown here.
  >
  > **A VD1 has neither door.** It accepts the single value 10 in its
  > power mode and declares no action at all in the power domain. A third
  > way was tried on a real one — making the device's own condition for
  > saving power true, by putting `power.mode.saveThreshold` above the
  > charge with `power.mode.autoSave` on. The cloud accepted both
  > settings without complaint and the mode did not move, then or after.
  > It is not attempted any more: a setting that is accepted and does
  > nothing is worse than a refusal, because it looks like it worked.
  >
  > So on such a device the switch shows the mode — which the peephole
  > does change by itself — and refuses to turn off with a sentence
  > saying why, rather than writing settings that do nothing. For what
  > it is worth, Imou's own Home Assistant integration offers no control
  > over the power mode on any device: its capability map carries the
  > battery level and nothing else of the power domain.
  >
  > If it declares no way out at all, the switch says so and names what
  > it does declare — both the settings and the actions — instead of
  > letting the cloud answer with a code. The
  > `imou_vd1_local.capabilities` action lists the lot: every setting
  > with the values it accepts, every action with the inputs it takes,
  > and every event it can send. It carries no address, no identifier
  > and no token, so it can be pasted into an issue as it stands.

- **An exception**: *do not record while **that** entity is **that** state*.
  It covers the case the peephole was bought for — something moves, but
  you are already at the door. It is read twice: a recording that has not
  started does not start, and one that is already running is cut short.
- **How long a clip lasts**, 30 seconds by default.
- **Continuous recording**, off by default, cut into segments (10 minutes by
  default) so retention can delete whole files instead of truncating one.
  The exception above does not cut a continuous recording short: stopping
  one ends the loop for good, and nobody asking not to be filmed while they
  are at the door asked for recording to stay off afterwards.
- **Hold ready**, off by default: keeps the peephole awake so a recording
  starts at once instead of a dozen seconds later, and gives each clip the
  seconds *before* the trigger — around ten, depending on how Home Assistant
  cuts its video segments. That matters here: motion reaches Home Assistant
  through Imou's cloud, so the trigger is always a little late, and what you
  wanted to see is in the seconds the stream had already buffered. Those
  seconds build up as the stream runs, though: the full span needs three
  segments behind it, roughly the first twenty seconds of being held, so a
  clip triggered immediately after you switch this on gets less, or none.
  See the cost below.
- **Retention**: at most N days (14) *and* at most M gigabytes (5), first
  bound reached wins. Clips you pin on the *Recordings* tab are exempt from
  both.

Two actions do the same work from your own automations, on the camera
entity: `imou_vd1_local.record` (with a `duration`) and
`imou_vd1_local.stop_record`. The page and the actions share one engine —
neither is a second code path. With continuous recording on, `stop_record`
ends the file being written and the next segment opens within a few seconds:
the switch is the standing instruction, so turn it off to stop for good.

### Where the files go

```
<your media folder>/imou_vd1_local/<camera>/2026-12-21/08-14-32.mp4
```

Under Home Assistant's `media` folder, so the media browser, the mobile app
and casting to a screen all work with no extra plumbing. The date and time in
the name are Home Assistant's **local** clock, the same one retention reads
ages from.

Clips are always **H.264**, even when the live view is set to `copy`: an
`.mp4` holding raw H.265 is a file almost no browser will play. With the live
view in `copy` the recording is taken from the 1280×720 assistants' feed; set
the live view to `h264` and clips follow the full-resolution stream instead.

Nothing is uploaded anywhere. The clips are written locally and stay there.

### What continuous recording costs

**Disk.** About 2 Mbit/s, measured (a two-second HLS segment weighed around
500 KB at start-up). The 5 GB bound is therefore roughly **5 to 6 hours** at
full resolution, and appreciably more at 720p. Whichever bound you raise,
raise it knowing a full disk takes the whole of Home Assistant down with it.

**Battery.** This is the one that matters: recording continuously means the
peephole never sleeps, and so does *Hold ready*. The *Settings* tab prints
what an hour awake costs this battery — but that figure is **measured on your
own peephole, and absent until it has been**. No constant is shipped in its
place, because nobody has measured this hardware and a made-up number on the
very screen that warns you would be worse than silence.

Measuring it takes roughly **two and a half hours of genuinely held-awake
time, in stretches of half an hour or more**. That is not a conservative
estimate, it is arithmetic: the battery is read from the cloud every 30
minutes and moves only in whole percent, so a shorter stretch cannot hold two
readings far enough apart to mean anything, and five such stretches are
needed before a range can be drawn. **Thirty-second clips on motion never add
up to it**, which is the honest way of saying that in ordinary use the figure
stays blank. It fills in once you have left continuous recording or *Hold
ready* on for an evening.

## Video format

The VD1 films in **H.265** at 2880×1620, fixed by the hardware (forcing H.264
through the API is not supported on this model). By default the integration
**transcodes to H.264 and keeps the full 2880×1620**, because voice
assistants and most browsers refuse HEVC. Transcoding runs only while someone
is watching, and uses VAAPI when `/dev/dri/renderD128` exists, software
`libx264` otherwise — measured at 3.2× real time on two cores, so a GPU is
not required.

Scaling down buys nothing: the same capture transcodes at 3.4× real time at
1080p, because the bottleneck is decoding the 2880×1620 HEVC, not encoding.
Voice assistants, which do insist on a standard resolution, have their own
720p entity (see below), so lower this only for a player or a network that
genuinely cannot take the full stream.

Codec and resolution are both in the integration options. If you only ever
watch in a browser with a working HEVC decoder, switch the codec to **copy**:
the H.265 frames are then repackaged as-is, at nearly zero CPU cost.

### Lift the veil a corridor light leaves

A landing light on a timer does not only flash. While it is on, light
scatters inside the peephole's optics and lays a grey floor over the whole
picture: on three frames from one such corridor, nothing at all was darker
than 113 counts out of 255, the lower half of the scale went unused, and the
walls, the floor and a visitor at the far end all sank into the same pale
haze. The glazed door at the end is blown out either way, and nothing brings
that back — about fifteen percent of the picture is simply gone. The other
eighty-five percent is still there, squashed into the top of the scale.

**Lift the veil a corridor light leaves**, on the settings page, measures the
most recent still and re-stretches what is left over the whole scale, live, on
the pictures you are actually watching. On those three frames it took the
black point from 113 to 34 counts and raised the contrast by 59%, without
losing a single further pixel to white. It is off by default, for two
reasons:

* **It costs processor time.** Measured on a modern desktop core, one thread,
  450 frames: the assistant's 720p encoder went from 12.2 s to 16.5 s of CPU
  (+35%, +9.5 ms a frame) and the live 1080p one from 24.2 s to 41.5 s (+72%,
  +38 ms a frame). On a small machine that is the difference between keeping
  up and not. The figures are for the filter alone; the real pipeline also
  decodes H.265, which this bench did not, so the share there is smaller.
* It changes what the picture looks like, and that should be your choice.

It never touches the **copy** codec — there are no decoded pixels to filter
there, and asking for them would turn a free passthrough into a full
re-encode — and it does not run on the VAAPI path, where the frames live in
GPU memory that no software filter can read.

It adds **no delay**: the correction is computed from frames already seen, and
the first picture out of the encoder arrives at the same moment it did before
(measured). ffmpeg's `deflicker`, which would also smooth the moment the light
switches on, buffers its whole window and costs a full second at fifteen
frames a second, so it is deliberately not used.

## Voice assistants (Alexa, Google, HomeKit)

The integration creates **two** camera entities:

| Entity | Format | For |
|---|---|---|
| `camera.<name>` | H.264, full 2880×1620, no audio | Home Assistant, browsers |
| `camera.<name>_assistants` | H.264 Main, 1280×720, silent AAC | voice assistants |

**Expose the `_assistants` one**, never the main camera. It is plumbing
rather than a second camera, so it is hidden and deliberately not attached
to the VD1 device: Home Assistant lists every entity of a device on its
page, hidden ones included, and this one has no business sitting there. Find
it under the integration's entities if you ever want to unhide it.

```yaml
alexa:
  smart_home:
    filter:
      include_entities:
        - camera.front_door_assistants
```

### Why a separate entity

Home Assistant advertises exactly one camera configuration to an assistant —
for Alexa, `alexa/capabilities.py` declares HLS 1280×720 H.264 with AAC — and
then serves whatever the camera produces, unchanged. Phone apps play anything
they can decode, so a mismatch goes unnoticed there; the dedicated hardware
holds you to the promise. An **Echo Show** answers *"a problem occurred
connecting to the device"* when it meets a 2880×1620 stream with no audio
track at all. Google's displays and HomeKit want the same H.264 baseline.

Only one pipeline ever runs: the `_assistants` entity re-encodes the main
stream, and only while an assistant is watching — measured at 9.6× real time
on two cores, since decoding H.264 costs far less than the HEVC decode
already paid upstream.

### What the assistant needs from your instance

Home Assistant must be reachable at a public **HTTPS URL on port 443 with a
trusted certificate** — no IP address, no custom port. A tunnel or reverse
proxy satisfies this; a self-signed certificate does not.

One caveat on the Alexa YAML: `select` entities have **no Alexa adapter** in
Home Assistant, so listing one exposes nothing. The registered domains are
`switch`, `light`, `climate`, `cover`, `fan`, `lock`, `number`, `sensor`
(temperature only), `binary_sensor`, `camera` and a few more.

## Doorbell and motion, and what stands in their way

These two arrive by cloud push: the Imou platform posts to a Home Assistant
webhook, which this integration registers for you at start-up. The live view
does not depend on any of it — if the push never works, everything else still
does.

Two things have to be true before a single event arrives, and the platform
tells you about neither.

**Subscribe to the message types.** On the Imou developer console
(`open.imoulife.com` outside China), under **Message Push Service**, tick
*Device Capability Messages* and *Device Status Messages*. They map one for
one onto the `callbackFlag` this integration sends. With none ticked, nothing
is delivered — and the console itself refuses to save.

**Let their prober reach you.** Before accepting an address, the platform
posts to it and takes only a 2xx answer. Anything else comes back as OP1003,
"invalid parameter", which says nothing about the real cause and sends you
looking at the parameters for an afternoon. Measured, for what it is worth: a
reserved address answering 405 is refused; two request-echo services
answering 200 are accepted; the length, the path, the scheme and the data
centre make no difference at all.

### Behind Cloudflare

This is where it usually breaks, and the symptom is identical to every other
cause.

Cloudflare's **Bot Fight Mode** serves the prober a managed challenge, which a
machine cannot solve, so the probe never returns 2xx and the address is
refused. Observed on a real instance: the prober identifies as `Java/21`, out
of Alibaba Cloud in Frankfurt, and the firewall log names `bot_fight_mode` as
the rule. It is not a user-agent problem — the *Browser Integrity Check* lets
that client through.

Bot Fight Mode cannot be scoped to a path. A WAF custom rule with the *Skip*
action does not bypass it, and neither does an exception under *Bots*: on the
free plan it is one switch for the whole zone. Three ways out, narrowest
first:

- **Allow the prober's addresses.** *Security → WAF → Tools → IP Access
  Rules*, action **Allow**. These do bypass Bot Fight Mode, and they accept
  `/24`. Two blocks were enough on the instance this was traced on:
  `47.254.179.0/24` and `47.87.128.0/24`. They may change; when events stop,
  *Security → Events* names the new source and you add its `/24`.
- **A zone of its own.** Put Home Assistant on a separate domain and turn Bot
  Fight Mode off there. Nothing else on your account is touched — worth it if
  the zone also carries something you would rather keep defended.
- **The Pro plan.** Bot Fight Mode becomes *Super* Bot Fight Mode, which a WAF
  rule can skip per path.

Whichever you choose, remember it is not only about registering once: every
event ever pushed takes the same road, and the platform gives up on an
address that keeps failing.

## Face recognition — experimental

> **It runs now, and it is not a lock.** An arrival asks the recogniser,
> the answer reaches Home Assistant as an entity and an event, faces can
> be enrolled — from a file, or from a frame the peephole itself took —
> and the whole thing can be replayed over a recorded clip to see what it
> would have said. What it cannot yet do reliably at this kind of door is
> tell a living person from a good recording, and the section below says
> why in numbers rather than in reassurances.

**Why it is built the way it is.** `onnxruntime`, which almost every project
of this kind depends on, publishes no wheel for musl and no source
distribution at all. Home Assistant OS is musl. So the engine here executes
the models with **numpy alone**: 23 hand-written operators, no binary
downloaded, nothing to install beyond the integration. Where `onnxruntime`
can be imported it is used automatically instead, for the same models and
the same results — the detector is **19.9× faster**, and a 6.5 s arrival
goes from 25.7 s of analysis to 2.5 s.

**Where face recognition is offered at all.** Only on installations with a
Supervisor: Home Assistant **OS** and **Supervised**. Container and Core do
not show the feature, and the setting is not there to be turned on. The
reason is the paragraph above: those two cannot run a Debian image, so they
would be left with the numpy path at 25.7 s an arrival, and an answer that
late at a door is not an answer. The ruling was to leave the option out
rather than offer a slow one.

**The add-on, which installs itself.** This repository is two things at
once. HACS reads it as an integration; the Supervisor reads `repository.yaml`
and finds the add-on in `addon/imou_vd1_face/`. One URL serves both, so there
is no second repository to add: when face recognition is enabled the
integration adds this repository to the add-on store and offers to install
**Imou VD1 face engine**, a Debian container where `onnxruntime` installs
normally.

Nothing is copied into that image. It owns one Python file, which holds a
socket open and carries bytes; the worker, the protocol and the engine are
run from `custom_components/imou_vd1_local/` as HACS installed it, mapped
read-only. A copy would be a second version, and the day it drifted would be
the day the door and the debug page disagreed about what the camera saw. The
add-on asks for no Supervisor token, opens no port and takes no
configuration. Declining it is an ordinary answer: the integration falls back
to its own numpy worker, and the verdict says which engine answered.

**Home Assistant listens and the add-on calls**, on a socket inside Home
Assistant's own configuration directory — which the add-on maps *read-only*.
Through a read-only mount a process may connect to a unix socket, and may
not unlink one, create a file, or bind its own; measured here rather than
assumed. So nothing can take Home Assistant's place and sit in the middle,
and the add-on needs no writable folder at all.

It began the other way, on a socket in `/share`, which is the only directory
both containers can write to — and which every add-on may ask for, all of
them running as root. One of them could have replaced that socket, passed
the handshake through to the real engine, and then read every frame of the
doorstep and rewritten every verdict. Moving the rendezvous is what closed
that; a handshake alone would not have.

The handshake is still there, because the configuration directory is mapped
by more than one kind of add-on: each end proves it holds a 32-byte secret
Home Assistant keeps there, over nonces fresh in both directions. Whatever
cannot prove it is hung up on before a worker is started, nothing of the
doorstep reaches it, and the log says so.

**The models**, all permissively licensed, which was a hard filter: YuNet
(MIT) to find a face, SFace (Apache 2.0) to turn it into a vector, and
MiniFASNet (Apache 2.0) to say whether it was alive. Each is converted ahead
of time into a bundle, downloaded on first use into Home Assistant's own
directory, and refused unless it matches a recorded SHA-256. The conversion
tool lives in `tools/`, with the exact commands and the interpreter it needs.

The bundles themselves are in this repository under `models/`, each with the
licence it is redistributed under, and are fetched over
`raw.githubusercontent.com` **at a tag**, never at a branch, so that what an
installation trusts cannot change under it. None of them is *shipped* with
the integration: HACS installs `custom_components/imou_vd1_local/` alone, so
the weights are downloaded once, by the households that enable recognition,
and never as part of an update — **80.9 MiB** where something will open the
four `model.onnx`, which is every installation that offers the feature, and
**40.5 MiB** where nothing will. The question is not "can this process
import `onnxruntime`": on Home Assistant OS it never can, and the add-on's
container always can. It is asked of the installation, not of the process.
`models/README.md` says where each came from.

**What it can and cannot stop**, said plainly, because people will wire this
to doors. A printed photograph: stopped. A face on a phone or tablet screen:
stopped — several independent signals have to fail at once. A
high-definition video replayed on a large bright screen in daylight: **this
is the hard case**, and what defeats it is reading the pulse from the skin
across a few seconds of video. That layer is now here, and the only
end-to-end run of it so far **declined to answer**: over a recorded
arrival, 44 of 48 frames carried a face and the verdict came back
*undetermined*. Read honestly, that run says less about the layer than
it looks: those 48 frames were spread over the clip at 6.3 a second,
and the pulse needs frames no more than an eighth of a second apart —
8 a second — while the camera's own clock is 12.6. The parallax measure
needs a head that turns, and the screen-grid measure needs a face bigger
than this lens makes of somebody at a door; both of those refusals
stand. What spoke was the single-frame model, at 0.953. **The temporal
layer has not yet been measured on a live arrival at a real door**, and
until it has, nobody should assume it will speak. At night, under
infrared, there is no colour and so no pulse to read at all. A worn mask
or a printed head: out of scope. **Nobody should treat any of this as a
lock**, and nothing in this integration opens one.

**What it measures at your door rather than assuming.** A peephole is a
160° fisheye and every one is mounted differently, so three things are
measured on site instead of shipped as numbers: the detection threshold
(at the value the model ships with, a real approach was found in 19
frames of 140; measured at this door it became 103 of 140), how far away
somebody is standing, and — if you ask it to — what the recogniser makes
of a clip you already have.

**What it will not pretend.** A face at a doorstep measures 15 to 93
pixels across where the identity model aligns to 112, so every match
score comes off an enlarged crop; the page says so beside the score, and
says what it costs (about 0.02 of resemblance, measured). A run that
could not settle on one face names nobody. A face the engine called a
photograph is never enrolled as anybody's.

**And who was at the door is not written down.** The event on the bus
says what happened — a living person, a photograph, nothing decided —
and never who, because Home Assistant's recorder writes the whole bus to
its database and a timestamped row per sighting naming a person is a
record of a household's comings and goings that nobody asked for. The
name reaches this integration's own entity, where an automation reads it
the moment it happens.

**On privacy, before anybody enrols anyone.** A door viewer watches a shared
landing. Faces of neighbours are other people's biometric data, and the
household exemption sits badly with common parts. The design keeps only
vectors, from which no face can be reconstructed, and never writes down a
face that matches nobody.

## Who can read the stream

The video is served over an internal Home Assistant URL carrying an
unguessable token, and the view **only answers callers on the local network**.
Home Assistant writes that URL into its logs, so the token travels wherever
your logs go; the local-only check is what keeps a leaked token useless from
the internet. Restarting Home Assistant issues a new token.

## Installation

[![Open your Home Assistant instance and open this repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=codding-nepale&repository=HA-Imou&category=integration)

The button opens this repository straight in HACS on your own instance — click
it, then **Download**.

<details>
<summary>By hand, if the button does not work</summary>

1. HACS → menu → *Custom repositories* → add
   `https://github.com/codding-nepale/HA-Imou`, category *Integration*.
2. Download "Imou (local)".

</details>

Then, in both cases:

1. Restart Home Assistant.
2. *Settings → Devices & Services → Add Integration* → Imou VD1.
3. Enter App ID, App Secret, pick the data center, then the VD1.

## Contributing

Pull requests and issues are welcome. The most useful help, in order: a
push your peephole really sends that this end does not act on, a model
of Imou camera that behaves differently from a VD1, and wording in a
language you actually speak.

This project is MIT licensed — see [LICENSE](LICENSE) — and what you
send is taken under the same terms, so there is nothing to sign and
nobody has to wonder what they gave away.

### Reporting something

Say which Home Assistant you are on, which Imou model, and what the
device was doing at the time — awake, asleep, or in always-on video.
That last one decides more than anything else: a peephole in a saving
mode analyses nothing and reports nothing, so "motion never fires" has
two completely different causes depending on it.

**Two things must not be pasted.** The stream address carries an access
token in its path (`/api/imou_vd1_local/<token>`), and the webhook
address is the only thing standing between your doorway and a stranger
with a `curl` command. Both turn up in logs. Redact them, or quote the
line the integration wrote itself — it strikes its own addresses out
before logging them, and says `<stream>` where the token was. Your
device id, App ID and App Secret are not ours to see either.

### What is where

| File | What it does |
| --- | --- |
| `api.py` | Every cloud call, and what each refusal means |
| `local_stream.py` | The ffmpeg pipeline, its waking and its going back to sleep |
| `camera.py`, `hls.py`, `http_view.py`, `turn.py` | How the picture reaches a browser, an assistant, or HomeKit |
| `coordinator.py` | What the cloud says about the device, every half hour |
| `push.py` | What arrives on the webhook, and what is let through |
| `charge.py` | Whether to ask the peephole anything at all, and what to say when not |
| `recorder.py` | One clip, continuous segments, and the battery observation |
| `estimate.py` | The battery figure, and every reason not to print one |
| `retention.py` | What gets deleted, by age and by size |
| `trigger.py` | Recording on what you picked, and holding the peephole ready |
| `levels.py` | The exposure decision, written as the filter ffmpeg is given |
| `store.py` | The recording settings, kept apart from the config entry |
| `panel.py` + `frontend/panel.js` | The sidebar page and everything on it |
| `switch.py`, `select.py`, `sensor.py`, `binary_sensor.py`, `button.py` | The entities the device itself offers |
| `translations/*.json` | Fifteen languages, plus `strings.json` for the source |

The page's wording lives with everything else's, in `strings.json` and
`translations/<language>.json` under a `panel` section, and reaches the
browser through Home Assistant's own `frontend/get_translations` — whose
category is a free string, which is what makes a section of our own
servable. English and French are filled; the other thirteen languages
fall back to English, key by key, until somebody who speaks them fills
them in. `panel.js` keeps an English copy as a floor, for the moments
before an answer arrives or when one is refused, and a test holds that
copy against `translations/en.json` word for word so it cannot drift.

### Running it from a clone

Copy or symlink `custom_components/imou_vd1_local` into your Home
Assistant's `config/custom_components/`, restart, and add the
integration.

The page and the dashboard helper are fetched with `?v=<version>`, so
**bump `PANEL_VERSION` in `panel.py` or `FRONTEND_VERSION` in
`__init__.py`** whenever you touch `frontend/`. Otherwise the browser
keeps the old file and your change simply does not appear.

### Tests

```
python -m venv .venv && .venv/bin/pip install -r requirements_test.txt
.venv/bin/python -m pytest tests/ -q
```

They run without a peephole, without an Imou account and without a
network.

One house rule, learned the hard way: **after writing a test, break the
code it covers and watch it fail.** Four tests on this branch passed
while defending nothing — each one looked right, and each was found
only by mutating the code under it. A test that cannot fail is worse
than no test, because it is counted.

The other rule is about words. Comments say *why*, not what the line
already says, and nothing claims more than was actually measured. If a
figure is a guess, the comment says it is a guess.

## License

MIT — see [LICENSE](LICENSE). Builds on `pyimouapi` (MIT, Imou team),
installed as a requirement rather than bundled, so it keeps its own terms.
Use, change and redistribute this freely; what you send back is taken under
the same licence. The local protocol was documented
through reverse engineering, informed by
[neskvern/home-assistant-imou-vd1-local](https://github.com/neskvern/home-assistant-imou-vd1-local)
(protocol facts only, code rewritten from scratch).

"Imou" is a trademark of its owner, used for identification only and implying
no affiliation or endorsement.
