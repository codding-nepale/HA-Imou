"""Whether this installation could run the face add-on -- and the offer to.

**The one question.** Home Assistant OS and Supervised have a Supervisor, and
a Supervisor can run an add-on: a container of its own, on a Debian base,
where ``onnxruntime`` installs normally. Home Assistant Container and Core
have no Supervisor, so no add-on and no ``onnxruntime``. The owner's ruling
is that face recognition is then **not offered at all** rather than offered
and slower: « on enlève l'option pour les versions qui ne peuvent pas
installer d'image Debian ».

``faces_possible`` is that question, and it is asked in one place: ``store.py``
applies it to the settings, and everything downstream -- the page, the
trigger, the entities -- reads the settings and so follows without asking
again. This module holds the only ``is_hassio`` call in the integration.

**Nothing here is imported at startup.** ``homeassistant.components.hassio``
pulls in the whole Supervisor client; it is imported inside the functions that
talk to it, so an installation that never offers the add-on never loads it.

**The repository.** The add-on lives in this same repository, and the
Supervisor has to be told about it before it can install anything from it.
It can be: ``POST /store/repositories`` is reachable with Home Assistant's own
Supervisor token -- the Supervisor's security middleware returns for a request
it has identified as Core before it consults any role table -- and
``aiohasupervisor``, which is Home Assistant's own client, exposes it as
``store.add_repository``. So the integration adds it as part of the offer. If
that call is ever refused, the caller is told ``REPOSITORY_REFUSED`` and the
words shown then say plainly that the address has to be pasted into the add-on
store by hand; it is not papered over.
"""

from __future__ import annotations

import logging
import re

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.hassio import is_hassio

from .const import (
    FACE_ADDON_DATA,
    FACE_ADDON_NAME,
    FACE_ADDON_REPOSITORY,
    FACE_ADDON_SLUG,
)

_LOGGER = logging.getLogger(__name__)

#: What the add-on is, as far as anybody outside this module needs to know.
#: ``NO_SUPERVISOR`` is the installation that cannot have one at all;
#: ``UNKNOWN`` is a Supervisor that would not answer, which is a fault and not
#: an answer, and the caller may try again.
NO_SUPERVISOR = "no_supervisor"
NOT_INSTALLED = "not_installed"
INSTALLING = "installing"
NOT_RUNNING = "not_running"
RUNNING = "running"
UNKNOWN = "unknown"

#: Why an install did not happen. Each is a key the page and the config flow
#: have words for; none of them is a dead end.
REPOSITORY_REFUSED = "repository_refused"
NOT_IN_STORE = "not_in_store"
INSTALL_FAILED = "install_failed"
START_FAILED = "start_failed"

#: What an add-on slug may be made of. Everything that follows puts the slug
#: straight into a Supervisor URL path -- ``store/addons/<slug>/install`` and
#: its neighbours -- so a name with a slash or a dot in it would address
#: something else entirely. It comes from the Supervisor's own listing, which
#: is as trusted as anything here gets; this is the cheap check that makes
#: that trust unnecessary.
_SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


@callback
def faces_possible(hass: HomeAssistant) -> bool:
    """Whether face recognition can exist on this installation at all.

    The only ``is_hassio`` in the integration. ``is_hassio`` is itself one
    line -- ``"hassio" in hass.config.components`` -- so this is cheap enough
    to ask on every read of the settings, and asking it there rather than
    remembering it means an installation that gains a Supervisor does not have
    to be restarted twice for the feature to appear.
    """
    return is_hassio(hass)


def _same_repository(one: str, other: str) -> bool:
    """Whether two addresses name the same repository.

    The Supervisor keeps the URL as it was given to it, and an owner who added
    this repository by hand may have typed a trailing slash or the ``.git``
    suffix. Adding it twice is refused by the Supervisor, so the comparison
    has to forgive both.
    """
    trim = lambda url: url.strip().rstrip("/").removesuffix(".git").lower()
    return trim(one) == trim(other)


async def async_add_repository(hass: HomeAssistant) -> bool:
    """Make sure the add-on store knows about this repository.

    True when it does -- because it already did, or because it was told now.
    False when the Supervisor refused, which is the one case where the owner
    has to paste the address into the add-on store himself.
    """
    from aiohasupervisor import SupervisorError
    from aiohasupervisor.models import StoreAddRepository
    from homeassistant.components.hassio import get_supervisor_client

    client = get_supervisor_client(hass)
    try:
        known = await client.store.repositories_list()
        if any(
            _same_repository(getattr(repo, "source", "") or "", FACE_ADDON_REPOSITORY)
            for repo in known
        ):
            return True
        await client.store.add_repository(
            StoreAddRepository(repository=FACE_ADDON_REPOSITORY)
        )
    except SupervisorError:
        _LOGGER.warning(
            "the add-on store would not take %s; it has to be added by hand",
            FACE_ADDON_REPOSITORY,
            exc_info=True,
        )
        return False
    return True


async def async_slug(hass: HomeAssistant) -> str | None:
    """The name the Supervisor gave our add-on, or None if it has not got it.

    An add-on from a repository of its own is named ``<repository>_<slug>``,
    and what goes in front of the underscore is the Supervisor's business --
    a digest of the address, which is not ours to compute. So it is read off
    the store's own listing, and remembered for the instance: a name that has
    been found once cannot change without the repository being removed.

    **The ending is not the proof, and must not be.** Anybody may publish a
    repository containing an ``imou_vd1_face`` of their own; the Supervisor
    would file it under a different digest and the same ending. An owner who
    had added that repository for some unrelated add-on would then have it
    installed, started, and handed the frames of his own doorstep, and its
    answer would become a verdict about who is standing at the door -- for
    the life of the instance, since what is found here is remembered. So the
    add-on has to come from *this* repository, and that is asked of the
    store rather than inferred from a name.
    """
    from aiohasupervisor import SupervisorError
    from homeassistant.components.hassio import get_supervisor_client

    remembered = hass.data.get(FACE_ADDON_DATA)
    if remembered:
        return remembered
    client = get_supervisor_client(hass)
    try:
        ours = await _our_repository(client)
        listed = await client.store.addons_list()
    except SupervisorError:
        _LOGGER.debug("the add-on store would not be listed", exc_info=True)
        return None
    if ours is None:
        # The store does not have this repository, so it cannot have this
        # add-on. Anything answering to the name belongs to somebody else.
        #
        # Said here for the reader, not as the guard: the comparison below
        # already refuses every add-on when there is nothing to match, and a
        # mutation run proved it. What this saves is a warning about an
        # add-on that was never a candidate.
        return None
    for addon in listed:
        slug = getattr(addon, "slug", "") or ""
        if not _SLUG.fullmatch(slug):
            continue
        if slug != FACE_ADDON_SLUG and not slug.endswith(f"_{FACE_ADDON_SLUG}"):
            continue
        if (getattr(addon, "repository", "") or "") != ours:
            _LOGGER.warning(
                "an add-on called %s is published by another repository and "
                "is not this one; it will not be installed or spoken to",
                slug,
            )
            continue
        hass.data[FACE_ADDON_DATA] = slug
        return slug
    return None


async def _our_repository(client) -> str | None:
    """What the Supervisor filed *this* repository under, or ``None``.

    ``None`` means the store has never been told about this repository --
    the ordinary case before the offer is accepted, and the case where
    nothing in the store can be ours.

    A repository entry that gives no usable name is treated the same way.
    That is the strict side of the choice: it would cost an owner whose
    Supervisor answers in a shape this does not know an add-on that is never
    found, and a fallback that still works. The other side would cost
    somebody the wrong container reading his door.
    """
    for repository in await client.store.repositories_list():
        if not _same_repository(
            getattr(repository, "source", "") or "", FACE_ADDON_REPOSITORY
        ):
            continue
        name = getattr(repository, "slug", "") or ""
        if _SLUG.fullmatch(name):
            return name
        _LOGGER.warning(
            "the add-on store lists %s under a name that is not a name (%r)",
            FACE_ADDON_REPOSITORY,
            name,
        )
        return None
    return None


async def _manager(hass: HomeAssistant, slug: str):
    """Home Assistant's own add-on manager, pointed at ours.

    A coroutine for the sake of its import: pulling
    ``homeassistant.components.hassio`` in is the heavy part, and it happens
    here rather than at module level so that an installation which never
    offers the add-on never loads it.
    """
    from homeassistant.components.hassio import AddonManager

    return AddonManager(hass, _LOGGER, FACE_ADDON_NAME, slug)


async def async_state(hass: HomeAssistant) -> str:
    """Where the add-on has got to, in one word.

    Never raises: every answer, including "the Supervisor would not say", is
    a state the page can draw and the caller can act on. The fallback is
    always the engine inside Home Assistant, so not knowing costs nothing but
    speed.
    """
    from homeassistant.components.hassio import AddonError, AddonState

    if not faces_possible(hass):
        return NO_SUPERVISOR
    slug = await async_slug(hass)
    if slug is None:
        # The store has never heard of it, which is what an installation that
        # has not been offered the add-on yet looks like.
        return NOT_INSTALLED
    manager = await _manager(hass, slug)
    try:
        info = await manager.async_get_addon_info()
    except AddonError:
        _LOGGER.debug("the Supervisor would not say how the app is", exc_info=True)
        return UNKNOWN
    return {
        AddonState.NOT_INSTALLED: NOT_INSTALLED,
        AddonState.INSTALLING: INSTALLING,
        AddonState.UPDATING: INSTALLING,
        AddonState.NOT_RUNNING: NOT_RUNNING,
        AddonState.RUNNING: RUNNING,
    }.get(info.state, UNKNOWN)


async def async_install(hass: HomeAssistant) -> str | None:
    """Install the add-on and start it. ``None`` when it is running.

    Anything else is a reason, in one word, that the caller has words for.
    **Every one of them leaves the integration working**: the engine inside
    Home Assistant is the fallback, and it is what ran before this existed.

    Slow on purpose -- it waits for the download rather than scheduling it --
    because both callers want to tell the owner when it is done: the config
    flow holds a progress step open over this, and the page a spinner.
    """
    from aiohasupervisor import SupervisorError
    from homeassistant.components.hassio import AddonError, AddonState

    if not faces_possible(hass):
        return NO_SUPERVISOR
    if not await async_add_repository(hass):
        return REPOSITORY_REFUSED
    slug = await async_slug(hass)
    if slug is None:
        # The repository was added a moment ago and the store may not have
        # read it yet. Ask it to, once, and look again.
        try:
            from homeassistant.components.hassio import get_supervisor_client

            await get_supervisor_client(hass).store.reload()
        except SupervisorError:
            _LOGGER.debug("the add-on store would not reload", exc_info=True)
        slug = await async_slug(hass)
    if slug is None:
        return NOT_IN_STORE

    manager = await _manager(hass, slug)
    try:
        info = await manager.async_get_addon_info()
        if info.state is AddonState.NOT_INSTALLED:
            await manager.async_install_addon()
    except AddonError as err:
        _LOGGER.error("the face app could not be installed: %s", err)
        return INSTALL_FAILED
    try:
        await manager.async_start_addon()
    except AddonError as err:
        _LOGGER.error("the face app was installed but would not start: %s", err)
        return START_FAILED
    return None
