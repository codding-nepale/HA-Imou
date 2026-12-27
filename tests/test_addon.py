"""The add-on: where it can exist, what the owner is told, and who installs it.

Three things are pinned here. That the feature is **absent** where no add-on
can be installed -- Home Assistant Container and Core have no Supervisor --
rather than present and refusing. That the owner is told **what it downloads
and what it costs in memory** before anything is fetched, and that saying no
is an answer the integration carries on from. And that the add-on store is
told about this repository by the integration itself, so that installing the
integration is the only thing the owner has to do.
"""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from homeassistant.data_entry_flow import FlowResultType

from custom_components.imou_vd1_local import supervisor
from custom_components.imou_vd1_local.const import (
    CLOUD_HOSTS,
    DOMAIN,
    FACE_ADDON_REPOSITORY,
    FACE_ADDON_SLUG,
)

HERE = pathlib.Path(__file__).resolve().parent.parent
INTEGRATION = HERE / "custom_components" / DOMAIN


# -- the one question ---------------------------------------------------------


async def test_the_question_is_whether_home_assistant_has_a_supervisor(hass):
    """Asked for real, with no patch over it.

    Every other test in the suite runs with the answer forced, so this is the
    one that holds ``faces_possible`` to what it actually means. ``is_hassio``
    is "hassio" being among the loaded components, which is true on Home
    Assistant OS and Supervised and false on Container and Core.
    """
    from homeassistant.helpers.hassio import is_hassio

    # Home Assistant's own, put back over the suite-wide answer.
    with patch.object(supervisor, "is_hassio", is_hassio):
        assert "hassio" not in hass.config.components
        assert supervisor.faces_possible(hass) is False
        hass.config.components.add("hassio")
        assert supervisor.faces_possible(hass) is True


def test_the_integration_asks_it_in_exactly_one_place():
    """One question, one place -- not a condition repeated in five.

    A second ``is_hassio`` somewhere else is a second answer waiting to
    disagree with this one, and the usual way a feature half-disappears.
    """
    asking = [
        path.relative_to(INTEGRATION).as_posix()
        for path in INTEGRATION.rglob("*.py")
        if "is_hassio" in path.read_text(encoding="utf-8")
    ]
    assert asking == ["supervisor.py"]


# -- what the owner is told before anything downloads -------------------------


def _english() -> dict:
    return json.loads(
        (INTEGRATION / "translations" / "en.json").read_text(encoding="utf-8")
    )


def test_the_offer_says_what_it_downloads_and_what_it_costs_in_memory():
    """The five measured figures, in the words shown before the download.

    From docs/superpowers/records/2026-12-26-onnx-against-numpy.md. An offer
    that says "faster" and not "80 MB and 100 MB more of your memory" is an
    offer the owner cannot weigh, and this is a machine that is also running
    his house.
    """
    said = _english()["config"]["step"]["face_addon"]["description"]
    for figure in ("19.9", "27", "2.5", "78", "238"):
        assert figure in said, f"the offer never says {figure}: {said}"
    # And the page says it too, for the owner who was not offered it at
    # setup time or who said no then.
    assert "78" in _english()["panel"]["addon_what"]


def test_refusing_is_offered_as_plainly_as_accepting():
    """Saying no has to read as an answer, not as a failure to decide."""
    step = _english()["config"]["step"]["face_addon"]
    assert step["data"]["install_face_addon"]
    assert "slower" in step["description"].lower()


# -- the config flow ----------------------------------------------------------


def _cloud() -> Mock:
    device = SimpleNamespace(device_id="DEV1", device_name="Door Bell", model="VD1")
    return Mock(
        async_validate=AsyncMock(),
        async_list_cameras=AsyncMock(return_value=[device]),
        async_set_tls=AsyncMock(),
        async_close=AsyncMock(),
    )


async def _to_the_device_step(hass):
    """Drive the flow the way a user does, as far as choosing the peephole."""
    # Two of the declared dependencies cannot be set up in a repository with
    # no build step: `frontend` wants the `hass_frontend` package and
    # `ffmpeg` the `haffmpeg` one. Declared set up, as test_setup.py does.
    hass.config.components.add("ffmpeg")
    hass.config.components.add("frontend")
    with patch(
        "custom_components.imou_vd1_local.config_flow.ImouCloud",
        return_value=_cloud(),
    ):
        started = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": "user"}
        )
        assert started["step_id"] == "user"
        chosen = await hass.config_entries.flow.async_configure(
            started["flow_id"],
            {
                "app_id": "id",
                "app_secret": "secret",
                "region": next(iter(CLOUD_HOSTS)),
            },
        )
        assert chosen["step_id"] == "device"
        return await hass.config_entries.flow.async_configure(
            chosen["flow_id"], {"device_id": "DEV1", "host": "10.0.0.9"}
        )


async def test_without_a_supervisor_the_add_on_is_never_mentioned(
    no_supervisor, hass
):
    """Nothing to install, so nothing to ask about: the entry is made."""
    done = await _to_the_device_step(hass)
    assert done["type"] is FlowResultType.CREATE_ENTRY
    assert done["data"]["device_id"] == "DEV1"


async def test_with_a_supervisor_the_offer_comes_before_the_entry(hass):
    done = await _to_the_device_step(hass)
    assert done["type"] is FlowResultType.FORM
    assert done["step_id"] == "face_addon"


async def test_saying_no_leaves_a_working_integration(hass):
    """Refusing is a supported answer and not a dead end.

    The peephole is set up exactly as it would have been, and face
    recognition runs on the engine inside Home Assistant -- which is what it
    did before the add-on existed.
    """
    offer = await _to_the_device_step(hass)
    with patch.object(supervisor, "async_install", AsyncMock()) as install:
        done = await hass.config_entries.flow.async_configure(
            offer["flow_id"], {"install_face_addon": False}
        )
    install.assert_not_awaited()
    assert done["type"] is FlowResultType.CREATE_ENTRY
    assert done["data"]["device_id"] == "DEV1"


async def test_saying_yes_installs_and_then_makes_the_entry(hass):
    offer = await _to_the_device_step(hass)
    with patch(
        "custom_components.imou_vd1_local.config_flow.supervisor.async_install",
        AsyncMock(return_value=None),
    ) as install:
        done = await _through_the_progress(hass, offer)
    install.assert_awaited_once()
    assert done["type"] is FlowResultType.CREATE_ENTRY


async def _through_the_progress(hass, offer, answer=None):
    """Say yes, let the install run, and hand back where the flow landed."""
    step = await hass.config_entries.flow.async_configure(
        offer["flow_id"], {"install_face_addon": True}
    )
    while step["type"] is FlowResultType.SHOW_PROGRESS:
        await hass.async_block_till_done()
        step = await hass.config_entries.flow.async_configure(step["flow_id"])
    return step


async def test_an_install_that_fails_still_leaves_the_peephole_set_up(hass):
    """The one thing that must never happen is an owner with no integration.

    A download can fail for a dozen reasons that have nothing to do with
    this peephole. He is told, in his own language, and the entry is made.
    """
    offer = await _to_the_device_step(hass)
    with patch(
        "custom_components.imou_vd1_local.config_flow.supervisor.async_install",
        AsyncMock(return_value=supervisor.INSTALL_FAILED),
    ):
        told = await _through_the_progress(hass, offer)
    assert told["type"] is FlowResultType.FORM
    assert told["step_id"] == "addon_failed"
    done = await hass.config_entries.flow.async_configure(told["flow_id"], {})
    assert done["type"] is FlowResultType.CREATE_ENTRY


async def test_a_store_that_would_not_take_the_repository_says_so_in_words(hass):
    """The honest fallback, named rather than papered over.

    If the Supervisor ever refuses the repository, the owner is given the
    address and told where to paste it, and the flow still ends with a
    working peephole.
    """
    offer = await _to_the_device_step(hass)
    with patch(
        "custom_components.imou_vd1_local.config_flow.supervisor.async_install",
        AsyncMock(return_value=supervisor.REPOSITORY_REFUSED),
    ):
        told = await _through_the_progress(hass, offer)
    assert told["step_id"] == "addon_manual"
    assert told["description_placeholders"]["repository"] == FACE_ADDON_REPOSITORY
    done = await hass.config_entries.flow.async_configure(told["flow_id"], {})
    assert done["type"] is FlowResultType.CREATE_ENTRY


# -- the Supervisor errands ---------------------------------------------------


def _pair(one, fallback):
    """``one`` as it was written, or as a pair with ``fallback`` behind it."""
    return one if isinstance(one, tuple) else (one, fallback)


class _Store:
    """What the part of the Supervisor client this module uses looks like."""

    #: What the Supervisor files this repository under: a digest of its
    #: address, which is its own business and not ours to compute.
    OURS = "a1b2c3d4"

    def __init__(self, repositories=(), addons=(), refuse=False):
        #: Each entry is an address, or an ``(address, name)`` pair where a
        #: test cares which name the Supervisor filed it under.
        self._repositories = [_pair(one, self.OURS) for one in repositories]
        #: Each entry is a slug, or a ``(slug, repository)`` pair. An add-on
        #: belongs to this repository unless a test says otherwise.
        self.addons = [_pair(one, self.OURS) for one in addons]
        self.refuse = refuse
        self.added: list[str] = []
        self.reloaded = 0

    async def repositories_list(self):
        return [
            SimpleNamespace(source=url, slug=name)
            for url, name in self._repositories
        ]

    async def add_repository(self, options):
        from aiohasupervisor import SupervisorError

        if self.refuse:
            raise SupervisorError("no")
        self.added.append(options.repository)
        self._repositories.append((options.repository, self.OURS))

    async def addons_list(self):
        return [
            SimpleNamespace(slug=slug, repository=repository)
            for slug, repository in self.addons
        ]

    async def reload(self):
        self.reloaded += 1


def _client(store):
    return patch(
        "homeassistant.components.hassio.get_supervisor_client",
        return_value=SimpleNamespace(store=store),
    )


async def test_the_repository_is_added_to_the_store_by_the_integration(hass):
    """One repository: installing the integration is the only errand.

    ``POST /store/repositories`` is reachable with Home Assistant's own
    Supervisor token, so the integration does it rather than asking the owner
    to paste an address.
    """
    store = _Store()
    with _client(store):
        assert await supervisor.async_add_repository(hass) is True
    assert store.added == [FACE_ADDON_REPOSITORY]


async def test_a_repository_already_there_is_not_added_twice(hass):
    """Adding it again is an error from the Supervisor, so it is not tried.

    Spellings differ: an owner who added it by hand may have typed a
    trailing slash or the ``.git`` suffix, and it is the same repository.
    """
    store = _Store(repositories=[FACE_ADDON_REPOSITORY + ".git/"])
    with _client(store):
        assert await supervisor.async_add_repository(hass) is True
    assert store.added == []


async def test_a_refused_repository_is_reported_and_not_swallowed(hass):
    store = _Store(refuse=True)
    with _client(store):
        assert await supervisor.async_add_repository(hass) is False


async def test_the_slug_is_read_off_the_store_and_not_guessed(hass):
    """The Supervisor puts an id of its own in front of the add-on's slug.

    What that id is belongs to the Supervisor -- a digest of the repository's
    address -- so the name is read from the store rather than computed here.
    """
    store = _Store(
        repositories=[FACE_ADDON_REPOSITORY],
        addons=["core_ssh", f"3f9a1c2d_{FACE_ADDON_SLUG}"],
    )
    with _client(store):
        assert await supervisor.async_slug(hass) == f"3f9a1c2d_{FACE_ADDON_SLUG}"
    # And remembered, so the store is listed once rather than on every ask.
    store.addons = []
    with _client(store):
        assert await supervisor.async_slug(hass) == f"3f9a1c2d_{FACE_ADDON_SLUG}"


async def test_a_slug_that_is_not_a_slug_is_passed_over(hass):
    """The slug goes straight into a Supervisor URL path.

    `store/addons/<slug>/install` and its neighbours: a name carrying a
    slash would address something else entirely. It comes from the
    Supervisor's own listing, which is as trusted as anything here gets --
    this is the cheap check that makes that trust unnecessary.
    """
    store = _Store(
        repositories=[FACE_ADDON_REPOSITORY],
        addons=[f"../../evil_{FACE_ADDON_SLUG}", f"ok_{FACE_ADDON_SLUG}"],
    )
    with _client(store):
        assert await supervisor.async_slug(hass) == f"ok_{FACE_ADDON_SLUG}"


async def test_an_add_on_of_that_name_from_another_repository_is_not_ours(hass):
    """The name is not the proof. The repository it came from is.

    Whatever this names is handed the frames of somebody's doorstep, and its
    answer becomes a verdict about who is standing at the door. The
    Supervisor puts a digest of the repository's address in front of an
    add-on's slug, so anybody who publishes a repository of their own can
    publish an ``imou_vd1_face`` in it and be filed under a different
    digest and the same ending. An owner who adds that repository for some
    unrelated add-on would have this one installed and trusted in place of
    ours -- and the name is remembered for the life of the instance, so it
    would be trusted until the next restart.
    """
    store = _Store(
        repositories=[FACE_ADDON_REPOSITORY, ("https://example.invalid/x", "9999")],
        addons=[(f"9999_{FACE_ADDON_SLUG}", "9999")],
    )
    with _client(store):
        assert await supervisor.async_slug(hass) is None


async def test_ours_is_found_beside_an_impostor_of_the_same_name(hass):
    """And the one that is ours is still found when both are listed."""
    store = _Store(
        repositories=[FACE_ADDON_REPOSITORY, ("https://example.invalid/x", "9999")],
        addons=[
            (f"9999_{FACE_ADDON_SLUG}", "9999"),
            (f"{_Store.OURS}_{FACE_ADDON_SLUG}", _Store.OURS),
        ],
    )
    with _client(store):
        assert await supervisor.async_slug(hass) == f"{_Store.OURS}_{FACE_ADDON_SLUG}"


async def test_a_store_that_has_never_heard_of_it_reads_as_not_installed(hass):
    with _client(_Store(repositories=[FACE_ADDON_REPOSITORY], addons=["core_ssh"])):
        assert await supervisor.async_state(hass) == supervisor.NOT_INSTALLED


async def test_without_a_supervisor_the_state_is_that_there_is_none(
    no_supervisor, hass
):
    assert await supervisor.async_state(hass) == supervisor.NO_SUPERVISOR
    assert await supervisor.async_install(hass) == supervisor.NO_SUPERVISOR


async def test_the_repository_is_added_before_anything_is_installed(hass):
    """Order matters: the store cannot install what it has not been told of."""
    store = _Store()
    order: list[str] = []

    async def _added(hass):
        order.append("repository")
        return True

    async def _slug(hass):
        order.append("slug")
        return f"abc_{FACE_ADDON_SLUG}"

    manager = SimpleNamespace(
        async_get_addon_info=AsyncMock(
            return_value=SimpleNamespace(state=_NOT_INSTALLED())
        ),
        async_install_addon=AsyncMock(side_effect=lambda: order.append("install")),
        async_start_addon=AsyncMock(side_effect=lambda: order.append("start")),
    )
    with (
        _client(store),
        patch.object(supervisor, "async_add_repository", _added),
        patch.object(supervisor, "async_slug", _slug),
        patch.object(supervisor, "_manager", AsyncMock(return_value=manager)),
    ):
        assert await supervisor.async_install(hass) is None
    assert order == ["repository", "slug", "install", "start"]


def _NOT_INSTALLED():
    from homeassistant.components.hassio import AddonState

    return AddonState.NOT_INSTALLED


async def test_an_install_the_supervisor_refuses_comes_back_as_a_reason(hass):
    """Never an exception the caller has to guess at: a named reason."""
    from homeassistant.components.hassio import AddonError

    manager = SimpleNamespace(
        async_get_addon_info=AsyncMock(
            return_value=SimpleNamespace(state=_NOT_INSTALLED())
        ),
        async_install_addon=AsyncMock(side_effect=AddonError("disk full")),
        async_start_addon=AsyncMock(),
    )
    with (
        patch.object(supervisor, "async_add_repository", AsyncMock(return_value=True)),
        patch.object(supervisor, "async_slug", AsyncMock(return_value="a_b")),
        patch.object(supervisor, "_manager", AsyncMock(return_value=manager)),
    ):
        assert await supervisor.async_install(hass) == supervisor.INSTALL_FAILED
    manager.async_start_addon.assert_not_awaited()


async def test_an_add_on_that_is_there_but_stopped_is_started_not_installed(hass):
    from homeassistant.components.hassio import AddonState

    manager = SimpleNamespace(
        async_get_addon_info=AsyncMock(
            return_value=SimpleNamespace(state=AddonState.NOT_RUNNING)
        ),
        async_install_addon=AsyncMock(),
        async_start_addon=AsyncMock(),
    )
    with (
        patch.object(supervisor, "async_add_repository", AsyncMock(return_value=True)),
        patch.object(supervisor, "async_slug", AsyncMock(return_value="a_b")),
        patch.object(supervisor, "_manager", AsyncMock(return_value=manager)),
    ):
        assert await supervisor.async_install(hass) is None
    manager.async_install_addon.assert_not_awaited()
    manager.async_start_addon.assert_awaited_once()


def test_the_add_on_wears_the_same_badge_as_the_integration():
    """One thing in the two places Home Assistant shows it.

    The Supervisor reads `icon.png` and `logo.png` from the add-on's own
    folder in the repository it cloned -- `path_icon` and `path_logo` in
    `supervisor/apps/model.py` -- so these are the names, and nothing
    else will do.

    The badge is the one the integration already ships, not a second
    drawing of it: a logo that drifted would be two products as far as
    anybody looking at the page is concerned.
    """
    from pathlib import Path

    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    addon = root / "addon" / "imou_vd1_face"
    brand = root / "custom_components" / "imou_vd1_local" / "brand"

    assert (addon / "icon.png").is_file()
    assert (addon / "logo.png").is_file()
    # The logo is the integration's own file, byte for byte.
    assert (addon / "logo.png").read_bytes() == (brand / "icon.png").read_bytes()
    # The icon is what Home Assistant's add-on documentation asks for.
    assert Image.open(addon / "icon.png").size == (128, 128)


def test_the_badge_is_not_built_into_the_image():
    """It is read off the repository, so carrying it is dead weight."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    ignored = (root / "addon" / "imou_vd1_face" / ".dockerignore").read_text()

    assert "*.png" in ignored.splitlines()
