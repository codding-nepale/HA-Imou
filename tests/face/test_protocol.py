"""The wire between Home Assistant and the face worker."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import hashlib
import json
import socket
import struct
import subprocess
import sys
import threading
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from custom_components.imou_vd1_local.const import PROVISIONAL_FACE_BARS
from custom_components.imou_vd1_local.face import protocol
from custom_components.imou_vd1_local.vision.verdict import Thresholds, Verdict

COMPONENT = Path(protocol.__file__).resolve().parents[1]


def _reader(data: bytes, *, closed: bool = True) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    if closed:
        reader.feed_eof()
    return reader


def _raw(header: object, body: bytes = b"") -> bytes:
    """A message as a liar would write it, past every check ``pack`` makes."""
    encoded = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack(">I", len(encoded)) + encoded + body


def _spec(shape, nbytes, dtype="|u1") -> dict:
    return {"_arrays": [{"dtype": dtype, "shape": shape, "nbytes": nbytes}]}


def _verdict() -> Verdict:
    return Verdict(
        name="undetermined",
        score=0.0,
        why="the pulse could not be read",
        signals={"pulse": None, "moire": 0.0, "single_frame": 0.91},
        words={"pulse": "too close", "moire": "none", "single_frame": "0.91"},
        conditions={
            "light": "daylight",
            "repeats": 0,
            "measured": False,
            "settled": None,
            "rate": 9.0,
        },
        frames=27,
        seconds=3.0,
    )


async def test_a_header_and_its_frames_survive_the_round_trip():
    frames = [
        np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        np.arange(12, dtype=np.float32).reshape(3, 4).T,  # not contiguous
    ]
    header = {"light": "daylight", "none": None, "one": 1.0, "n": 1}

    got, back = await protocol.unpack(_reader(protocol.pack(header, frames)))

    assert got == header
    assert [type(got[key]) for key in ("one", "n")] == [float, int]
    assert [one.dtype for one in back] == [one.dtype for one in frames]
    for sent, received in zip(frames, back, strict=True):
        np.testing.assert_array_equal(sent, received)


async def test_two_messages_in_one_stream_are_read_one_at_a_time():
    one = np.full((2, 2), 1, np.uint8)
    reader = _reader(
        protocol.pack({"at": 1}, [one]) + protocol.pack({"at": 2}, [])
    )

    assert (await protocol.unpack(reader))[0] == {"at": 1}
    assert await protocol.unpack(reader) == ({"at": 2}, [])


@pytest.mark.parametrize("kept", [0, 2, 6, -1])
async def test_a_truncated_frame_is_refused_rather_than_padded(kept):
    message = protocol.pack({}, [np.ones((4, 4), np.uint8)])

    with pytest.raises(protocol.ProtocolError):
        await protocol.unpack(_reader(message[:kept]))


@pytest.mark.parametrize("sent", [2, 4, 20, -1])
async def test_a_header_promising_more_bytes_than_will_ever_come_times_out(sent):
    message = protocol.pack({}, [np.ones((64, 64), np.uint8)])[:sent]

    with pytest.raises(protocol.ProtocolError, match="stalled"):
        await asyncio.wait_for(
            protocol.unpack(_reader(message, closed=False), timeout=0.05), 2
        )


@pytest.mark.parametrize(
    "header",
    [
        _spec([4, 4], 15),
        _spec([4, 4], 17),
        _spec([4, 4], 16, "<f4"),
        _spec([-4, -4], 16),
        _spec([0, 10**30], 0),
        _spec([True, 16], 16),
        _spec([16.0], 16),
        _spec([1] * 9 + [16], 16),
        _spec([16], 16, "|O"),
        _spec([16], 16, ["|u1"]),
        _spec([10**12], 10**12),
        {"_arrays": [{"dtype": "|u1", "shape": [16]}]},
        {"_arrays": [None]},
        {"_arrays": 16},
        {},
        [],
        b"{",
        b"\xff",
        b'{"_arrays": [], "score": NaN}',
        b"[" * 100_000,
        b'{"_arrays": [], "rate": 1e999}',
        _spec([10**4000, 10**4000], 16),
        _spec(["x" * 100_000], 16),
    ],
)
async def test_a_shape_that_does_not_match_the_byte_count_is_refused(header):
    """And every other header that does not describe what follows it."""
    with pytest.raises(protocol.ProtocolError) as refused:
        await protocol.unpack(_reader(_raw(header, bytes(64))))

    # What the other side wrote is not copied whole into a log line.
    assert len(str(refused.value)) < 300


async def test_a_length_past_the_ceiling_is_refused_before_it_is_read():
    for message in (
        struct.pack(">I", 0xFFFFFFFF),
        _raw({"_arrays": [_spec([2**27], 2**27)["_arrays"][0]] * 3}),
    ):
        with pytest.raises(protocol.ProtocolError, match="more than"):
            # Left open: a reader that trusted the figure would wait here.
            await protocol.unpack(_reader(message, closed=False), timeout=30)


@pytest.mark.parametrize(
    ("header", "frames"),
    [
        ({"_arrays": []}, []),
        ({"score": float("nan")}, []),
        ({"what": object()}, []),
        ({}, [np.array([object()])]),
        ({}, [np.zeros((0, 3), np.uint8)]),
    ],
)
def test_pack_refuses_what_unpack_would(header, frames):
    with pytest.raises(protocol.ProtocolError):
        protocol.pack(header, frames)


async def test_every_bar_crosses_and_a_missing_one_is_loud():
    bars = Thresholds(**PROVISIONAL_FACE_BARS, measured=True)

    got, _ = await protocol.unpack(
        _reader(protocol.pack(protocol.request("daylight", bars), []))
    )

    assert got["light"] == "daylight"
    assert set(got["bars"]) == {f.name for f in dataclasses.fields(Thresholds)}
    assert Thresholds(**got["bars"]) == bars
    del got["bars"]["pulse_live"]
    with pytest.raises(TypeError, match="pulse_live"):
        Thresholds(**got["bars"])


async def test_a_verdict_crosses_with_its_absent_readings():
    verdict = _verdict()
    # What numpy arithmetic leaves behind, which JSON will not take as it is.
    sent = dataclasses.replace(
        verdict,
        conditions={**verdict.conditions, "settled": None, "repeats": np.int64(0)},
        score=np.float32(0.0),
    )
    header = {"verdict": protocol.verdict_to_header(sent)}

    got, _ = await protocol.unpack(_reader(protocol.pack(header, [])))
    back = protocol.verdict_from_header(got["verdict"], Verdict)

    assert back == verdict
    assert back.signals["pulse"] is None
    assert back.signals["moire"] == 0.0


@pytest.mark.parametrize(
    "change",
    [
        {"name": "open"},
        {"name": None},
        {"score": 1.5},
        {"score": None},
        {"score": True},
        {"why": 3},
        {"signals": {"pulse": "high"}},
        {"signals": None},
        {"words": {"pulse": 1}},
        {"conditions": []},
        {"frames": 1.5},
        {"seconds": "3"},
        {"extra": 1},
        {"k" * 1_000_000: 1},
        {"score": 10**400},
        {"seconds": 10**400},
        {"signals": {"pulse": 10**400}},
        {"conditions": {"rate": float("inf")}},
        {"conditions": {"rate": [1]}},
    ],
)
def test_a_verdict_that_is_not_one_is_refused(change):
    data = {**protocol.verdict_to_header(_verdict()), **change}

    with pytest.raises(protocol.ProtocolError) as refused:
        protocol.verdict_from_header(data, Verdict)

    assert len(str(refused.value)) < 300


def test_a_verdict_short_of_a_field_is_refused():
    data = protocol.verdict_to_header(_verdict())
    del data["why"]

    for short in (data, None):
        with pytest.raises(protocol.ProtocolError):
            protocol.verdict_from_header(short, Verdict)


# -- which engine judged it --------------------------------------------------


@pytest.mark.parametrize("named", ["numpy", "onnxruntime"])
def test_the_engine_that_judged_crosses_by_name(named):
    assert protocol.engine_from_header(named) == named


def test_a_worker_that_names_no_engine_says_nothing_rather_than_numpy():
    # Absent is unknown, and unknown is not an engine. A run labelled with
    # the engine it probably ran on is worse evidence than a run labelled
    # with nothing, because the first cannot be told from a measurement.
    assert protocol.engine_from_header(None) is None


@pytest.mark.parametrize(
    "said",
    ["", "NUMPY", "numpy ", "openvino", "numpy" * 1000, 1, True, ["numpy"], {}],
)
def test_an_engine_nobody_runs_is_refused_like_any_other_field(said):
    # An allowlist, not a free string: this becomes a condition on the bus
    # and a word in the recorder's database, and the worker is the less
    # trusted of the two sides.
    with pytest.raises(protocol.ProtocolError) as refused:
        protocol.engine_from_header(said)

    assert len(str(refused.value)) < 300


def test_nothing_in_this_module_calls_pickle_or_eval():
    tree = ast.parse(Path(protocol.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.keyword):
            names.add(node.arg)

    assert not names & {
        "pickle", "cPickle", "marshal", "shelve", "dill", "eval", "exec",
        "__import__", "import_module", "load", "allow_pickle",
    }


def test_the_worker_can_import_it_without_home_assistant():
    code = (
        "import sys; sys.path.append(sys.argv[1]); "
        "from face import protocol; "
        "sys.exit('homeassistant' in sys.modules)"
    )

    subprocess.run(
        [sys.executable, "-c", code, str(COMPONENT)], check=True, timeout=60
    )


async def _pair():
    near, far = socket.socketpair()
    return (
        await asyncio.open_connection(sock=near),
        await asyncio.open_connection(sock=far),
    )


async def test_a_second_request_on_one_connection_waits_for_the_first():
    (reader, writer), (worker_reader, worker_writer) = await _pair()
    connection = protocol.Connection(reader, writer)
    first = asyncio.create_task(connection.ask({"at": 1}, timeout=5))
    second = asyncio.create_task(connection.ask({"at": 2}, timeout=5))

    assert (await protocol.unpack(worker_reader))[0] == {"at": 1}
    # Nothing of the second is on the wire while the first is unanswered.
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(worker_reader.read(1), 0.05)
    worker_writer.write(protocol.pack({"to": 1}, []))
    assert (await protocol.unpack(worker_reader))[0] == {"at": 2}
    worker_writer.write(protocol.pack({"to": 2}, []))

    assert (await first)[0] == {"to": 1}
    assert (await second)[0] == {"to": 2}
    writer.close()
    worker_writer.close()


@pytest.mark.parametrize("how", ["silence", "cancel", "garbage", "gone"])
async def test_a_failed_request_spoils_the_connection(how):
    """A late answer must never be read as the answer to the next question."""
    (reader, writer), (worker_reader, worker_writer) = await _pair()
    connection = protocol.Connection(reader, writer)
    first = asyncio.create_task(
        connection.ask({"at": 1}, timeout=0.05 if how == "silence" else 5)
    )
    await protocol.unpack(worker_reader)
    if how == "cancel":
        first.cancel()
    elif how == "garbage":
        worker_writer.write(_raw([]))
    elif how == "gone":
        worker_writer.close()

    expected = asyncio.CancelledError if how == "cancel" else protocol.ProtocolError
    with pytest.raises(expected):
        await first
    assert writer.is_closing()
    worker_writer.write(protocol.pack({"to": 1}, []))
    with pytest.raises(protocol.ProtocolError, match="spoiled"):
        await connection.ask({"at": 2}, timeout=5)
    worker_writer.close()


async def test_an_answer_carrying_arrays_is_refused_before_they_are_read():
    """A verdict needs none, and the other side must not fill this one's memory."""
    (reader, writer), (worker_reader, worker_writer) = await _pair()
    connection = protocol.Connection(reader, writer)
    asked = asyncio.create_task(connection.ask({"at": 1}, timeout=30))
    await protocol.unpack(worker_reader)
    # The header alone: a reader that accepted it would wait for the bytes.
    worker_writer.write(_raw(_spec([1], 1)))

    with pytest.raises(protocol.ProtocolError, match="more than 0 bytes"):
        await asyncio.wait_for(asked, 2)
    assert writer.is_closing()
    worker_writer.close()


async def test_a_request_that_cannot_be_packed_leaves_the_connection_whole():
    (reader, writer), (_, worker_writer) = await _pair()
    connection = protocol.Connection(reader, writer)

    with pytest.raises(protocol.ProtocolError):
        await connection.ask({"_arrays": 1}, timeout=5)

    assert not writer.is_closing()
    writer.close()
    worker_writer.close()


async def test_asking_sends_the_frames_without_copying_them_whole():
    frames = [np.full((1024, 1024, 3), at, np.uint8) for at in range(16)]
    # One that is not contiguous goes out as the same bytes.
    frames.append(frames[1][:, ::-1])
    header = {"id": 1}
    expected = hashlib.sha256(protocol.pack(header, frames)).hexdigest()
    total = len(protocol.pack(header, frames))
    ours, theirs = socket.socketpair()
    arrived = hashlib.sha256()

    def take() -> None:
        # A thread of its own, reading into one buffer: nothing it does
        # counts against the asking side.
        room, left = memoryview(bytearray(1 << 16)), total
        while left:
            got = theirs.recv_into(room, min(left, len(room)))
            if not got:
                return
            arrived.update(room[:got])
            left -= got
        theirs.sendall(_raw({"_arrays": []}))

    reader, writer = await asyncio.open_unix_connection(sock=ours)
    connection = protocol.Connection(reader, writer)
    taker = threading.Thread(target=take)
    taker.start()
    tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        await connection.ask(header, frames, timeout=30)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        writer.close()
        taker.join(10)
        theirs.close()

    assert arrived.hexdigest() == expected
    # 51 MiB are sent. The one frame that had to be made contiguous is 3.
    assert peak - before < 10 << 20


# -- A calibration's scores --------------------------------------------------


def test_a_question_says_which_kind_it_is():
    from custom_components.imou_vd1_local.const import PROVISIONAL_FACE_BARS
    from custom_components.imou_vd1_local.vision.verdict import Thresholds

    assert protocol.request("daylight", Thresholds(**PROVISIONAL_FACE_BARS))[
        "kind"
    ] == protocol.VERDICT
    assert protocol.scores_request([320, 640]) == {
        "kind": protocol.SCORES,
        "sizes": [320, 640],
    }


def test_readings_come_back_by_size_as_numbers():
    got = protocol.readings_from_header(
        {"320": [[0.81, 290.4, 61.0], [0.0, 0.0, 0.0]], "640": [[1.0, 12.0, 4.0]]}
    )

    assert got == {
        320: [(0.81, 290.4, 61.0), (0.0, 0.0, 0.0)],
        640: [(1.0, 12.0, 4.0)],
    }


@pytest.mark.parametrize(
    "sent",
    [
        {},
        [],
        None,
        "scores",
        {"small": [[0.5, 1.0]]},  # not a size
        {"9" * 6000: [[0.5, 1.0]]},  # longer than any integer may be read
        {"320": [[0.5, 1.0]], "small": [[0.5, 1.0]]},
        {"320": "rows"},
        {"320": {}},  # not a list, and an empty one is not nothing
        {"\u00b2": []},  # isdigit, and int() refuses it
        {"\u2460": []},
        {"\u0663": []},  # a decimal digit, and not an ASCII one
        {"320": [[0.5, 1.0, 2.0]], "0320": [[0.1, 2.0, 3.0]]},  # one size twice
        {"320": [[0.5, 1e308, 2.0]]},  # a face larger than any picture
        {"320": [[0.5]]},  # not three numbers
        {"320": [[0.5, 1.0]]},  # two is no longer enough
        {"320": [[0.5, 1.0, 2.0, 3.0]]},
        {"320": [0.5]},  # not a list of rows
        {"320": [["0.5", 1.0, 2.0]]},  # a score written as text
        {"320": [[1.5, 1.0, 2.0]]},  # a score outside 0..1
        {"320": [[-0.1, 1.0, 2.0]]},
        {"320": [[0.5, -1.0, 2.0]]},  # a face of negative size
        {"320": [[0.5, 1.0, -2.0]]},  # eyes a negative distance apart
        {"320": [[0.5, 1.0, 1e308]]},  # eyes further apart than any picture
        {"320": [[float("nan"), 1.0, 2.0]]},
        {"320": [[float("inf"), 1.0, 2.0]]},
        {"320": [[True, 1.0, 2.0]]},  # a bool is not a score
    ],
)
def test_what_is_not_a_set_of_readings_is_refused(sent):
    with pytest.raises(protocol.ProtocolError):
        protocol.readings_from_header(sent)


# -- what a door was measured at ---------------------------------------------


@pytest.mark.parametrize(
    "detect",
    [
        {"threshold": None, "size": None},  # never calibrated
        {"threshold": 0.465, "size": 320},
    ],
)
def test_a_question_carries_what_the_door_was_measured_at(detect):
    from custom_components.imou_vd1_local.const import PROVISIONAL_FACE_BARS
    from custom_components.imou_vd1_local.vision.verdict import Thresholds

    header = protocol.request(
        "daylight", Thresholds(**PROVISIONAL_FACE_BARS), detect
    )

    assert header["detect"] == detect
    assert header["kind"] == protocol.VERDICT


def test_a_question_with_no_measurement_still_says_so_in_full():
    from custom_components.imou_vd1_local.const import PROVISIONAL_FACE_BARS
    from custom_components.imou_vd1_local.vision.verdict import Thresholds

    # Both keys present and null, rather than the key absent: the worker
    # reads one shape, and "not measured" is a measurement's answer too.
    header = protocol.request("daylight", Thresholds(**PROVISIONAL_FACE_BARS))

    assert header["detect"] == {"threshold": None, "size": None}


# -- when the worker says it saw it ------------------------------------------


def _seen(**extra):
    return {"boxes": [[1.0, 2.0, 3.0, 4.0]],
            "landmarks": [[[0.0, 0.0]] * 5], **extra}


def test_every_read_of_the_one_face_comes_back():
    """The two naming bars were measured one read at a time, so every
    read travels and is scored the way one read always was.
    """
    reads = [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]]

    got = protocol.seen_from_header(_seen(vector=reads[0], vectors=reads))

    assert got["vectors"] == reads
    assert got["vector"] == reads[0]


def test_a_worker_that_only_sends_one_read_is_read_as_one():
    """One version back the reply carried a single vector and no list.
    That is a worker saying one read, not a malformed reply.
    """
    got = protocol.seen_from_header(_seen(vector=[1.0, 0.0]))

    assert got["vectors"] == [[1.0, 0.0]]
    assert protocol.seen_from_header(_seen())["vectors"] == []


@pytest.mark.parametrize(
    "reads",
    [
        "not a list at all",
        [[1.0, 0.0]] * (protocol.MOST_READS + 1),
        [[1.0, "no"]],
        [[]],
        [[1.0] * (protocol.LONGEST_VECTOR + 1)],
        [{"vector": [1.0, 0.0]}],
    ],
)
def test_reads_that_are_not_reads_are_refused(reads):
    """This is the reply that becomes a comparison against the people who
    live here, and the worker is the less trusted of the two sides.
    """
    with pytest.raises(protocol.ProtocolError):
        protocol.seen_from_header(_seen(vector=[1.0, 0.0], vectors=reads))


def test_a_clock_that_went_backwards_still_gives_a_time():
    """The run's clock counts from its own first frame, not from a wall.

    This integration's ffmpeg clocks can go backwards -- a reconnect, a
    stream discontinuity -- which puts a later frame before the first one
    and makes this negative. Refusing it here would throw away the whole
    reply, the liveness verdict with it, and stop the worker, over a run
    where nothing was wrong but a clock.
    """
    assert protocol.seen_from_header(_seen(at=-0.4))["at"] == -0.4


@pytest.mark.parametrize(
    "when", ["soon", True, [1], {"at": 1}, float("nan"), float("inf")]
)
def test_a_time_that_is_not_a_number_is_refused(when):
    with pytest.raises(protocol.ProtocolError, match="not a time"):
        protocol.seen_from_header(_seen(at=when))


def test_no_time_at_all_is_not_a_fault():
    assert protocol.seen_from_header(_seen())["at"] is None


def test_the_eye_spacings_of_every_frame_come_back_as_numbers():
    """One number a frame, which is what a running median needs.

    A distance read off a single frame wobbles by 4.9 % at the median and
    72 % at worst; over seven frames it is 0.1 % and 20 %. So the spacing
    of every kept frame travels, not just the one the name came off.
    """
    got = protocol.seen_from_header(_seen(spacings=[20.0, 21, 19.5]))

    assert got["spacings"] == [20.0, 21.0, 19.5]


@pytest.mark.parametrize(
    "spacings",
    [
        "20",
        [["20"]],
        [float("nan")],
        [-1.0],
        [protocol.MAX_FACE + 1],
        [1.0] * (protocol.MOST_SPACINGS + 1),
    ],
)
def test_spacings_that_are_not_spacings_are_refused(spacings):
    with pytest.raises(protocol.ProtocolError, match="not eye spacings"):
        protocol.seen_from_header(_seen(spacings=spacings))


def test_no_spacings_at_all_is_not_a_fault():
    assert protocol.seen_from_header(_seen())["spacings"] == []


def test_a_vouch_is_a_yes_or_a_no_and_nothing_else():
    assert protocol.seen_from_header(_seen(vouched=True))["vouched"] is True
    assert protocol.seen_from_header(_seen(vouched=False))["vouched"] is False


@pytest.mark.parametrize("vouched", [1, "true", [], {"vouched": True}, 1.0])
def test_a_vouch_that_is_not_a_yes_or_a_no_is_refused(vouched):
    with pytest.raises(protocol.ProtocolError, match="not a vouch"):
        protocol.seen_from_header(_seen(vouched=vouched))


def test_a_reply_that_says_nothing_vouches_for_nothing():
    """Absent is not a pass. The two sides ship together."""
    assert protocol.seen_from_header(_seen())["vouched"] is False


def test_a_box_for_every_face_of_every_frame_comes_back():
    boxes, vectors = protocol.boxes_from_header(
        {
            "boxes": [[[1, 2, 3, 4, 0.9, 0.8, -31.5], [5, 6, 7, 8, 0.5, -1, 0]], []],
            "vectors": [[[0.1, 0.2], []], []],
        }
    )

    assert boxes == [
        [
            (1.0, 2.0, 3.0, 4.0, 0.9, 0.8, -31.5),
            (5.0, 6.0, 7.0, 8.0, 0.5, -1.0, 0.0),
        ],
        [],
    ]
    assert vectors == [[[0.1, 0.2], []], []]


def test_a_reply_with_no_vectors_at_all_still_reads():
    """Nobody is named then, which is what the drawing did before any of
    this -- and far better than a door that refuses every box because
    one field is missing.
    """
    boxes, vectors = protocol.boxes_from_header(
        {"boxes": [[[1, 2, 3, 4, 0.9, 0.8, 0.0]]]}
    )

    assert boxes == [[(1.0, 2.0, 3.0, 4.0, 0.9, 0.8, 0.0)]]
    assert vectors == [[]]


def test_a_box_that_stops_short_is_refused_rather_than_filled_in():
    """There is no worker a version behind to be kind to.

    The add-on runs the integration's own ``worker.py`` out of the
    configuration directory, and a door without the add-on spawns that
    same file. The two sides of this socket are one file. A row that
    stops short is therefore the less trusted side saying something this
    one does not understand.
    """
    with pytest.raises(protocol.ProtocolError):
        protocol.boxes_from_header({"boxes": [[[1, 2, 3, 4, 0.9, 0.8]]]})


@pytest.mark.parametrize("turn", [90.1, -90.1, 1000.0])
def test_a_turn_no_face_could_be_at_is_refused(turn):
    with pytest.raises(protocol.ProtocolError):
        protocol.boxes_from_header({"boxes": [[[1, 2, 3, 4, 0.9, 0.8, turn]]]})


def test_a_row_shorter_than_a_box_is_still_refused():
    """Padding is for a column that was added, not for a reply that
    stops wherever it likes.
    """
    with pytest.raises(protocol.ProtocolError):
        protocol.boxes_from_header({"boxes": [[[1, 2, 3, 4, 0.9]]]})


@pytest.mark.parametrize(
    "said",
    [
        "a vector",
        [],
        [[[0.1]], [[0.2]]],
        [[[0.1], [0.2]]],
        [[["near"]]],
        [[[float("inf")]]],
        [[[0.0] * (protocol.LONGEST_VECTOR + 1)]],
        [[[0.1]] * (protocol.MOST_FACES + 1)],
    ],
)
def test_vectors_that_are_not_vectors_are_refused(said):
    """What comes back here is compared against the people of this house,
    so it is checked as closely as the boxes drawn over their doorstep.
    """
    with pytest.raises(protocol.ProtocolError):
        protocol.boxes_from_header(
            {"boxes": [[[1, 2, 3, 4, 0.9, 0.8]]], "vectors": said}
        )


def test_a_liveness_that_is_not_one_is_refused():
    """Below zero is only ever exactly -1: could not be said. Anything
    else there is a number from somewhere this does not know.
    """
    for live in (1.5, -0.5, -2.0, float("nan")):
        with pytest.raises(protocol.ProtocolError):
            protocol.boxes_from_header({"boxes": [[[1, 2, 3, 4, 0.9, live]]]})


@pytest.mark.parametrize(
    "boxes",
    [
        "a box",
        [[[1, 2, 3, 4, 0.9]]],
        [[[1, 2, 3, 4, "nine", 0.8]]],
        [[[1, 2, 3, 4, 1.5, 0.8]]],
        [[[1, 2, 3, 4, -0.1, 0.8]]],
        [[[1, 2, 3, 4, float("nan"), 0.8]]],
        [[]] * (protocol.MOST_SPACINGS + 1),
    ],
)
def test_boxes_that_are_not_boxes_are_refused(boxes):
    with pytest.raises(protocol.ProtocolError):
        protocol.boxes_from_header({"boxes": boxes})


def test_a_look_asks_at_the_doors_own_threshold_and_size():
    """A drawing made with other bars than the door uses is a picture of
    a different machine."""
    asked = protocol.boxes_request({"threshold": 0.7, "size": 640})

    assert asked == {"kind": protocol.BOXES,
                     "detect": {"threshold": 0.7, "size": 640}}
    assert protocol.boxes_request()["detect"] == {"threshold": None, "size": None}


@pytest.mark.parametrize(
    "box",
    [
        [protocol.MAX_FACE + 1, 2, 3, 4, 0.9],
        [1, -(protocol.MAX_FACE + 1), 3, 4, 0.9],
        [1, 2, protocol.MAX_FACE * 2, 4, 0.9],
    ],
)
def test_a_box_with_a_corner_off_every_screen_is_refused(box):
    """These become rectangles drawn over a picture of a doorstep."""
    with pytest.raises(protocol.ProtocolError, match="not a box"):
        protocol.boxes_from_header({"boxes": [[box]]})


def test_a_look_can_never_answer_with_more_than_may_be_read():
    """The two numbers that have to agree, and the arithmetic between them.

    A look now carries a vector a face, so its answer is no longer a
    handful of numbers. ``FACE_MAX_REPLY_HEADER`` caps what the worker
    may hand back, and ``FACE_MOST_WATCHED`` caps what may be asked for;
    raise either without the other and a perfectly good look fails as a
    reply too big to read.
    """
    import json

    from custom_components.imou_vd1_local.const import (
        FACE_MAX_REPLY_HEADER,
        FACE_MOST_WATCHED,
    )

    # 128 is what SFace gives; the longest float this can spell, and the
    # widest box, so that no real reply is bigger than this one.
    worst = {
        "id": 4294967295,
        "boxes": [
            [[65535.0, 65535.0, 65535.0, 65535.0, 0.999999, 0.999999]]
            * protocol.MOST_FACES
        ] * FACE_MOST_WATCHED,
        "vectors": [
            [[0.123456789012345] * 128] * protocol.MOST_FACES
        ] * FACE_MOST_WATCHED,
    }

    assert len(json.dumps(worst)) <= FACE_MAX_REPLY_HEADER
