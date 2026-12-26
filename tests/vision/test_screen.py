"""The moire a panel leaves, over faces and screens made up for the purpose.

A screen held up to a door viewer is a grid of lit cells photographed by
another grid of sensor cells, and where the two beat against each other the
picture carries a regular pattern that no face has. Where they do not beat --
a pitch too fine for the sensor to resolve at all, or one that happens to
fall on a whole number of sensor cells -- the pattern is not there, and this
measure can then say nothing. It is evidence of a screen when it is found and
no evidence of a face when it is not, and the tests say so both ways.

Every frame here goes through a model of the encoder the device really uses:
the eight-by-eight cosine transform and the quantisation of its coefficients
that H.264 and H.265 are both built on. That matters twice over. It is what
destroys the high frequencies a moire lives in -- so whether anything
survives at all is a question the fixtures have to ask -- and its own block
grid is itself a regular pattern at a known set of frequencies, which the
measure has to tell from a screen's.

The quantiser here was checked against the real thing: the same gratings were
written out at 2880x1620, encoded by ffmpeg's libx265 at 800 kbit/s and
2 Mbit/s, re-encoded as the MJPEG still the integration's own grab produces,
and read back. The numbers quoted in the comments come from that run; this
file reproduces its shape without needing ffmpeg or a network.

No number here is calibration. What a real panel at a real door leaves is for
a real door to say.
"""

from __future__ import annotations

import numpy as np
import pytest

from custom_components.imou_vd1_local.vision.detect import Face
from custom_components.imou_vd1_local.vision.screen import beat, moire
from custom_components.imou_vd1_local.vision.signal import Signal
from tests.vision import frames

# The working frame, and a face in the middle of it. The device sends
# 2880x1620; what reaches this layer is whatever the caller hands over, and
# what matters to the measure is only how many pixels the face itself covers.
WIDE, TALL = 640, 480
CENTRE = (WIDE // 2, TALL // 2)

# How wide a face is, in pixels: at the door, at the end of the path, and the
# smallest this measure will read.
NEAR = 280
MIDDLING = 190
FAR = 120

# How strong a panel's pattern is, as counts of a 0-255 picture. Seven percent
# of the picture's level is an ordinary beat between a phone's pixels and a
# sensor's; two and a half percent is a faint one.
STRONG = 12.0
FAINT = 4.0

# Where a beat falls, in cycles per pixel. A pattern at a fifth of a cycle a
# pixel repeats every five pixels. What lands between 0.15 and 0.47 is what
# this measure looks at; outside that it is either too slow to tell from the
# face's own shading or too fast to have survived the lens.
BEATS = (0.22, 0.33, 0.41)


def _face_frame(
    width: int = NEAR,
    *,
    beat: float = 0.0,
    strength: float = 0.0,
    angle: float = 20.0,
    behind: float = 0.0,
    texture: float = 9.0,
    blur: int = 0,
    level: float = 150.0,
    seed: int = 4,
) -> np.ndarray:
    """One frame: a face on a papered wall, with a grid where asked.

    ``beat`` and ``strength`` put a grating of that many cycles a pixel and
    that many counts **inside the face**; ``behind`` puts the same grating in
    the background instead, which is how the measure is asked whether it
    looks where it says it does. ``texture`` is the face's own fine detail --
    pores, stubble, the edge of an eyelash -- as noise whose power falls away
    with frequency, which is what a face really carries and what a measure of
    "is there anything up there" must not mistake for a grid.
    """
    rng = np.random.default_rng(seed)
    down, across = np.mgrid[0:TALL, 0:WIDE]
    half = width / 2
    inside = (
        ((across - CENTRE[0]) / half) ** 2
        + ((down - CENTRE[1]) / (half * 1.25)) ** 2
    ) <= 1.0
    wall = 110 + 18 * np.sin(across / 23.0) + 9 * np.sin(down / 31.0)
    shade = level + 30 * np.exp(
        -(((across - CENTRE[0]) / half) ** 2 + ((down - CENTRE[1]) / half) ** 2)
    )
    picture = np.where(inside, shade + texture * _grain(rng), wall)
    # The eyes and the mouth: sharp edges, which a face has and a sheet of
    # paper does not, and which spread energy right across the spectrum
    # without putting a peak anywhere in it.
    for at, wide, high in ((-0.30, 0.17, 0.06), (0.30, 0.17, 0.06),
                           (0.45, 0.22, 0.04)):
        mark = (np.abs(down - (CENTRE[1] + at * half)) < high * half) & (
            np.abs(across - CENTRE[0]) < wide * half
        )
        picture = np.where(mark & inside, picture - 45, picture)
    if strength:
        turn = np.deg2rad(angle)
        wave = strength * np.cos(
            2 * np.pi * beat * (across * np.cos(turn) + down * np.sin(turn))
        )
        picture = picture + np.where(inside, wave, 0.0)
    if behind:
        turn = np.deg2rad(angle)
        wave = behind * np.cos(
            2 * np.pi * beat * (across * np.cos(turn) + down * np.sin(turn))
        )
        picture = picture + np.where(inside, 0.0, wave)
    picture = picture + rng.normal(0, 1.1, picture.shape)
    if blur:
        picture = _soften(picture, blur)
    frame = np.clip(picture, 0, 255).astype(np.uint8)
    return np.repeat(frame[:, :, None], 3, axis=2)


def _grain(rng: np.random.Generator) -> np.ndarray:
    """Noise whose power falls away with frequency, as a face's detail does."""
    noise = rng.normal(0, 1, (TALL, WIDE))
    down = np.fft.fftfreq(TALL)[:, None]
    across = np.fft.fftfreq(WIDE)[None, :]
    radius = np.sqrt(down ** 2 + across ** 2)
    radius[0, 0] = np.inf
    shaped = np.fft.ifft2(np.fft.fft2(noise) / radius ** 0.9).real
    shaped = shaped - shaped.mean()
    return shaped / shaped.std()


def _soften(picture: np.ndarray, width: int) -> np.ndarray:
    """A face out of focus, or one the encoder has smoothed into porridge."""
    kernel = np.ones(width | 1) / (width | 1)
    for axis in (0, 1):
        picture = np.apply_along_axis(
            lambda row: np.convolve(row, kernel, "same"), axis, picture
        )
    return picture


_BASIS = np.cos(
    np.pi * (2 * np.arange(8)[:, None] + 1) * np.arange(8)[None, :] / 16
) * np.where(np.arange(8) == 0, np.sqrt(1 / 8), np.sqrt(2 / 8))


def _coded(frame: np.ndarray, step: float) -> np.ndarray:
    """``frame`` through the encoder this device really sends through.

    The eight-by-eight cosine transform of H.264 and H.265, its coefficients
    rounded to multiples of ``step`` and transformed back: the coarser the
    step the more of the high frequencies are rounded to nothing, and the
    more the block edges show. A real encoder weights the step by frequency
    and predicts each block from its neighbours; this does neither, so it is
    a cruder instrument than the real one in the direction that matters --
    it leaves the block grid at full strength.
    """
    tall = frame.shape[0] - frame.shape[0] % 8
    wide = frame.shape[1] - frame.shape[1] % 8
    out = frame.astype(np.float64).copy()
    for channel in range(frame.shape[2]):
        plane = out[:tall, :wide, channel] - 128.0
        blocks = plane.reshape(tall // 8, 8, wide // 8, 8).transpose(0, 2, 1, 3)
        spectrum = _BASIS.T @ blocks @ _BASIS
        # More of the step the higher the frequency, as every real quantiser
        # does, so that a grating near the top of the band is the first thing
        # to go.
        weight = 1 + (np.arange(8)[:, None] + np.arange(8)[None, :]) / 4
        spectrum = np.round(spectrum / (step * weight)) * (step * weight)
        back = _BASIS @ spectrum @ _BASIS.T
        out[:tall, :wide, channel] = (
            back.transpose(0, 2, 1, 3).reshape(tall, wide) + 128.0
        )
    return np.clip(out, 0, 255).astype(np.uint8)


def _faces(frames, width: int = NEAR, offset=(0, 0)) -> list[Face]:
    """One face per frame, its box drawn where the face was painted."""
    half = int(width / 2)
    tall = int(width * 1.25 / 2)
    box = (
        CENTRE[0] - half + offset[0],
        CENTRE[1] - tall + offset[1],
        2 * half,
        2 * tall,
    )
    marks = np.array(
        [
            [box[0] + 0.3 * box[2], box[1] + 0.35 * box[3]],
            [box[0] + 0.7 * box[2], box[1] + 0.35 * box[3]],
            [box[0] + 0.5 * box[2], box[1] + 0.52 * box[3]],
            [box[0] + 0.35 * box[2], box[1] + 0.72 * box[3]],
            [box[0] + 0.65 * box[2], box[1] + 0.72 * box[3]],
        ],
        dtype=np.float32,
    )
    return [Face(box=box, score=0.9, landmarks=marks) for _ in frames]


def _run(count: int = 6, *, step: float = 6.0, **painted) -> list[np.ndarray]:
    """A few frames of the same scene, each with its own grain and phase."""
    return [
        _coded(_face_frame(seed=10 + n, **painted), step) if step else
        _face_frame(seed=10 + n, **painted)
        for n in range(count)
    ]


def _score(frames, width: int = NEAR, **kw) -> float | None:
    return moire(frames, _faces(frames, width, **kw)).score


# The two bars these tests share, measured on the fixtures here and checked
# against the real encoder. A face with no panel in front of it reads 0.10 to
# 0.12 whatever its texture, and 0.25 to 0.35 when the quantiser here is
# turned up past anything a real encoder does; through the real one at
# 2 Mbit/s it reads 0.19. A panel's beat reads 0.81 to 0.99 at the geometries
# it shows at, through the model encoder and the real one alike. The gap
# between them is what a bar would sit in, and the point of the paired tests
# below is that there is one.
NO_GRID = 0.4
A_GRID = 0.6


def test_a_synthetic_grid_reads_as_a_screen():
    frames = _run(beat=0.33, strength=STRONG)

    assert _score(frames) > A_GRID


def test_a_photograph_of_a_face_without_a_grid_does_not():
    # The same face, the same encoder, the same everything, and no panel.
    frames = _run()

    assert _score(frames) < NO_GRID


def test_the_moire_test_is_taken_inside_the_face_not_the_background():
    # A screen standing behind the visitor -- a television in the hall, a
    # tablet on the shelf -- is not the visitor. Read over the whole frame
    # this scores as high as a screen held up to the door, which would call
    # every living face in front of a television a spoof.
    behind = _run(beat=0.33, behind=STRONG)

    assert _score(behind) < NO_GRID


def test_a_grid_on_the_face_alone_is_found_though_the_wall_is_plain():
    # The other half of the pair: the same measure, the grid moved from the
    # wall to the face, and nothing else changed.
    on_the_face = _run(beat=0.33, strength=STRONG)

    assert _score(on_the_face) > A_GRID


@pytest.mark.parametrize("beat", BEATS)
@pytest.mark.parametrize("angle", [20.0, 45.0, 72.0])
def test_a_panel_is_found_at_the_geometries_it_shows_a_pattern_at(
    beat, angle
):
    # A panel's beat moves with the distance and the angle it is held at:
    # the pitch of its cells against the pitch of the sensor's gives a
    # pattern that can land anywhere in the band, at any angle, and that
    # vanishes altogether at some geometries. Swept over both, because
    # asserting at one geometry would say only that one beat was found.
    #
    # The three beats here are chosen clear of the encoder's own lattice,
    # and that is not a sleight of hand: the geometries that fall on it are
    # swept in the two tests below, with the measurement of how many of them
    # there are. Leaving them silently out of a sweep is how a measure comes
    # to look better than it is; naming them is the alternative.
    frames = _run(beat=beat, strength=STRONG, angle=angle)

    assert _score(frames) > A_GRID


@pytest.mark.parametrize("beat", BEATS)
@pytest.mark.parametrize("angle", [0.0, 90.0])
def test_a_panel_held_square_to_the_sensor_is_missed_and_not_invented(
    angle, beat
):
    # The first of the two holes, and the larger. A panel held exactly
    # square beats along one of the picture's own axes, which is where every
    # one of these encoders puts the energy of its block edges, and the two
    # cannot be told apart. The axes are therefore left out of the reading
    # and such a panel reads as a face.
    #
    # It takes about five degrees of tilt in the hand to clear the lines
    # that are left out, which is less than anyone holds a phone to within;
    # the sweep above finds a panel at six degrees off square.
    frames = _run(beat=beat, strength=STRONG, angle=angle)

    assert _score(frames) < NO_GRID


@pytest.mark.parametrize(
    "beat, angle, reads",
    [(0.20, 72.0, 0.11), (0.44, 45.0, 0.12), (0.36, 45.0, 0.41),
     (0.20, 20.0, 0.52)],
)
def test_a_beat_on_the_encoder_s_own_lattice_is_weakened_or_missed(
    beat, angle, reads
):
    # The second hole, and the smaller. The block grid is taken out of the
    # picture by averaging the encoder's own tile and subtracting it, which
    # removes everything repeating exactly every sixteen pixels in both
    # directions at once -- and a panel whose beat happens to land there
    # goes with it. Swept over the whole band at every six degrees, a strong
    # panel is found at 218 of 240 geometries: sixteen of the twenty-two
    # misses are the square-on case above and the other six are these. The
    # curve is written out rather than summarised, because what a near miss
    # of the lattice costs -- a beat landing a line or two off it keeps half
    # its score, one landing on it keeps none -- is the shape of the hole.
    frames = _run(beat=beat, strength=STRONG, angle=angle)

    assert _score(frames) == pytest.approx(reads, abs=0.06)


@pytest.mark.parametrize("beat", [0.03, 0.08, 0.12])
def test_a_beat_too_slow_for_the_band_is_not_claimed_as_a_screen(beat):
    # The honest limit, and it is a real one: a panel far enough away, or
    # fine enough, that its beat is slower than one cycle in seven pixels is
    # indistinguishable from the shading of a face, and this measure does not
    # claim it. A screen can therefore be missed; it is never invented.
    frames = _run(beat=beat, strength=STRONG)

    assert _score(frames) < NO_GRID


@pytest.mark.parametrize("step", [2.0, 6.0, 14.0, 24.0])
def test_a_panel_survives_the_encoding_this_device_sends_through(step):
    # Whether the thing being looked for reaches this layer at all. The
    # frames arrive having been through H.265 in the camera and an MJPEG
    # re-encode in the grab, and both destroy exactly the high frequencies a
    # moire lives in. Measured through the real encoder at 2880x1620: a
    # seven percent beat at a third of a cycle a pixel came back with a peak
    # 10500 times the middling power of its own band at 2 Mbit/s and 11700
    # at 800 kbit/s, against 17 and 33 for the same face without it. It
    # survives. What does not survive is in the test below.
    frames = _run(beat=0.33, strength=STRONG, step=step)

    assert _score(frames) > A_GRID


@pytest.mark.parametrize("width", [NEAR, MIDDLING])
def test_a_faint_beat_still_reads_on_a_face_of_this_size(width):
    # Two and a half percent of the picture's level, which is a weak beat.
    frames = _run(beat=0.33, strength=FAINT, width=width)

    assert _score(frames, width) > A_GRID


def test_a_face_too_small_for_the_band_refuses_rather_than_reading_noise():
    # And the other side of it, measured through the real encoder rather
    # than assumed. On a crop of 160 pixels a face with no panel reads 0.19
    # and a panel 0.89 to 0.997; on a crop of 80 the same face reads 0.44
    # and the same panel 0.31 to 0.99, which is no separation at all. So a
    # face below about a hundred and eighty pixels across is refused. A
    # visitor at the end of the path holding up a phone is not caught by
    # this measure, and that is written down rather than papered over.
    frames = _run(beat=0.33, strength=FAINT, width=FAR)

    signal = moire(frames, _faces(frames, FAR))

    assert signal.score is None and "small" in signal.why


@pytest.mark.parametrize("step", [14.0, 24.0, 40.0])
def test_the_encoder_s_own_block_grid_is_not_a_screen(step):
    # The mirror of the fault this layer keeps making. A coded picture
    # carries a regular pattern of its own -- the edges of the eight-by-eight
    # blocks every one of these codecs cuts the picture into -- and the
    # coarser the quantiser the stronger it is. It is a grid, it is regular,
    # it is exactly where a moire would be, and a measure that did not know
    # about it would call every badly coded face a screen.
    frames = _run(step=step)

    assert _score(frames) < NO_GRID


@pytest.mark.parametrize("texture", [9.0, 20.0, 40.0])
def test_a_face_s_own_fine_detail_is_not_a_grid_however_much_of_it(texture):
    # Stubble, pores, the weave of a scarf: fine detail, plenty of it, and
    # none of it regular. What separates it from a panel is not how much
    # energy is up there but whether any of it stands out of its own
    # neighbourhood, which is why each bin is weighed against the middling
    # power at its own distance from the middle rather than against the
    # whole band.
    frames = _run(texture=texture)

    assert _score(frames) < NO_GRID


@pytest.mark.parametrize("blur", [7, 13])
def test_a_crop_with_no_detail_of_its_own_refuses_rather_than_saying_no_grid(
    blur
):
    # The fault the pulse shipped three times, from the other side: a test
    # whose own instrument cannot see still returns an answer, and the
    # answer looks measured. A face out of focus, or smoothed to porridge by
    # a starved encoder, carries nothing at all at the frequencies a panel
    # would show in -- so the absence of a panel there says nothing, and the
    # measure says that rather than reporting a clean face.
    frames = _run(blur=blur)

    signal = moire(frames, _faces(frames))

    assert signal.score is None
    assert "detail" in signal.why


def test_a_blurred_face_with_a_panel_behind_the_blur_still_refuses():
    # And the guard is a guard and not a filter: with the detail gone, a
    # grating that was there before the blur is gone with it, and the
    # refusal is the right answer rather than a missed screen.
    frames = _run(beat=0.33, strength=STRONG, blur=13)

    assert moire(frames, _faces(frames)).score is None


def test_a_face_with_almost_no_texture_of_its_own_refuses_as_well():
    # The other way a crop can fail to carry the measurement, and the one
    # that was nearly missed: not blurred, perfectly sharp, and simply
    # smooth -- a face in flat light with no stubble and no pores. There is
    # then nothing of the face's own up in the band and what is left is the
    # encoder's leavings, which are peaky. Read anyway through the real
    # encoder it scored 0.63 to 0.75, which is what a panel scores. It
    # carries 0.07 of its detail in the band where an ordinary face carries
    # 0.15, and that is what refuses it.
    frames = _run(texture=2.0)

    signal = moire(frames, _faces(frames))

    assert signal.score is None and "detail" in signal.why


def test_one_frame_with_a_panel_among_many_without_does_not_carry_the_run():
    # A single frame can show a peak for any number of reasons -- a flash on
    # a pair of glasses, a car's headlamp through the glass. What is read is
    # the middling frame of the run, so one of anything cannot carry it.
    frames = _run(count=6)
    frames[2] = _coded(
        _face_frame(width=NEAR, beat=0.33, strength=STRONG, seed=12), 6.0
    )

    assert _score(frames) < NO_GRID


def test_one_frame_that_could_be_read_does_not_carry_a_run_that_could_not():
    # The same rule applied to the guard rather than to the score, which is
    # where it was missing: five frames of a dark corridor that carry nothing
    # but this sensor's grain, and one frame of a lit wall. The run is a run
    # of frames nobody could read a grid in, and one readable frame among
    # them does not make it readable -- the middling frame decides that too.
    night = _real("night-blue-light")
    day = _real("lit-by-the-timed-light")
    frames = [night, night, day, night, night]
    faces = [_somewhere(840, 460) for _ in frames]

    assert moire(frames, faces).score is None


def test_a_panel_in_every_frame_does_carry_the_run():
    # The pair of the test above: a panel is in every frame, because a panel
    # does not go away between frames.
    frames = _run(count=6, beat=0.33, strength=STRONG)

    assert _score(frames) > A_GRID


def test_a_box_that_runs_off_the_edge_of_the_frame_is_read_from_what_is_there():
    # The detector's box may run off the frame; the docstring on Face says
    # so. What is inside the frame is read, and if too little of it is left
    # the run is refused rather than read from a crop padded with nothing.
    frames = _run(beat=0.33, strength=STRONG)
    pushed = moire(frames, _faces(frames, NEAR, offset=(-260, 0)))

    assert pushed.score is None or pushed.score > A_GRID


def test_what_was_measured_is_said_in_words_with_the_score():
    frames = _run(beat=0.33, strength=STRONG)

    signal = moire(frames, _faces(frames))

    assert "6 frames" in signal.why
    # How wide the crop was and how much detail it carried, because what the
    # measure could have seen is as much of the answer as what it did see.
    assert "pixels" in signal.why and "detail" in signal.why


def test_frames_and_faces_of_different_lengths_are_refused():
    frames = _run(count=6)

    with pytest.raises(ValueError, match="one run"):
        moire(frames, _faces(frames)[:4])


def test_no_frames_at_all_refuse_rather_than_scoring_zero():
    signal = moire([], [])

    assert signal.score is None


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((40, 40), np.uint8),
        np.zeros((40, 40, 4), np.uint8),
        np.zeros((40, 40, 3), np.float32),
    ],
    ids=["no channels", "four channels", "not whole numbers"],
)
def test_a_frame_that_is_not_a_frame_is_the_caller_s_mistake(frame):
    faces = [Face(box=(0, 0, 20, 20), score=0.9, landmarks=np.zeros((5, 2)))]

    with pytest.raises(ValueError):
        moire([frame], faces)


def test_what_comes_back_is_a_signal():
    frames = _run()

    assert isinstance(moire(frames, _faces(frames)), Signal)


# ---------------------------------------------------------------------------
# The camera's own frames. Everything above this line is painted inside this
# file, and a scene invented to carry texture always carries some where a
# pale corridor wall does not. These two are the whole frames at the size the
# device really sends them, and they were asked the same questions.
#
# They were the owner's own and are not in a public repository. What is
# committed is stand-ins at the same size, painted by ``tools/make_scenes.py``
# to carry what these tests read: a wall with fine texture and nothing
# regular in it, a floor laid in tiles that does read as a grid, a night
# frame with too little in the band to be read at all, and the clock the
# camera burns into its own corner. ``VD1_CORRIDOR_FRAMES`` points this at
# the real ones.


# Where the camera burns its own clock into the picture: white figures on
# black, in the top right corner, about a hundred and twenty rows deep.
CLOCK_ROWS = 160


def _real(name: str) -> np.ndarray:
    """One frame of the bench, in the channel order the rest of vision uses."""
    return frames.load(name)


def _somewhere(x: int, y: int, across: int = 240) -> Face:
    """The box a detector would have drawn for a face crop ``across`` wide."""
    wide = int(round(across / 0.70))
    return Face(
        box=(x, y, wide, wide),
        score=0.9,
        landmarks=np.zeros((5, 2), dtype=np.float32),
    )


# A grid of places over the real frames, below the camera's burnt-in clock.
PLACES = [
    (x, y)
    for y in range(CLOCK_ROWS, 1620 - 360, 300)
    for x in range(0, 2880 - 360, 420)
]
# The same, less the bottom band, where this corridor's floor is laid in
# tiles. A floor of tiles is a regular grid and reads as one; it has its own
# test below, which asserts that it does.
WALLS = [(x, y) for x, y in PLACES if y < 1000]


@pytest.mark.parametrize("where", PLACES, ids=[f"{x},{y}" for x, y in PLACES])
def test_the_night_this_camera_sends_is_refused_rather_than_read(where):
    # Swept across the whole frame rather than asserted at one lucky place,
    # and it is the sweep that matters: read without the guard below, the
    # owner's own night frame comes back as a panel at 0.65 on the middling
    # crop and 0.79 at worst, with nothing in front of the lens but a dark
    # corridor. What it is reading is this sensor's own row pattern -- a
    # ripple every two and a third pixels, a few lines off the axis, where a
    # panel's beat lives -- and at a tenth of a count of scene texture there
    # is nothing to drown it. The honest answer is that nothing could be seen
    # here, and the guard is a reading of the crop's own detail in counts.
    frame = _real("night-blue-light")
    face = _somewhere(*where)

    assert moire([frame], [face]).score is None


def test_the_night_says_how_many_counts_it_had_to_read():
    # And it says so in counts, because that is what decided: this crop
    # carries 0.38 counts of detail in the band where the corridor's lit
    # walls carry 0.82 to 6, and its strongest line stands 214 times out of
    # its neighbourhood, which would have read 0.64 as a panel.
    frame = _real("night-blue-light")

    signal = moire([frame], [_somewhere(840, 1060)])

    assert signal.score is None and "counts" in signal.why


@pytest.mark.parametrize("where", WALLS, ids=[f"{x},{y}" for x, y in WALLS])
def test_the_lit_corridor_this_camera_sends_carries_no_screen(where):
    # The other half, because a guard that refuses everything would pass the
    # test above and be worthless. Under its own timed light the walls of this
    # corridor are read -- they carry 0.8 to 6 counts of detail in the band --
    # and what they read is no screen.
    frame = _real("lit-by-the-timed-light")
    face = _somewhere(*where)

    signal = moire([frame], [face])

    assert signal.score is None or signal.score < NO_GRID


@pytest.mark.parametrize("x", [840, 1260, 1680])
def test_the_tiled_floor_of_this_corridor_reads_as_a_grid(x):
    # The second stated limit, and the more useful of the two: the floor is
    # laid in tiles about nine pixels across at this end of the corridor, and
    # that is a regular pattern at exactly the frequencies a panel beats at.
    # It reads 0.53 to 0.94. Nothing here can tell a panel from any other
    # regular thing; what keeps that from making a spoof of every visitor is
    # that the reading is taken inside the face and nowhere else.
    frame = _real("lit-by-the-timed-light")

    signal = moire([frame], [_somewhere(x, 1060)])

    assert signal.score is not None and signal.score > NO_GRID


def test_a_panel_laid_over_the_owner_s_own_wall_is_still_found():
    # And the true case on the same real frame: a beat of seven percent, which
    # is an ordinary one between a phone's pixels and a sensor's, laid over
    # the corridor's own wall and put through the encoder model. Measured
    # through the real libx264 at CRF 23, the real libx265 at CRF 28 and a
    # real MJPEG still, the same beat on this same frame reads 0.93 to 1.00 on
    # crops of 144 and 224 pixels.
    frame = _real("lit-by-the-timed-light")
    face = _somewhere(120, 300)
    down, across = np.mgrid[0:1620, 0:2880]
    ripple = 1.0 + 0.07 * np.sin(
        2 * np.pi * 0.25 * (across * np.cos(0.4) + down * np.sin(0.4))
    )
    panel = np.clip(
        frame.astype(np.float64) * ripple[:, :, None], 0, 255
    ).astype(np.uint8)

    assert moire([_coded(panel, 6.0)], [face]).score > A_GRID


def _through_this_camera(frame: np.ndarray) -> np.ndarray:
    """``frame`` back through this camera's own still encoder.

    The quantisation tables are read out of the owner's own snapshot rather
    than guessed at, so this is the encoder the device really has: its luma
    table averages 33 and reaches 83 in the corner, which is where the
    detail a moire lives in sits. It is harsher than anything the video path
    does -- it takes a plate of two counts of grain down to a quarter of a
    count between neighbours -- and it is the reason the band this measure
    reads can be empty on a picture that looks perfectly sharp.
    """
    import io

    from PIL import Image

    tables = Image.open(frames.path("lit-by-the-timed-light")).quantization
    held = io.BytesIO()
    Image.fromarray(frame[:, :, ::-1]).save(
        held, format="JPEG", qtables=tables, subsampling=2
    )
    held.seek(0)
    back = np.asarray(Image.open(held).convert("RGB"))[:, :, ::-1]
    return np.ascontiguousarray(back)


@pytest.mark.parametrize("beat", [0.18, 0.25, 0.33, 0.44])
@pytest.mark.parametrize(
    "depth, survives", [(0.07, True), (0.025, False)],
    ids=["an ordinary beat", "a faint one"],
)
def test_what_of_a_beat_survives_this_camera_s_own_still_encoder(
    beat, depth, survives
):
    # Swept over the beat as well as its strength, because the band is wide
    # and the quantiser is harshest at the top of it. An ordinary beat --
    # seven percent of the picture's level -- comes through at 0.96 to 0.98
    # everywhere in the band. A faint one at two and a half percent does not
    # come through this encoder at all: 0.13 to 0.32, where the bare wall
    # reads 0.12. Through libx264 at CRF 23 that same faint beat reads 0.68
    # to 0.97, so what this measure can catch depends on where its frames
    # were taken from, and that is a limit to state rather than to tune away.
    frame = _real("lit-by-the-timed-light")
    face = _somewhere(120, 300)
    down, across = np.mgrid[0:1620, 0:2880]
    ripple = 1.0 + depth * np.sin(
        2 * np.pi * beat * (across * np.cos(0.4) + down * np.sin(0.4))
    )
    panel = np.clip(
        frame.astype(np.float64) * ripple[:, :, None], 0, 255
    ).astype(np.uint8)

    signal = moire([_through_this_camera(panel)], [face])

    assert signal.score is not None
    assert (signal.score > A_GRID) is survives


def test_this_camera_s_own_encoder_leaves_the_wall_readable_and_clean():
    # The twin: the same frame through the same encoder with no panel in
    # front of it is read -- it carries 1.7 counts in the band, where the bar
    # is 0.75 -- and reads no screen. Without this the test above could be
    # passed by a measure that refused everything.
    frame = _real("lit-by-the-timed-light")

    signal = moire([_through_this_camera(frame)], [_somewhere(120, 300)])

    assert signal.score is not None and signal.score < NO_GRID
    assert "counts" in signal.why


def test_the_camera_s_own_clock_burnt_into_the_corner_reads_as_a_grid():
    # A stated limit, asserted so that nobody can close it in silence: the
    # date the camera paints into the top right of every frame is white
    # strokes on black, regular enough to read as a panel at 0.73. It is the
    # only place in either real frame that does. No face box will ever sit
    # there -- it is the corner of the picture -- but a measure that reads a
    # regular pattern reads every regular pattern, and the tiles of this
    # corridor's floor read 0.97 for the same reason.
    frame = _real("night-blue-light")

    signal = moire([frame], [_somewhere(2000, 0)])

    assert signal.score is not None and signal.score > A_GRID


@pytest.mark.parametrize("grain", [0.25, 0.5, 0.75])
@pytest.mark.parametrize("level", [20, 60, 128, 200])
def test_a_crop_of_nothing_but_the_sensor_s_grain_cannot_show_a_grid(
    level, grain
):
    # The guard's own ability to guard, swept over both the level and the
    # grain rather than asserted at one of each. A plate with nothing in it
    # but sensor noise has the whitest spectrum there is, so the share of its
    # power that lies in the band -- the other guard, which catches a blurred
    # face -- reads 1.0 there, which is the most confident "I can see" the
    # measure has. What it can see is nothing: there is no scene in the crop
    # at all. Read anyway it comes back at 0.10 to 0.13, which reads as a
    # clean face and is exactly the fault the pulse shipped three times.
    rng = np.random.default_rng(3)
    plate = np.clip(
        level + rng.normal(0, grain, (420, 420, 3)), 0, 255
    ).astype(np.uint8)

    signal = moire([plate], [_somewhere(60, 60)])

    assert signal.score is None
    assert "counts" in signal.why


@pytest.mark.parametrize("grain", [2.0, 4.0])
def test_a_crop_grainy_enough_to_show_a_beat_is_read_and_shows_it(grain):
    # The twin of the test above, and the reason the bar is where it is
    # rather than higher. Grain that is loud enough to be seen is loud enough
    # to prove the picture still carries those frequencies, so a beat laid on
    # it would have shown -- and does. The refusal above is about a crop that
    # carries nothing, not about a crop that carries nothing interesting.
    rng = np.random.default_rng(5)
    down, across = np.mgrid[0:420, 0:420]
    plate = 128 + rng.normal(0, grain, (420, 420))
    ripple = 9.0 * np.cos(2 * np.pi * 0.33 * (across * 0.94 + down * 0.34))
    bare = np.repeat(np.clip(plate, 0, 255).astype(np.uint8)[:, :, None], 3, 2)
    panel = np.repeat(
        np.clip(plate + ripple, 0, 255).astype(np.uint8)[:, :, None], 3, 2
    )
    face = _somewhere(60, 60)

    assert moire([bare], [face]).score < NO_GRID
    assert moire([panel], [face]).score > A_GRID


def test_how_much_the_crop_carried_is_said_with_the_score_as_well():
    # In the same words as the verdict, so that a reading taken on a crop
    # that could barely carry it can be told from one taken on a crop that
    # could, without reading the code.
    frames = _run(beat=0.33, strength=STRONG)

    signal = moire(frames, _faces(frames))

    assert "counts" in signal.why


# ---------------------------------------------------------------------------
# The beat a panel leaves in time, and what a flickering corridor leaves too
# ---------------------------------------------------------------------------
#
# A panel refreshes at 60 or 120 Hz. Sampled at the eight or nine distinct
# pictures a second this camera really sends, what is left of that refresh is
# a slow swing of the face's brightness at whatever rate the two fold down
# to -- and it is on the face only, because the wall behind is not lit by the
# panel. A corridor lamp dimmed by chopping its supply swings too, and swings
# everything, which is what the rim is there to tell apart.
#
# The separations these fixtures are written against were measured on the
# owner's own frames and are quoted in `screen.beat`'s own prose; what is
# made up here is the panel, since no screen has ever been held up to this
# door while it recorded.
#
# **Nothing weighs this measure.** It is not one of `verdict.MEASURES` and
# there is no bar for it anywhere, because it also accuses a living face --
# a heart swings the face's brightness at a rate in the band with the wall
# behind it still, which is exactly what it looks for. The last test in this
# file is the one that says so, and it is the one to answer before anybody
# wires this into a verdict.

# A run long enough to carry the twelve rates the measure asks for, and
# shaped like the runs this camera really sends: it delivers 12.6 pictures a
# second and about a third of them are the one before, repeated, which the
# verdict layer drops before anything is measured. So the clock that arrives
# here is an uneven one -- three frames out of every four of an even grid --
# and twenty-one of them span 2.1 seconds and carry thirteen rates.
BEAT_FRAMES = 21
BEAT_STEP = 1 / 12.6
BEAT_KEPT = 4
# Where a 60 Hz panel's refresh folds down to against such a clock, and how
# deep the swing it leaves is. Five percent is an ordinary one.
BEAT_RATE = 3.1
BEAT_DEEP = 0.05


def _stream_clock(count: int, step: float = BEAT_STEP) -> list[float]:
    """When ``count`` frames of this stream really arrive, repeats dropped."""
    even = (at * step for at in range(count * BEAT_KEPT))
    kept = [
        when
        for at, when in enumerate(even)
        if at % BEAT_KEPT != BEAT_KEPT - 1
    ]
    return kept[:count]
# A face small enough to leave a whole box-width of corridor around it, which
# is what this measure sets the face against.
SMALL = 120

# The two bars these tests share. They are the measure's own, taken from the
# owner's own frames rather than from these fixtures: on 125 two-second
# windows of his still corridor an empty corridor reads 0.246 at worst, the
# same frames darkened to his camera's measured night level 0.257, a lamp
# swinging the whole corridor 0.192, and a real arrival 0.173, while a
# simulated panel's tenth percentile is 0.564. A bar at 0.40 sits in that
# gap. On the fixtures here the same cases read 0.06, 0.05, 0.00 and 0.47 to
# 0.59, so the gap is wider here than at the door -- which is the usual way
# round and why the real numbers are the ones quoted.
NO_BEAT = 0.25
A_BEAT = 0.40


def _lit_run(
    count: int = BEAT_FRAMES,
    *,
    step: float = BEAT_STEP,
    depth: float = 0.0,
    rate: float = BEAT_RATE,
    whole: bool = False,
    panel: float = 1.0,
    width: int = SMALL,
    level: float = 140.0,
    grain: float = 1.1,
    times: list[float] | None = None,
    seed: int = 5,
) -> tuple[list[np.ndarray], list[float]]:
    """One still scene, filmed, with a brightness swing where asked.

    ``depth`` is how much of its own level the swing moves, ``rate`` how fast
    in hertz, and ``whole`` whether it falls on the corridor as well as on
    the face -- which is the difference between a panel and a dimmed lamp.
    ``panel`` is how many times the face's own box the lit thing covers.
    """
    rng = np.random.default_rng(seed)
    scene = _face_frame(width=width, level=level).astype(np.float64)
    when = times if times is not None else _stream_clock(count, step)
    half = int(width / 2)
    tall = int(width * 1.25 / 2)
    lit = np.ones(scene.shape[:2], dtype=bool)
    if not whole:
        lit = (
            np.abs(np.arange(TALL)[:, None] - CENTRE[1]) <= tall * panel
        ) & (np.abs(np.arange(WIDE)[None, :] - CENTRE[0]) <= half * panel)
    frames = []
    for moment in when:
        swing = 1.0 + depth * np.cos(2 * np.pi * rate * moment + 0.3)
        picture = scene * np.where(lit, swing, 1.0)[:, :, None]
        picture = picture + rng.normal(0, grain, picture.shape)
        frames.append(np.clip(picture, 0, 255).astype(np.uint8))
    return frames, list(when)


def _read_beat(**given) -> Signal:
    frames, when = _lit_run(**given)
    width = given.get("width", SMALL)
    return beat(frames, _faces(frames, width=width), when)


def test_a_panel_swinging_on_the_face_alone_is_a_screen():
    # The whole measure in one case: something in front of this camera is
    # changing its brightness at a steady rate, and the corridor around it is
    # not. Nothing but a lit panel does that.
    said = _read_beat(depth=BEAT_DEEP)

    assert said.score is not None, said.why
    assert said.score > A_BEAT, said.why


def test_a_lamp_flickering_on_the_whole_corridor_accuses_nobody():
    # A corridor lamp dimmed by chopping its supply swings exactly as a panel
    # does and swings the wall with it. Read from the face alone the two are
    # the same picture; it is the rim that parts them, and this is the case
    # that says so.
    panel = _read_beat(depth=BEAT_DEEP)
    lamp = _read_beat(depth=BEAT_DEEP, whole=True)

    assert lamp.score is None or lamp.score < NO_BEAT, lamp.why
    assert panel.score is not None and panel.score > A_BEAT


def test_a_still_corridor_with_nobody_in_front_of_it_is_not_a_panel():
    # The floor this measure is read against: a scene that is simply there,
    # filmed, with the sensor's own grain on it and nothing swinging.
    said = _read_beat()

    assert said.score is None or said.score < NO_BEAT, said.why


def test_a_dark_corridor_is_not_a_panel_either():
    # The question the spatial measure gets wrong. Ninety-one crops of this
    # camera's own night frame read as a panel at 0.65 on `moire`, because
    # the sensor's row pattern is a regularity in *space* and there is no
    # scene to drown it. Grain is not a regularity in *time*: it favours no
    # rate, so it leaves no beat however loud it is.
    said = _read_beat(level=22.0, grain=5.0)

    assert said.score is None or said.score < NO_BEAT, said.why
    # And a panel held up in that same dark corridor is still found, so the
    # quiet reading above is a measurement and not a blindness.
    lit = _read_beat(level=22.0, grain=5.0, depth=BEAT_DEEP)
    assert lit.score is not None and lit.score > A_BEAT, lit.why


def test_a_panel_wider_than_the_corridor_it_is_set_against_is_missed():
    # The stated limit, pinned so that nobody has to find it twice. What this
    # reads is the face against the corridor around it; a screen big enough
    # to cover that corridor as well swings both, and swinging both is what a
    # lamp does. Such a panel is missed, which is the safe direction -- it is
    # never a living face that is lost.
    wide = _read_beat(depth=BEAT_DEEP, panel=3.0)
    assert wide.score is None or wide.score < NO_BEAT, wide.why
    # It goes out by degrees rather than at a cliff: the same panel at twice
    # the box still reads 0.49 here and at two and a half times 0.22.
    some = _read_beat(depth=BEAT_DEEP, panel=2.0)
    assert some.score is not None and some.score > A_BEAT, some.why


def test_the_beat_is_read_where_the_frames_really_fell():
    # This stream sends some pictures twice and the verdict layer drops the
    # repeats, so what arrives here is an uneven clock -- which is what every
    # run above is built on. The rates are fitted at the instants the frames
    # were really taken, as the pulse fits them, and nothing is invented
    # between them.
    when = _stream_clock(BEAT_FRAMES)
    gaps = {round(later - sooner, 6) for sooner, later in zip(when, when[1:])}
    assert len(gaps) > 1, "this fixture is meant to be an uneven clock"

    said = _read_beat(depth=BEAT_DEEP)

    assert said.score is not None, said.why
    assert said.score > A_BEAT, said.why


def test_a_run_too_short_to_hold_enough_rates_is_refused_and_says_so():
    # Measured on the owner's own still corridor at five boxes and twenty-five
    # starts: with six or eight rates the tenth percentile of a panel's score
    # (0.35 and 0.21) sits inside the range an empty corridor reads by itself
    # (up to 0.23), and the two cannot be told apart. With twelve the panel's
    # tenth percentile is 0.56 against the corridor's 0.25.
    said = _read_beat(count=9, depth=BEAT_DEEP)

    assert said.score is None
    assert "rates" in said.why


def test_a_clock_that_repeats_or_goes_back_is_refused():
    frames, when = _lit_run(depth=BEAT_DEEP)
    backwards = list(when)
    backwards[7], backwards[8] = backwards[8], backwards[7]

    said = beat(frames, _faces(frames, width=SMALL), backwards)

    assert said.score is None
    assert "clock" in said.why


def test_a_face_with_no_corridor_beside_it_is_refused():
    # The same refusal the pulse makes, and for the same reason: a face that
    # fills the frame leaves nothing to set it against, and reaching back
    # inside the box for a reference would set the panel against itself.
    said = _read_beat(depth=BEAT_DEEP, width=520)

    assert said.score is None
    assert "beside" in said.why


def test_a_face_pinned_at_an_end_of_the_scale_is_refused():
    # A pixel at either end of the scale has stopped answering: the light may
    # swing and it will not move. Where most of the face or its rim is there,
    # a quiet reading says nothing about what was in front of the lens.
    said = _read_beat(depth=BEAT_DEEP, level=252.0, grain=0.4)

    assert said.score is None
    assert "scale" in said.why


def test_a_rim_too_unsettled_to_witness_is_refused_rather_than_believed():
    # The hole this guard closes, and it is the one that matters: where the
    # corridor around the face is swinging about by itself -- a visitor
    # walking up, a door opening behind -- a lamp's flicker does not stand
    # out of it, the rim reports nothing, and a measure that went on reading
    # would call that lamp a screen. Measured on the owner's own arrival, a
    # walking visitor's rim swings 0.7 to 4.6 per cent of its own level,
    # which is as deep as the beat being looked for.
    frames, when = _lit_run(depth=BEAT_DEEP)
    rng = np.random.default_rng(11)
    unsettled = []
    for at, frame in enumerate(frames):
        picture = frame.astype(np.float64)
        # The corridor, and not the face, wandering by a seventh of its
        # own level, which puts its floor at 3.3% against the 4.5% the
        # panel swings the face by: a lamp that deep would not have shown
        # against it, so there is no comparison left to make.
        wall = np.ones(picture.shape[:2], dtype=bool)
        tall = int(SMALL * 1.25 / 2)
        wall[
            CENTRE[1] - tall:CENTRE[1] + tall,
            CENTRE[0] - SMALL // 2:CENTRE[0] + SMALL // 2,
        ] = False
        drift = 1.0 + 0.15 * rng.normal()
        picture = picture * np.where(wall, drift, 1.0)[:, :, None]
        unsettled.append(np.clip(picture, 0, 255).astype(np.uint8))

    said = beat(unsettled, _faces(unsettled, width=SMALL), when)

    assert said.score is None
    assert "rim" in said.why


def test_lists_of_different_lengths_are_a_caller_s_mistake():
    frames, when = _lit_run()
    faces = _faces(frames, width=SMALL)

    with pytest.raises(ValueError, match="one run"):
        beat(frames, faces[:-1], when)
    with pytest.raises(ValueError, match="one run"):
        beat(frames, faces, when[:-1])


def test_no_frames_at_all_is_an_answer_and_not_a_failure():
    said = beat([], [], [])

    assert said.score is None and "no frames" in said.why


def test_a_living_heart_reads_as_a_panel_here_and_that_is_why_nothing_reads_this():
    """The measurement that keeps ``beat`` out of the verdict.

    Blood swings the colour of the skin, a count or two, at a rate between
    0.7 and 4 Hz, on the face and not on the wall behind it -- which is, word
    for word, what this measure looks for. Half a per cent at 2.9 Hz, which
    is an ordinary pulse in brightness at a hurried heart rate, reads 0.61
    here; the ``verdict`` module's own living-face run reads 0.999, and 0.976
    with the heart's band taken out of the rates searched, since a line that
    loud leaks past the band's edge on an uneven clock.

    **The rim cannot part them.** What it separates is "on the face" from
    "on the room", and a heart and a panel are both on the face. Anyone
    minded to wire this into a verdict has to answer this test first.
    """
    heart = _read_beat(depth=0.005, rate=2.9)

    assert heart.score is not None
    assert heart.score > A_BEAT, heart.why
    # Not a quirk of one rate: a pulse anywhere in the band that the run's
    # own rates land on reads as a panel.
    for rate in (1.9, 2.4, 3.4):
        said = _read_beat(depth=0.01, rate=rate)
        assert said.score is None or said.score > NO_BEAT, f"{rate}: {said.why}"
