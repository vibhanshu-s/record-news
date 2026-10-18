"""Detection that an image is a screenshot of a social post.

A fabricated screenshot is the dominant misinformation carrier on messaging
platforms and it has **no other verification path**. Reverse image search finds
nothing (the artefact is new), first-seen dating dates the screenshot rather
than the event, and OCR happily recovers a perfectly coherent sentence that was
never posted by anyone. The claim inside the frame is unfalsifiable through the
normal evidence pipeline because the thing being asserted is an *act of
utterance*, and the only record of that act is the image itself — which is
attacker-controlled.

So the useful output is not "is this fake" but "this asserts that someone said
something, and that assertion is unsupported by anything outside the image".
When this detector fires the caller adds Axis-2 `UNVERIFIED_ATTRIBUTION`, which
is a *frame* flag: it says nothing about whether the quoted content is true,
which is the whole point of keeping the two axes orthogonal. An accurate
screenshot of a real post and a fabricated one are equally unattributable from
pixels alone, and the flag is honest about that.

**Tuned for precision, explicitly.** A false positive attaches a doubt marker
to a genuine photograph, which is the failure mode that discredits the product
— users forgive "we couldn't tell", they do not forgive being told a real photo
is a suspect screenshot. A miss costs only the absence of a flag. Three
independent conditions must hold before firing:

  1. the weighted cue score clears a threshold;
  2. at least two cues fire, ignoring aspect ratio (which is nearly free for an
     attacker to change and common in genuine phone photos);
  3. at least one *UI-specific* cue fires — an avatar disc, a header text line,
     or the short display-name/handle/timestamp stack. Flat tone plus a uniform
     band is what a photograph of a wall or a sky looks like, and those two
     alone must never be sufficient.

**What it does not do.** No template matching against platform layouts, no
logo classifier, no OCR of the handle. Layouts change every few months, logo
detection ships a white-box classifier to the adversary, and the handle text is
trivially editable. The cues here are structural properties of rendered UI —
flat synthetic tone, axis-aligned uniform bands, a circular masked region, and
short high-contrast glyph rows — which survive theme changes and recompression
and cannot be removed without also removing the thing that makes a screenshot
look like a screenshot. An attacker can still defeat this by photographing a
screen, and that is an accepted, documented limit rather than a bug.

Everything operates on `GrayImage` so the detector runs with no image library
installed and is testable from a bytes literal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from services.pipeline.contracts.types import FrameFlag, Signal
from services.pipeline.media.hashing import GrayImage, decode_grayscale, downsample
from services.pipeline.media.ocr import STROKE_DELTA, TEXT_ROW_RATE, row_transition_rate


class ScreenshotCue(str, Enum):
    """Individually weak, jointly specific. Reported so a decision is auditable."""

    #: Rendered UI collapses onto a handful of tones; photographs do not.
    TONE_CONCENTRATION = "tone_concentration"
    #: A run of near-uniform rows at the top or bottom — status bar, nav chrome.
    HORIZONTAL_CHROME_BAND = "horizontal_chrome_band"
    #: Circular-masked avatar in the header's left column.
    AVATAR_DISC = "avatar_disc"
    #: A glyph row in the header, to the right of the avatar column.
    HANDLE_GLYPH_ROW = "handle_glyph_row"
    #: Two or more short text lines — the display-name / handle / timestamp
    #: stack, or the "12:34 PM - 14 Aug 2026" footer.
    TIMESTAMP_ROW = "timestamp_row"
    #: High-contrast blob in the top-right corner against uniform surroundings:
    #: the overflow menu or platform mark.
    CORNER_ICON = "corner_icon"
    #: Portrait-to-square crop typical of a shared post. Weakest cue by far.
    POST_ASPECT_RATIO = "post_aspect_ratio"


#: Cues an ordinary photograph cannot produce by accident. At least one is
#: required; see the module docstring.
UI_SPECIFIC_CUES: frozenset[ScreenshotCue] = frozenset(
    {
        ScreenshotCue.AVATAR_DISC,
        ScreenshotCue.HANDLE_GLYPH_ROW,
        ScreenshotCue.TIMESTAMP_ROW,
    }
)

CUE_WEIGHTS: dict[ScreenshotCue, float] = {
    ScreenshotCue.TONE_CONCENTRATION: 0.25,
    ScreenshotCue.HORIZONTAL_CHROME_BAND: 0.15,
    ScreenshotCue.AVATAR_DISC: 0.25,
    ScreenshotCue.HANDLE_GLYPH_ROW: 0.15,
    ScreenshotCue.TIMESTAMP_ROW: 0.10,
    ScreenshotCue.CORNER_ICON: 0.05,
    ScreenshotCue.POST_ASPECT_RATIO: 0.05,
}


@dataclass(slots=True)
class ScreenshotConfig:
    """Every field is a hypothesis; they move to configs/thresholds.yaml once
    the labelled screenshot/photograph split from real forwards exists (M1)."""

    #: Working grid for tone statistics. Coarse enough that JPEG noise averages
    #: out, fine enough that a chrome band is several rows tall.
    grid_width: int = 64
    max_grid_height: int = 128
    #: Fraction of the image in its two most-populated tone bins (of 16).
    #: Photographs sit near 0.30-0.45; rendered UI clears 0.55 easily.
    tone_concentration: float = 0.55
    #: Within-row spread below which a row counts as flat UI chrome.
    uniform_row_std: float = 4.0
    min_chrome_band_rows: int = 3
    #: A band, not a background. If most rows are flat the subject is a wall or
    #: a sky, and the cue is suppressed rather than fired.
    max_uniform_row_fraction: float = 0.60
    disc_min_score: float = 0.70
    #: Text line occupying at most this fraction of the width counts as short.
    short_line_fraction: float = 0.55
    min_short_lines: int = 2
    aspect_range: tuple[float, float] = (0.45, 1.35)
    score_threshold: float = 0.45
    min_cues: int = 2
    #: Below this the pixel grid cannot carry UI structure at all.
    min_side: int = 64


@dataclass(frozen=True, slots=True)
class ScreenshotAssessment:
    """Typed result. `is_screenshot` is a conclusion, `cues` is the reason."""

    is_screenshot: bool
    score: float
    cues: tuple[ScreenshotCue, ...] = ()
    disc_score: float = 0.0
    tone_concentration: float = 0.0
    short_lines: int = 0

    def has(self, cue: ScreenshotCue) -> bool:
        return cue in self.cues


# --------------------------------------------------------------------------
# Pixel helpers
# --------------------------------------------------------------------------

_ROW_STD_SAMPLES = 64
_DISC_GRID = 16
_DISC_CONTRAST = 25.0
#: Ideal fill of a disc inscribed in its bounding box.
_DISC_FILL = 0.7854


def _crop(img: GrayImage, x0: int, y0: int, w: int, h: int) -> GrayImage | None:
    x0 = max(0, min(x0, img.width - 1))
    y0 = max(0, min(y0, img.height - 1))
    w = min(w, img.width - x0)
    h = min(h, img.height - y0)
    if w < 2 or h < 2:
        return None
    buf = bytearray()
    for y in range(y0, y0 + h):
        start = y * img.width + x0
        buf += img.pixels[start : start + w]
    return GrayImage(w, h, bytes(buf))


def _row_std(img: GrayImage, y: int) -> float:
    step = max(1, img.width // _ROW_STD_SAMPLES)
    base = y * img.width
    values = [img.pixels[base + x] for x in range(0, img.width, step)]
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return (sum((v - mean) ** 2 for v in values) / n) ** 0.5


def _line_span(img: GrayImage, y: int, delta: int = STROKE_DELTA) -> float:
    """Horizontal extent of the stroke edges in a row, as a fraction of width.

    Distinguishes a handle or timestamp (a short line floating in whitespace)
    from body text or photographic detail, both of which run edge to edge.
    """
    step = max(1, img.width // 512)
    base = y * img.width
    px = img.pixels
    first = -1
    last = -1
    prev = px[base]
    for x in range(step, img.width, step):
        cur = px[base + x]
        if abs(cur - prev) >= delta:
            if first < 0:
                first = x
            last = x
        prev = cur
    if first < 0 or last <= first:
        return 0.0
    return (last - first) / img.width


# --------------------------------------------------------------------------
# Cues
# --------------------------------------------------------------------------


def _tone_concentration(cells: list[float]) -> float:
    """Share of the image in its two most-populated tone bins."""
    bins = [0] * 16
    for value in cells:
        bins[min(15, int(value) >> 4)] += 1
    top_two = sorted(bins, reverse=True)[:2]
    return sum(top_two) / len(cells)


def _chrome_band(img: GrayImage, cfg: ScreenshotConfig) -> bool:
    step = max(1, img.height // 128)
    rows = list(range(0, img.height, step))
    flat = [_row_std(img, y) < cfg.uniform_row_std for y in rows]
    if not flat:
        return False
    if sum(flat) / len(flat) > cfg.max_uniform_row_fraction:
        return False  # uniform background, not a band

    edge = max(1, len(rows) // 4)
    run = 0
    for idx, is_flat in enumerate(flat):
        if not is_flat:
            run = 0
            continue
        run += 1
        in_edge_zone = idx < edge or idx >= len(flat) - edge
        if run >= cfg.min_chrome_band_rows and in_edge_zone:
            return True
    return False


def _disc_score(window: GrayImage) -> float:
    """How disc-like is the foreground of this window, in [0, 1].

    Shape only. A learned avatar detector would be more accurate and would also
    be a model shipped to the adversary; the four terms below (fill ratio,
    vertical symmetry, central bulge, horizontal centring) are what separates a
    circular mask from the square crops, icons and photo corners that live in
    the same part of the frame. The bulge term is the load-bearing one: it is
    the only term a filled rectangle fails.
    """
    n = _DISC_GRID
    cells = downsample(window, n, n)

    border = [cells[i] for i in range(n)]
    border += [cells[(n - 1) * n + i] for i in range(n)]
    border += [cells[j * n] for j in range(n)]
    border += [cells[j * n + n - 1] for j in range(n)]
    border.sort()
    background = border[len(border) // 2]

    widths: list[int] = []
    centroids: list[float] = []
    for j in range(n):
        xs = [i for i in range(n) if abs(cells[j * n + i] - background) > _DISC_CONTRAST]
        widths.append(len(xs))
        centroids.append(sum(xs) / len(xs) if xs else (n - 1) / 2)

    total = sum(widths)
    fill = total / (n * n)
    if fill < 0.35 or fill > 0.95:
        return 0.0

    fill_score = max(0.0, 1.0 - abs(fill - _DISC_FILL) / 0.30)

    asymmetry = sum(abs(widths[j] - widths[n - 1 - j]) for j in range(n))
    v_sym = max(0.0, 1.0 - asymmetry / total)

    quarter = n // 4
    central = sum(widths[quarter : n - quarter]) / (n - 2 * quarter)
    outer_rows = widths[:quarter] + widths[n - quarter :]
    outer = sum(outer_rows) / len(outer_rows)
    ratio = central / outer if outer > 0 else 3.0
    bulge = max(0.0, min(1.0, (ratio - 1.0) / 0.8))

    mid = (n - 1) / 2
    drift = sum(abs(c - mid) for c in centroids) / n
    h_sym = max(0.0, 1.0 - drift / (n / 4))

    return 0.30 * fill_score + 0.25 * v_sym + 0.30 * bulge + 0.15 * h_sym


def _best_disc(img: GrayImage, cfg: ScreenshotConfig) -> float:
    """Slide a small window over the header's left column."""
    base = min(img.width, img.height)
    best = 0.0
    for size_frac in (0.10, 0.15, 0.20):
        size = int(base * size_frac)
        if size < 8:
            continue
        for x_frac in (0.02, 0.05, 0.09):
            for y_frac in (0.02, 0.06, 0.11):
                window = _crop(
                    img, int(img.width * x_frac), int(img.height * y_frac), size, size
                )
                if window is None:
                    continue
                best = max(best, _disc_score(window))
    return round(best, 4)


def _text_rows(img: GrayImage, y0: int, y1: int, x0: int, x1: int) -> list[int]:
    step = max(1, (y1 - y0) // 96)
    return [
        y
        for y in range(max(0, y0), min(img.height, y1), step)
        if row_transition_rate(img, y, x0=x0, x1=x1) >= TEXT_ROW_RATE
    ]


def _short_line_count(img: GrayImage, cfg: ScreenshotConfig) -> int:
    """Number of distinct short text lines in the header and footer zones.

    Counts *bands*, not rows: one rendered line of 14pt text covers many pixel
    rows, and counting rows would let a single handle satisfy the cue on its
    own. Two separated short lines is the display-name/handle/timestamp
    signature; one is a caption anywhere.
    """
    zones = [(0, int(img.height * 0.55)), (int(img.height * 0.80), img.height)]
    count = 0
    for y0, y1 in zones:
        step = max(1, (y1 - y0) // 96)
        in_band = False
        band_is_short = False
        for y in range(max(0, y0), min(img.height, y1), step):
            if row_transition_rate(img, y) >= TEXT_ROW_RATE:
                span = _line_span(img, y)
                if not in_band:
                    in_band = True
                    band_is_short = 0.0 < span <= cfg.short_line_fraction
                elif span > cfg.short_line_fraction:
                    band_is_short = False
            else:
                if in_band and band_is_short:
                    count += 1
                in_band = False
                band_is_short = False
        if in_band and band_is_short:
            count += 1
    return count


def _corner_icon(img: GrayImage, cfg: ScreenshotConfig) -> bool:
    right = _crop(
        img,
        int(img.width * 0.85),
        int(img.height * 0.02),
        max(2, int(img.width * 0.13)),
        max(2, int(img.height * 0.10)),
    )
    left = _crop(
        img,
        int(img.width * 0.58),
        int(img.height * 0.02),
        max(2, int(img.width * 0.20)),
        max(2, int(img.height * 0.10)),
    )
    if right is None or left is None:
        return False
    right_cells = downsample(right, 8, 8)
    left_cells = downsample(left, 8, 8)

    def std(values: list[float]) -> float:
        mean = sum(values) / len(values)
        return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5

    return std(right_cells) > 20.0 and std(left_cells) < 6.0


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------


@dataclass(slots=True)
class ScreenshotDetector:
    """Stateless apart from its thresholds; safe to share across requests."""

    config: ScreenshotConfig = field(default_factory=ScreenshotConfig)

    def detect(self, image: GrayImage) -> Signal[ScreenshotAssessment]:
        cfg = self.config
        if image.width < cfg.min_side or image.height < cfg.min_side:
            return Signal.unavailable("image_too_small")

        grid_h = max(8, min(cfg.max_grid_height, round(cfg.grid_width * image.height / image.width)))
        cells = downsample(image, cfg.grid_width, grid_h)

        cues: list[ScreenshotCue] = []

        concentration = _tone_concentration(cells)
        if concentration >= cfg.tone_concentration:
            cues.append(ScreenshotCue.TONE_CONCENTRATION)

        if _chrome_band(image, cfg):
            cues.append(ScreenshotCue.HORIZONTAL_CHROME_BAND)

        disc = _best_disc(image, cfg)
        if disc >= cfg.disc_min_score:
            cues.append(ScreenshotCue.AVATAR_DISC)

        header_rows = _text_rows(
            image, 0, int(image.height * 0.35), int(image.width * 0.30), image.width
        )
        if len(header_rows) >= 2:
            cues.append(ScreenshotCue.HANDLE_GLYPH_ROW)

        short_lines = _short_line_count(image, cfg)
        if short_lines >= cfg.min_short_lines:
            cues.append(ScreenshotCue.TIMESTAMP_ROW)

        if _corner_icon(image, cfg):
            cues.append(ScreenshotCue.CORNER_ICON)

        lo, hi = cfg.aspect_range
        if lo <= image.aspect <= hi:
            cues.append(ScreenshotCue.POST_ASPECT_RATIO)

        score = sum(CUE_WEIGHTS[c] for c in cues)
        substantive = [c for c in cues if c is not ScreenshotCue.POST_ASPECT_RATIO]
        fired = (
            score >= cfg.score_threshold
            and len(substantive) >= cfg.min_cues
            and any(c in UI_SPECIFIC_CUES for c in cues)
        )
        return Signal.present(
            ScreenshotAssessment(
                is_screenshot=fired,
                score=round(score, 4),
                cues=tuple(cues),
                disc_score=disc,
                tone_concentration=round(concentration, 4),
                short_lines=short_lines,
            )
        )


def detect_screenshot(
    image: GrayImage, *, config: ScreenshotConfig | None = None
) -> Signal[ScreenshotAssessment]:
    """Convenience wrapper. Never raises; a heuristic fault degrades."""
    detector = ScreenshotDetector(config or ScreenshotConfig())
    try:
        return detector.detect(image)
    except Exception as exc:
        return Signal.unavailable(f"screenshot_detect_failed:{type(exc).__name__}")


def detect_screenshot_bytes(
    data: bytes, *, config: ScreenshotConfig | None = None
) -> Signal[ScreenshotAssessment]:
    """Decode then detect. Degrades when no decoder is installed."""
    decoded = decode_grayscale(data)
    if decoded.status.value != "present" or decoded.value is None:
        return Signal.unavailable(decoded.reason_code or "no_image_decoder")
    return detect_screenshot(decoded.value, config=config)


def screenshot_frame_flags(signal: Signal[ScreenshotAssessment]) -> frozenset[FrameFlag]:
    """Axis-2 flags implied by an assessment.

    `UNVERIFIED_ATTRIBUTION` is presentation-scoped (see
    `PRESENTATION_SCOPED_FLAGS`): it belongs to *this* image, never to the claim
    inside it, and must not be inherited by a cache entry keyed on the claim.
    A degraded signal yields no flags at all — a detector that could not run is
    not a detector that found nothing.
    """
    result = signal.value
    if signal.degraded or result is None or not result.is_screenshot:
        return frozenset()
    return frozenset({FrameFlag.UNVERIFIED_ATTRIBUTION})
