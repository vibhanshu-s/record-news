"""OCR and — more importantly — text *presence* detection.

Images are ~45% of expected tipline traffic, and a claim typed into a screenshot
is the cheapest evasion available to an adversary: zero cost, no skill, and it
routes around claim extraction, the check-worthiness gate, retrieval and
aggregation in one move. If the image path can answer "no claims found" without
first establishing whether there was any *text* to find, then 100% of the
pipeline is bypassable by pasting a sentence into an image editor.

So the ordering in `docs/02-architecture-v2.md` §4 is load-bearing: text
presence is detected before the check-worthiness gate, not after OCR. The two
questions are genuinely different, and only one of them needs a model:

  * "Does this image contain text?" — cheap, pure-Python, always answerable.
  * "What does the text say?" — needs a backend that may be absent, slow, or
    wrong.

When presence fires and extraction fails, the correct output is a *degraded*
analysis, never an empty one. `TextPathResult.silent_bypass_risk` names that
state so the caller cannot reach "nothing to check" by accident; it is the
whole reason this module returns a composite rather than a string.

**Backends.** `OCREngine` is the orchestrator's Protocol
(`extract_text(bytes) -> Signal[str]`). `NullOCR` is the honest default — no
backend installed, so `Signal.unavailable`, never `Signal.present("")`.
`LazyOCR` wraps an optional engine (rapidocr-onnxruntime under the ``ocr``
extra) behind a call-time import and converts every failure into a degraded
signal. `StaticOCR` exists so the rest of the pipeline can be tested without
any of it.

**Why absent-informative matters here.** An OCR engine that ran and found no
text is *evidence* the image carries none (`ABSENT_INFORMATIVE`). An OCR engine
that is not installed is not evidence of anything (`ABSENT_UNINFORMATIVE`).
Collapsing these is how a missing model turns into "this photo has no caption",
and from there into a verdict about a claim nobody read.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from services.pipeline.contracts.types import Signal
from services.pipeline.media.hashing import GrayImage, decode_grayscale

# --------------------------------------------------------------------------
# Tunables for the presence detector. Chosen to be *specific* rather than
# sensitive: a false "there is text here" turns every textured photograph into
# a degraded analysis, which trains users to ignore the degradation notice.
# --------------------------------------------------------------------------

#: Intensity step that counts as a stroke edge. Below ~24 the detector starts
#: firing on JPEG ringing and on foliage; above ~48 it misses grey-on-white UI
#: text, which is most of what social platforms render.
STROKE_DELTA = 32
#: Fraction of horizontally adjacent samples that must be stroke edges before a
#: row is "text-like". A single object edge in a photograph contributes ~0.4%;
#: a line of glyphs contributes 5-20%.
TEXT_ROW_RATE = 0.05
#: Rows this quiet are inter-line gaps or background. Their existence is what
#: separates text from uniform texture.
QUIET_ROW_RATE = 0.015
#: Text needs whitespace around it. Noise, foliage and fabric are text-like on
#: nearly every row; genuine text is not.
MAX_TEXT_ROW_FRACTION = 0.85
MIN_QUIET_ROW_FRACTION = 0.15
MIN_TEXT_ROWS = 3
#: Row/column sampling caps. Bounds the detector at ~80k byte reads regardless
#: of upload size, keeping it inside the T1 budget.
MAX_SAMPLED_ROWS = 160
MAX_SAMPLED_COLS = 512
#: Below this, the pixel grid is too coarse for stroke structure to survive.
MIN_ANALYSABLE_SIDE = 32


# --------------------------------------------------------------------------
# Row structure primitives (shared with the screenshot detector)
# --------------------------------------------------------------------------


def row_transition_rate(
    img: GrayImage,
    y: int,
    *,
    x0: int = 0,
    x1: int | None = None,
    delta: int = STROKE_DELTA,
) -> float:
    """Fraction of adjacent sampled pixels in row ``y`` separated by a hard edge.

    Text is characterised by many short, high-contrast horizontal transitions;
    photographic content by few. This is a stroke-density estimate, not an
    edge detector — it deliberately measures *how often* intensity flips rather
    than how strongly, because glyph contrast varies far more than glyph
    frequency across platforms and themes.
    """
    right = img.width if x1 is None else min(x1, img.width)
    left = max(0, x0)
    span = right - left
    if span < 2:
        return 0.0

    step = max(1, span // MAX_SAMPLED_COLS)
    base = y * img.width
    px = img.pixels
    prev = px[base + left]
    transitions = 0
    pairs = 0
    for x in range(left + step, right, step):
        cur = px[base + x]
        if abs(cur - prev) >= delta:
            transitions += 1
        prev = cur
        pairs += 1
    return transitions / pairs if pairs else 0.0


def band_transition_rates(
    img: GrayImage,
    *,
    y0: int = 0,
    y1: int | None = None,
    x0: int = 0,
    x1: int | None = None,
    max_rows: int = MAX_SAMPLED_ROWS,
) -> list[float]:
    """Stroke-density profile down a rectangle, one entry per sampled row."""
    bottom = img.height if y1 is None else min(y1, img.height)
    top = max(0, y0)
    span = bottom - top
    if span <= 0:
        return []
    step = max(1, span // max_rows)
    return [row_transition_rate(img, y, x0=x0, x1=x1) for y in range(top, bottom, step)]


# --------------------------------------------------------------------------
# Presence detection
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextPresence:
    """Measurement, both directions. Not a boolean — the caller needs the shape.

    ``bands`` (runs of text-like rows bounded by quiet rows) distinguishes a
    caption from a texture: three separated bands is a paragraph, one row in
    forty is an artefact.
    """

    present: bool
    score: float
    text_rows: int
    quiet_rows: int
    sampled_rows: int
    bands: int

    @property
    def text_row_fraction(self) -> float:
        return self.text_rows / self.sampled_rows if self.sampled_rows else 0.0


class TextPresenceDetector(Protocol):
    """Cheap pre-gate. Must be answerable with no model and no network."""

    def has_text_regions(self, image: GrayImage) -> Signal[TextPresence]: ...


class StrokeDensityTextPresence:
    """Default detector: horizontal stroke density banded by quiet rows.

    Not a text detector in the CV sense (no EAST, no CRAFT, no connected
    components) and not trying to be. Its output gates *spending*, and its
    error budget is asymmetric: missing text means the image path silently
    reports "no claim", while a false positive costs one degradation notice.
    Hence the band structure requirement, which is what keeps foliage, crowds
    and fabric out — those are text-like on nearly every row, and text is not.
    """

    def has_text_regions(self, image: GrayImage) -> Signal[TextPresence]:
        if image.width < MIN_ANALYSABLE_SIDE or image.height < MIN_ANALYSABLE_SIDE:
            return Signal.unavailable("image_too_small")

        rates = band_transition_rates(image)
        if len(rates) < MIN_TEXT_ROWS:
            return Signal.unavailable("too_few_rows")

        text_rows = sum(1 for r in rates if r >= TEXT_ROW_RATE)
        quiet_rows = sum(1 for r in rates if r <= QUIET_ROW_RATE)
        n = len(rates)

        bands = 0
        in_band = False
        for r in rates:
            if r >= TEXT_ROW_RATE:
                if not in_band:
                    bands += 1
                    in_band = True
            elif r <= QUIET_ROW_RATE:
                in_band = False

        present = (
            text_rows >= MIN_TEXT_ROWS
            and bands >= 1
            and text_rows / n <= MAX_TEXT_ROW_FRACTION
            and quiet_rows / n >= MIN_QUIET_ROW_FRACTION
        )
        # Score is reported for triage and threshold tuning, not consumed as a
        # probability. Band count dominates because it is the discriminative
        # term; row count alone is satisfied by any textured photograph.
        score = min(1.0, 0.25 * bands + 0.5 * min(1.0, text_rows / (0.25 * n + 1e-9)))
        return Signal.present(
            TextPresence(
                present=present,
                score=round(score if present else min(score, 0.49), 4),
                text_rows=text_rows,
                quiet_rows=quiet_rows,
                sampled_rows=n,
                bands=bands,
            )
        )


# --------------------------------------------------------------------------
# OCR engines
# --------------------------------------------------------------------------


class OCREngine(Protocol):
    """Structurally identical to `orchestrator.OCREngine`, by construction."""

    def extract_text(self, image: bytes) -> Signal[str]: ...


class NullOCR:
    """The default. No backend, so no claim about what the image says.

    Returns ABSENT_UNINFORMATIVE rather than an empty string, which is the
    difference between "we did not read this" and "there was nothing to read".
    """

    name = "null"

    def extract_text(self, image: bytes) -> Signal[str]:
        return Signal.unavailable("no_ocr_backend")


class StaticOCR:
    """Fixed responses for tests and for replaying captured OCR output.

    Empty text returns ABSENT_INFORMATIVE: a real engine that ran and found
    nothing is genuine evidence of an image without text, and the type system
    is the only place that distinction survives.
    """

    name = "static"

    def __init__(self, text: str = "", *, by_content: dict[bytes, str] | None = None) -> None:
        self._text = text
        self._by_content = by_content or {}

    def extract_text(self, image: bytes) -> Signal[str]:
        text = self._by_content.get(image, self._text)
        if not text.strip():
            return Signal.absent_informative("no_text_found")
        return Signal.present(text)


def _default_backend_factory() -> OCREngine:
    """Adapter for the optional ``ocr`` extra (rapidocr-onnxruntime).

    Imported at call time and never at module import, so nothing in this package
    depends on onnxruntime being installed. rapidocr ships its models inside the
    wheel; there is no download step and no network call, which is why it is the
    default rather than a hosted OCR API — a tipline that must reach a vendor to
    read a screenshot has an availability floor set by that vendor.
    """
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()

    class _RapidOCRAdapter:
        name = "rapidocr"

        def extract_text(self, image: bytes) -> Signal[str]:
            result, _ = engine(image)
            if not result:
                return Signal.absent_informative("no_text_found")
            return Signal.present("\n".join(line[1] for line in result))

    return _RapidOCRAdapter()


class LazyOCR:
    """Wraps an optional backend; degrades instead of raising, always.

    Two failure classes are treated differently on purpose:

    * **Resolution failure** (library missing, model file corrupt) is sticky.
      It cannot repair itself inside a process, and retrying the import on every
      image adds a filesystem walk to the hot path for a guaranteed failure.
    * **Call failure** (timeout, OOM on one pathological image) is not sticky.
      One bad upload must not disable OCR for every later user.

    The response is also coerced: third-party OCR adapters routinely return a
    bare string. Accepting that and wrapping it is cheaper than a broken
    integration, but a response that is neither `Signal` nor `str` is a
    degraded signal rather than a crash — a malformed backend must not be able
    to inject an arbitrary object into the pipeline's type vocabulary.
    """

    name = "lazy"

    def __init__(
        self,
        factory: Callable[[], OCREngine] | None = None,
        *,
        name: str = "lazy",
    ) -> None:
        self._factory = factory or _default_backend_factory
        self._engine: OCREngine | None = None
        self._resolution_failure: str | None = None
        self.name = name

    @property
    def resolved(self) -> bool:
        return self._engine is not None

    @property
    def resolution_failure(self) -> str | None:
        return self._resolution_failure

    def _resolve(self) -> OCREngine | None:
        if self._engine is not None:
            return self._engine
        if self._resolution_failure is not None:
            return None
        try:
            self._engine = self._factory()
        except Exception as exc:
            self._resolution_failure = f"no_ocr_backend:{type(exc).__name__}"
            return None
        return self._engine

    def extract_text(self, image: bytes) -> Signal[str]:
        engine = self._resolve()
        if engine is None:
            return Signal.unavailable(self._resolution_failure or "no_ocr_backend")
        try:
            result = engine.extract_text(image)
        except Exception as exc:
            return Signal.unavailable(f"ocr_failed:{type(exc).__name__}")
        return _coerce(result)


def _coerce(result: object) -> Signal[str]:
    if isinstance(result, Signal):
        return result
    if isinstance(result, str):
        if not result.strip():
            return Signal.absent_informative("no_text_found")
        return Signal.present(result)
    return Signal.unavailable("ocr_failed:bad_backend_response")


# --------------------------------------------------------------------------
# The composite the caller actually needs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextPathResult:
    """Extraction and presence together, because neither is safe alone."""

    text: Signal[str]
    presence: Signal[TextPresence]

    @property
    def extracted(self) -> str:
        if self.text.status.value != "present":
            return ""
        return self.text.value or ""

    @property
    def has_text_regions(self) -> bool:
        p = self.presence.value
        return bool(p and p.present)

    @property
    def silent_bypass_risk(self) -> bool:
        """Text is visibly there and we could not read it.

        The single condition under which "no check-worthy claim" is *forbidden*
        as an output. The caller must record a degradation and tell the user we
        could not read the image, because the alternative — a clean "nothing to
        check" — is the exact result the screenshot evasion is buying.
        """
        return self.has_text_regions and not self.extracted.strip()

    @property
    def degradation_reason(self) -> str | None:
        if not self.silent_bypass_risk:
            return None
        return self.text.reason_code or "text_present_not_extracted"


def read_image_text(
    image: bytes,
    *,
    ocr: OCREngine | None = None,
    detector: TextPresenceDetector | None = None,
    gray: GrayImage | None = None,
) -> TextPathResult:
    """Run presence detection and extraction, and never raise.

    ``gray`` is injectable so callers that already decoded (the screenshot
    detector needs the same pixels) do not decode twice, and so tests run with
    no image library present at all.
    """
    engine = ocr or NullOCR()
    try:
        text = engine.extract_text(image)
    except Exception as exc:
        text = Signal.unavailable(f"ocr_failed:{type(exc).__name__}")
    text = _coerce(text)

    if gray is None:
        decoded = decode_grayscale(image)
        if decoded.status.value != "present" or decoded.value is None:
            return TextPathResult(
                text=text,
                presence=Signal.unavailable(decoded.reason_code or "no_image_decoder"),
            )
        gray = decoded.value

    det = detector or StrokeDensityTextPresence()
    try:
        presence = det.has_text_regions(gray)
    except Exception as exc:
        presence = Signal.unavailable(f"presence_failed:{type(exc).__name__}")
    return TextPathResult(text=text, presence=presence)
