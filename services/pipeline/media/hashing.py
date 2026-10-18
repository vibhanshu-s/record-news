"""Perceptual hashing and the near-duplicate image index.

Viral forwards are the tipline's dominant traffic shape: the same JPEG reaches
thousands of users, re-encoded, re-cropped and re-compressed at every hop.
Exact content hashes miss all of it, so the cache probe, the "we have seen this
before" lookup and the fact-check index all key on a *perceptual* hash.

**Prior art, stated plainly.** aHash and dHash are Krawetz's ("Looks Like It",
2011/2013); DCT-based pHash is Zauner (2010). Nothing here is novel and nothing
here should be — these are decade-old primitives whose failure modes are
well-characterised, which is precisely why they are on the blocking path
instead of a learned embedding whose failure modes are not.

**What this module adds is refusal.** Two properties matter more than raw
accuracy:

  * *Degenerate inputs must not match.* A flat image — blank, solid-colour, or
    a blown-out crop — yields an all-ones aHash and an all-zeros dHash, so two
    unrelated blank uploads collide at Hamming distance 0. A matcher that
    answers "known image" for every blank upload is not merely imprecise, it
    manufactures an affirmative claim out of an absence of information. A
    fingerprint whose source tile has near-zero variance is therefore marked,
    and the index refuses to answer queries made with one.
  * *A hash match is a retrieval primitive, never evidence.* Published
    collision attacks against NeuralHash, and gradient-crafted preimages
    against pHash/dHash, mean an adversary can force or avoid a match cheaply.
    Matching selects candidates to verify; it may not terminate a verdict.

The two hashes are kept side by side rather than fused into one number because
their errors are differently shaped: aHash summarises the luminance
distribution (robust to blur, fragile to gamma shifts and flat regions), dHash
records local gradient signs (robust to brightness, fragile to heavy
re-compression). Requiring dHash proximity *and* loose aHash agreement removes
most of the false-positive mass that a single-hash threshold admits, at the
cost of recall on images that were both re-toned and re-compressed — a trade
made deliberately, because a false "this is the known 2019 photo" is a worse
outcome for this product than a miss.

No image library is required: the input struct is (width, height, grayscale
bytes). Decoding is the only part that needs Pillow, and it is isolated in
`decode_grayscale`, which degrades to `Signal.unavailable` when Pillow is
absent rather than making the entire media path import-fragile.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from services.pipeline.contracts.types import Signal

# --------------------------------------------------------------------------
# Tunables. Hypotheses, not constants: the match thresholds move once the
# re-encode/crop distance distribution is measured on real forwards (M1).
# --------------------------------------------------------------------------

HASH_SIDE = 8

#: Bounded work per output cell. A 4000x3000 upload puts ~187k source pixels in
#: each cell of an 8x8 tile; averaging all of them costs 12M byte reads in pure
#: Python to move the cell mean in its third decimal. Sampling a bounded grid
#: inside each cell makes hashing O(side^2 * MAX_CELL_SAMPLES^2) irrespective of
#: input size. The price is mild aliasing on high-frequency texture, worth
#: 1-2 bits of distance — comfortably inside the match threshold.
MAX_CELL_SAMPLES = 16

#: Standard deviation of the 8x8 aHash tile, on the 0-255 scale, below which the
#: fingerprint carries no discriminative information. Set from the collapse
#: behaviour rather than from data: at std 0 every bit is determined by the
#: comparison operator, not by the image.
LOW_VARIANCE_STD = 3.0

#: Krawetz reports dHash distances <= 10/64 for "same image, different
#: encoding" and >= 21/64 for unrelated content. We sit at the conservative end
#: of that band because the downstream consumer (a fact-check index hit) is
#: user-visible and asserts identity.
DEFAULT_MAX_DHASH = 10
#: aHash is a confirmation, not a selector: it is loose because gamma and
#: platform re-toning move it much further than they move dHash.
DEFAULT_MAX_AHASH = 18


# --------------------------------------------------------------------------
# Pixel struct
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GrayImage:
    """8-bit grayscale, row-major, no padding.

    Deliberately not an ndarray or a PIL object. Every media heuristic in this
    package consumes this struct, so the heuristics are testable with a
    hand-built bytes literal and the package imports with zero optional
    dependencies present.
    """

    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")
        if len(self.pixels) != self.width * self.height:
            raise ValueError(
                f"pixel buffer is {len(self.pixels)} bytes, "
                f"expected {self.width * self.height}"
            )

    def at(self, x: int, y: int) -> int:
        return self.pixels[y * self.width + x]

    @property
    def aspect(self) -> float:
        """width / height."""
        return self.width / self.height


def downsample(img: GrayImage, out_w: int, out_h: int) -> list[float]:
    """Box-average onto an ``out_w`` x ``out_h`` grid, row-major.

    Each output cell averages a bounded sample grid drawn from its source
    rectangle (see ``MAX_CELL_SAMPLES``) rather than every source pixel, which
    is what keeps hashing cost independent of upload resolution.
    """
    if out_w <= 0 or out_h <= 0:
        raise ValueError("output dimensions must be positive")

    px, w, h = img.pixels, img.width, img.height
    cells: list[float] = []
    for j in range(out_h):
        y0 = (j * h) // out_h
        y1 = max(y0 + 1, ((j + 1) * h) // out_h)
        span_y = y1 - y0
        ny = min(span_y, MAX_CELL_SAMPLES)
        rows = [(y0 + ((2 * b + 1) * span_y) // (2 * ny)) * w for b in range(ny)]
        for i in range(out_w):
            x0 = (i * w) // out_w
            x1 = max(x0 + 1, ((i + 1) * w) // out_w)
            span_x = x1 - x0
            nx = min(span_x, MAX_CELL_SAMPLES)
            cols = [x0 + ((2 * a + 1) * span_x) // (2 * nx) for a in range(nx)]
            total = 0
            for row in rows:
                for x in cols:
                    total += px[row + x]
            cells.append(total / (ny * nx))
    return cells


def _std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return (sum((v - mean) ** 2 for v in values) / n) ** 0.5


# --------------------------------------------------------------------------
# Hashes
# --------------------------------------------------------------------------


def average_hash(img: GrayImage, *, side: int = HASH_SIDE) -> int:
    """aHash: one bit per cell, set when the cell is at or above the tile mean.

    ``>=`` rather than ``>`` is the conventional formulation and is why a flat
    image hashes to all ones. That collapse is not repaired here — it is
    *detected*, by `fingerprint`, and refused at the index. Silently perturbing
    the comparison would hide a genuinely uninformative input behind a
    plausible-looking hash.
    """
    cells = downsample(img, side, side)
    mean = sum(cells) / len(cells)
    bits = 0
    for i, value in enumerate(cells):
        if value >= mean:
            bits |= 1 << i
    return bits


def difference_hash(img: GrayImage, *, side: int = HASH_SIDE) -> int:
    """dHash: one bit per horizontally adjacent pair, set when left > right.

    Encodes gradient *sign*, not magnitude, which is why it survives the global
    brightness and contrast changes that platform re-encoding applies and aHash
    does not.
    """
    cells = downsample(img, side + 1, side)
    bits = 0
    k = 0
    for j in range(side):
        row = j * (side + 1)
        for i in range(side):
            if cells[row + i] > cells[row + i + 1]:
                bits |= 1 << k
            k += 1
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@dataclass(frozen=True, slots=True)
class ImageFingerprint:
    """Both hashes plus the evidence needed to distrust them."""

    ahash: int
    dhash: int
    #: Standard deviation of the aHash tile. Retained because it is the only
    #: thing that separates "matches everything" from "matches this".
    tile_std: float
    side: int = HASH_SIDE

    @property
    def bits(self) -> int:
        return self.side * self.side

    @property
    def degenerate(self) -> bool:
        """True when the source carries too little structure to identify it."""
        return self.tile_std < LOW_VARIANCE_STD

    @property
    def key(self) -> str:
        width = max(1, self.bits // 4)
        return f"{self.ahash:0{width}x}{self.dhash:0{width}x}"


def fingerprint(img: GrayImage, *, side: int = HASH_SIDE) -> ImageFingerprint:
    """Compute both hashes and the degeneracy evidence in one pass."""
    tile = downsample(img, side, side)
    mean = sum(tile) / len(tile)
    ahash = 0
    for i, value in enumerate(tile):
        if value >= mean:
            ahash |= 1 << i
    return ImageFingerprint(
        ahash=ahash,
        dhash=difference_hash(img, side=side),
        tile_std=round(_std(tile), 4),
        side=side,
    )


@dataclass(frozen=True, slots=True)
class FingerprintDistance:
    ahash_distance: int
    dhash_distance: int
    bits: int

    @property
    def similarity(self) -> float:
        """Monotone closeness score in [0, 1]. Explicitly *not* a probability.

        Calibrating this would require a labelled re-encode corpus we do not
        have; presenting an uncalibrated number as a confidence is the failure
        this codebase spends most of its structure avoiding, so it is named for
        what it is and consumed only for ranking.
        """
        return 1.0 - (self.dhash_distance / self.bits)


def distance(a: ImageFingerprint, b: ImageFingerprint) -> FingerprintDistance:
    if a.side != b.side:
        raise ValueError("fingerprints computed at different sides are incomparable")
    return FingerprintDistance(
        ahash_distance=hamming(a.ahash, b.ahash),
        dhash_distance=hamming(a.dhash, b.dhash),
        bits=a.bits,
    )


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class KnownImage:
    """An entry in the index: a fingerprint plus whatever the caller needs back.

    ``label`` is free-form (a fact-check id, an archive URL, a campaign name).
    The index stores it and never interprets it — deciding what a match *means*
    is the caller's job, and keeping that decision out of here is what stops a
    pHash hit from silently becoming a verdict.
    """

    key: str
    fingerprint: ImageFingerprint
    label: str = ""


@dataclass(frozen=True, slots=True)
class ImageMatch:
    entry: KnownImage
    distance: FingerprintDistance

    @property
    def similarity(self) -> float:
        return self.distance.similarity


@dataclass(frozen=True, slots=True)
class IndexQueryResult:
    """Typed result rather than a list, so "refused" is not spelled "empty".

    An empty match list and a refused query are operationally opposite: the
    first says the index has nothing like this, the second says the index
    declined to look. Collapsing them into `[]` is how a degenerate upload ends
    up recorded as "no prior sightings", which is an affirmative claim we did
    not earn.
    """

    matches: tuple[ImageMatch, ...] = ()
    refused_reason: str | None = None

    @property
    def refused(self) -> bool:
        return self.refused_reason is not None

    @property
    def matched(self) -> bool:
        return bool(self.matches)

    @property
    def best(self) -> ImageMatch | None:
        return self.matches[0] if self.matches else None


@dataclass(slots=True)
class MatchPolicy:
    max_dhash: int = DEFAULT_MAX_DHASH
    #: Confirmation bound. A candidate inside ``max_dhash`` but outside this is
    #: dropped: dHash alone accepts too many structurally similar but visually
    #: distinct images (charts, screenshots, documents), which is exactly the
    #: content class this tipline sees most.
    max_ahash: int = DEFAULT_MAX_AHASH
    #: Refuse to *store* uninformative fingerprints too, not just to query with
    #: them: one degenerate entry would match every degenerate query.
    reject_degenerate: bool = True


@dataclass(slots=True)
class KnownImageIndex:
    """In-memory near-duplicate index over perceptual fingerprints.

    Linear scan with 64-bit popcount. At the tipline's M1 index size (known
    fact-checked images, order 1e4-1e5) a full scan is well under a millisecond
    and beats every approximate structure on both simplicity and worst case.
    The upgrade path when this stops being true is banded LSH over dHash
    substrings or a BK-tree — both preserve this class's interface, which is
    why the interface is threshold-based rather than k-NN: "the 5 nearest
    images" is meaningless when nothing in the index is related.
    """

    policy: MatchPolicy = field(default_factory=MatchPolicy)
    _entries: dict[str, KnownImage] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def add(self, key: str, fp: ImageFingerprint, *, label: str = "") -> KnownImage | None:
        """Insert or replace. Returns None when the fingerprint is refused."""
        if self.policy.reject_degenerate and fp.degenerate:
            return None
        entry = KnownImage(key=key, fingerprint=fp, label=label)
        self._entries[key] = entry
        return entry

    def remove(self, key: str) -> bool:
        return self._entries.pop(key, None) is not None

    def query(
        self,
        fp: ImageFingerprint,
        *,
        max_dhash: int | None = None,
        max_ahash: int | None = None,
    ) -> IndexQueryResult:
        """All entries within the threshold, nearest first.

        Returns a *refusal* — not an empty result — for a fingerprint that
        cannot identify anything, because the caller's next line is almost
        always "no prior sighting of this image", and that sentence must not be
        derivable from an upload that contains no information.
        """
        if fp.degenerate:
            return IndexQueryResult(refused_reason="degenerate_fingerprint")

        d_max = self.policy.max_dhash if max_dhash is None else max_dhash
        a_max = self.policy.max_ahash if max_ahash is None else max_ahash

        found: list[ImageMatch] = []
        for entry in self._entries.values():
            if entry.fingerprint.side != fp.side:
                continue
            d = distance(fp, entry.fingerprint)
            if d.dhash_distance <= d_max and d.ahash_distance <= a_max:
                found.append(ImageMatch(entry=entry, distance=d))

        found.sort(key=lambda m: (m.distance.dhash_distance, m.distance.ahash_distance, m.entry.key))
        return IndexQueryResult(matches=tuple(found))


# --------------------------------------------------------------------------
# Optional decoding
# --------------------------------------------------------------------------

#: Cap on the longest side after decode. Hashing is resolution-independent, so
#: nothing downstream benefits from full resolution, and the cap bounds the
#: memory a hostile upload can force us to materialise.
DECODE_MAX_SIDE = 1024


def decode_grayscale(data: bytes, *, max_side: int = DECODE_MAX_SIDE) -> Signal[GrayImage]:
    """Decode arbitrary image bytes to `GrayImage`, if a decoder is installed.

    Pillow is an optional dependency and is imported here, at call time, so the
    media package imports cleanly on a machine that has none of it. Every
    failure — missing library, malformed file, decompression bomb — returns
    `Signal.unavailable`. A decoder failure must never surface as "this image
    has no text" or "this image is not a screenshot"; those are affirmative
    findings and this function is not entitled to produce them.

    Caller contract: the ingest safety gate (`services.ingest.safety`) runs
    *before* this. Decoding is the first point at which we materialise attacker
    -controlled pixels, and it is not a safety boundary.
    """
    try:
        from PIL import Image
    except Exception as exc:  # ImportError, or a broken install
        return Signal.unavailable(f"no_image_decoder:{type(exc).__name__}")

    try:
        import io

        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("L")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side))
            width, height = im.size
            if width <= 0 or height <= 0:
                return Signal.unavailable("decode_failed:empty_image")
            return Signal.present(GrayImage(width, height, im.tobytes()))
    except Exception as exc:
        return Signal.unavailable(f"decode_failed:{type(exc).__name__}")
