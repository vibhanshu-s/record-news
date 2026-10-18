"""One record shape for four incompatible fact-verification datasets.

AVeriTeC, VERITE, FEVER and HiFACTMix disagree about nearly everything: label
vocabulary, whether evidence is text or a pointer, whether a claim carries a
date at all, and what language it is in. Normalising them is not tidying. Every
field on ``VerificationExample`` is here because a *specific* leakage channel
from the review (docs/01-evaluator-loop-v1.md 5.6) needs it at split time, and
a field dropped at load time is a leak that cannot be detected afterwards:

  * ``published_at`` -- the temporal split. FEVER and VERITE carry no claim
    date, so they cannot be split temporally at all. The loaders leave it None
    rather than substituting a file mtime or an annotation date, and the split
    reports the resulting drop instead of quietly filing undated items on the
    training side.
  * ``source_domain`` and evidence domains -- domain holdout, and the
    syndication detection that shows why a domain holdout is not a content
    holdout.
  * claim text plus ``entities`` -- claim-cluster detection, the leak a date
    split does not fix, because the same claim recurring across the boundary is
    a duplicate no matter when it was posted.
  * ``fact_check_url`` and ``justification`` -- the fact-check-suppressed
    condition. The fact-checker's own article and rationale ship *inside* the
    AVeriTeC record. Blocking fact-check domains in retrieval while leaving
    these attached to the example hands the label back through the front door.

**Gold NEI is not abstention.** AVeriTeC scores "Not Enough Evidence" as a
class the model must predict. ``contracts.PREDICTABLE_STATUSES`` deliberately
excludes ``INSUFFICIENT_EVIDENCE`` because in the *product* that status is
emitted by the abstention policy, not by a classifier. Both are correct, and
they are different things wearing the same word. So the record carries a
``GoldLabel`` -- whose ``NOT_ENOUGH_EVIDENCE`` member is a first-class
prediction target -- alongside the ``EpistemicStatus`` it maps onto. Scoring
code compares predictions against ``GoldLabel`` and carries system abstention as
a separate coverage decision. Collapsing the two makes accuracy and coverage
incomparable, which is what made the v1 acceptance thresholds unfalsifiable.

**Nothing here downloads anything.** A loader that fetches on demand makes the
frozen-snapshot discipline impossible and silently re-datasets the benchmark
between runs; two people then report different numbers for the same commit.
Missing files raise ``DatasetNotFoundError`` naming the exact path and how to
obtain it. ``synthetic_corpus`` exists so tests and CI exercise the real record
and the real split logic with no data present and no network.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from services.pipeline.contracts.types import EpistemicStatus, FrameFlag

# --------------------------------------------------------------------------
# Errors. Distinguished because they call for different actions: a missing file
# is fixed by fetching a snapshot, an unmapped label means the release changed
# its vocabulary and the mapping table is now wrong.
# --------------------------------------------------------------------------


class DatasetError(Exception):
    """Base for every fault raised by this module."""


class DatasetNotFoundError(DatasetError, FileNotFoundError):
    def __init__(self, dataset: str, path: Path) -> None:
        source = DATASET_SOURCES.get(dataset, "")
        super().__init__(
            f"{dataset}: no file at {path}\n"
            f"  expected: a file named {path.name!r} inside {path.parent}\n"
            f"  obtain:   {source}\n"
            "  note:     loaders never download. Place the frozen snapshot on "
            "disk and pass its path, so the benchmark is reproducible from the "
            "commit alone."
        )
        self.dataset = dataset
        self.path = path


class DatasetFormatError(DatasetError):
    """The file exists but does not have the shape this loader was written for."""


class UnknownLabelError(DatasetError):
    def __init__(self, dataset: str, value: str, known: Iterable[str]) -> None:
        super().__init__(
            f"{dataset}: label {value!r} is not in the mapping table. "
            f"Known labels: {sorted(known)}. "
            "Unmapped labels are an error rather than a skipped row: silently "
            "dropping them shrinks the evaluation set in a label-correlated "
            "way, which is invisible in every downstream metric."
        )


#: Acquisition notes, as text. Printed in the not-found error so the fix is in
#: the message rather than in someone's memory.
DATASET_SOURCES: dict[str, str] = {
    "averitec": (
        "AVeriTeC (Schlichtkrull et al., NeurIPS D&B 2023) -- official release "
        "train.json / dev.json / test.json"
    ),
    "verite": (
        "VERITE (Papadopoulos et al. 2023) -- VERITE.csv or the JSON export, "
        "plus the image directory referenced by image_path"
    ),
    "fever": "FEVER 1.0 (Thorne et al., NAACL 2018) -- train.jsonl / shared_task_dev.jsonl",
    "hifactmix": (
        "HiFACTMix -- code-mixed Hinglish political claim verification; JSON or "
        "JSONL export from the authors' release"
    ),
}


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------


class GoldLabel(str, Enum):
    """Dataset-agnostic gold classes -- all of them prediction targets.

    ``MISCAPTIONED`` and ``OUT_OF_CONTEXT`` are kept apart even though both map
    to ``REFUTED``, because separating them is the entire point of VERITE:
    collapsing them makes a system that never distinguishes recontextualised
    media from altered captions look identical to one that does.
    """

    SUPPORTED = "supported"
    REFUTED = "refuted"
    MIXED = "mixed"
    NOT_ENOUGH_EVIDENCE = "not_enough_evidence"
    MISCAPTIONED = "miscaptioned"
    OUT_OF_CONTEXT = "out_of_context"

    @property
    def status(self) -> EpistemicStatus:
        """The Axis-1 epistemic status this gold class asserts."""
        return _GOLD_STATUS[self]

    @property
    def frame_flags(self) -> frozenset[FrameFlag]:
        """Axis-2 content the label carries. Empty for text-only datasets."""
        return _GOLD_FLAGS.get(self, frozenset())

    @property
    def is_gold_nei(self) -> bool:
        """True for the class the model must predict, never for an abstention."""
        return self is GoldLabel.NOT_ENOUGH_EVIDENCE


_GOLD_STATUS: dict[GoldLabel, EpistemicStatus] = {
    GoldLabel.SUPPORTED: EpistemicStatus.SUPPORTED,
    GoldLabel.REFUTED: EpistemicStatus.REFUTED,
    GoldLabel.MIXED: EpistemicStatus.MIXED,
    # The record is genuinely silent -- which is what INSUFFICIENT_EVIDENCE
    # means on Axis 1. That it is *also* what the abstention policy emits is
    # exactly the collision GoldLabel exists to keep visible.
    GoldLabel.NOT_ENOUGH_EVIDENCE: EpistemicStatus.INSUFFICIENT_EVIDENCE,
    GoldLabel.MISCAPTIONED: EpistemicStatus.REFUTED,
    GoldLabel.OUT_OF_CONTEXT: EpistemicStatus.REFUTED,
}

_GOLD_FLAGS: dict[GoldLabel, frozenset[FrameFlag]] = {
    GoldLabel.MISCAPTIONED: frozenset({FrameFlag.MISLEADING_FRAME}),
    GoldLabel.OUT_OF_CONTEXT: frozenset({FrameFlag.OUT_OF_CONTEXT_MEDIA}),
}

#: Every gold class is a prediction target, including NEI. Deliberately *not*
#: ``contracts.PREDICTABLE_STATUSES``, which excludes INSUFFICIENT_EVIDENCE
#: because there it denotes a system decision. Importing that frozenset here
#: would silently make gold-NEI unscoreable and inflate reported accuracy on
#: every dataset that ships it as a class.
PREDICTABLE_GOLD_LABELS: frozenset[GoldLabel] = frozenset(GoldLabel)

AVERITEC_LABELS: dict[str, GoldLabel] = {
    "Supported": GoldLabel.SUPPORTED,
    "Refuted": GoldLabel.REFUTED,
    "Not Enough Evidence": GoldLabel.NOT_ENOUGH_EVIDENCE,
    "Conflicting Evidence/Cherrypicking": GoldLabel.MIXED,
}

FEVER_LABELS: dict[str, GoldLabel] = {
    "SUPPORTS": GoldLabel.SUPPORTED,
    "REFUTES": GoldLabel.REFUTED,
    "NOT ENOUGH INFO": GoldLabel.NOT_ENOUGH_EVIDENCE,
}

VERITE_LABELS: dict[str, GoldLabel] = {
    "true": GoldLabel.SUPPORTED,
    "miscaptioned": GoldLabel.MISCAPTIONED,
    "out-of-context": GoldLabel.OUT_OF_CONTEXT,
}

#: HiFACTMix is the smallest and least standardised of the four; the surface
#: forms below are the variants seen in the release plus their obvious
#: spellings. An unrecognised value raises rather than falling back to REFUTED:
#: guessing here would bias the one code-mixed slice the project exists to
#: serve, in the direction that flatters it.
HIFACTMIX_LABELS: dict[str, GoldLabel] = {
    "true": GoldLabel.SUPPORTED,
    "false": GoldLabel.REFUTED,
    "half-true": GoldLabel.MIXED,
    "partly-true": GoldLabel.MIXED,
    "not enough info": GoldLabel.NOT_ENOUGH_EVIDENCE,
}

LABEL_MAPS: dict[str, dict[str, GoldLabel]] = {
    "averitec": AVERITEC_LABELS,
    "fever": FEVER_LABELS,
    "verite": VERITE_LABELS,
    "hifactmix": HIFACTMIX_LABELS,
}


def _normalise_label(value: str) -> str:
    return re.sub(r"[\s_/-]+", " ", value.strip().lower())


def _invert(dataset: str, forward: Mapping[str, GoldLabel]) -> dict[GoldLabel, str]:
    """Build the reverse map, refusing to build a lossy one.

    Reversibility is checked structurally at import rather than asserted in a
    docstring: a non-injective mapping means a reported confusion matrix cannot
    be translated back into the dataset's own vocabulary, and the mismatch
    surfaces only when someone tries to compare against a published number.
    """
    out: dict[GoldLabel, str] = {}
    for native, gold in forward.items():
        if gold in out:
            raise ValueError(
                f"{dataset}: {out[gold]!r} and {native!r} both map to {gold.value}; "
                "the label mapping must be reversible"
            )
        out[gold] = native
    return out


_INVERSE_MAPS: dict[str, dict[GoldLabel, str]] = {
    name: _invert(name, m) for name, m in LABEL_MAPS.items()
}
_NORMALISED_MAPS: dict[str, dict[str, GoldLabel]] = {
    name: {_normalise_label(k): v for k, v in m.items()} for name, m in LABEL_MAPS.items()
}


def to_gold(dataset: str, native: str) -> GoldLabel:
    """Native label string -> gold class. Case- and separator-insensitive."""
    table = _NORMALISED_MAPS.get(dataset)
    if table is None:
        raise UnknownLabelError(dataset, native, ())
    gold = table.get(_normalise_label(native))
    if gold is None:
        raise UnknownLabelError(dataset, native, LABEL_MAPS[dataset])
    return gold


def to_native(dataset: str, label: GoldLabel) -> str:
    """Gold class -> the dataset's own spelling. Inverse of ``to_gold``."""
    table = _INVERSE_MAPS.get(dataset)
    if table is None or label not in table:
        raise UnknownLabelError(dataset, label.value, LABEL_MAPS.get(dataset, {}))
    return table[label]


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------

#: Mirrors the pipeline's lexical entity regex on purpose, and is deliberately
#: a separate copy. Splits are frozen artefacts; if a change to the production
#: check-worthiness extractor silently redrew cluster boundaries, two runs of
#: the same commit against the same snapshot would disagree about which items
#: are in the test set.
_ENTITY_RE = re.compile(r"\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*\b|[ऀ-ॿ]{3,}")
_ENTITY_STOPWORDS = frozenset(
    {"the", "a", "an", "this", "that", "it", "in", "on", "at", "of", "and", "but", "if", "i"}
)


def extract_entities(text: str) -> tuple[str, ...]:
    """Capitalised runs and Devanagari runs, order-preserving and deduplicated."""
    return tuple(
        dict.fromkeys(
            e.strip() for e in _ENTITY_RE.findall(text) if e.strip().lower() not in _ENTITY_STOPWORDS
        )
    )


def domain_of(url: str) -> str:
    """Registrable-ish host, lowercased, ``www.`` stripped. Empty when absent."""
    if not url:
        return ""
    parsed = urlparse(url if "//" in url else f"//{url}")
    host = (parsed.netloc or parsed.path.split("/")[0]).lower().strip()
    host = host.split("@")[-1].split(":")[0]
    return host[4:] if host.startswith("www.") else host


@dataclass(frozen=True, slots=True)
class ExampleEvidence:
    """One piece of gold or provided evidence.

    ``is_pointer`` marks evidence that is a *reference* rather than text --
    FEVER ships Wikipedia page and sentence indices, not passages. Downstream
    content-similarity work must not treat a pointer as content: doing so
    reports a syndication rate of zero on FEVER, which reads as "no leakage"
    when it means "not measured".
    """

    url: str = ""
    domain: str = ""
    text: str = ""
    question: str = ""
    is_pointer: bool = False


@dataclass(frozen=True, slots=True)
class VerificationExample:
    """The unit every loader produces and every split consumes."""

    id: str
    claim: str
    label: GoldLabel
    dataset: str
    #: The exact string on disk. Kept so a reported confusion matrix can be
    #: rendered in the dataset's own vocabulary without trusting that the
    #: mapping table has not changed since the run.
    native_label: str = ""
    #: Published split name, retained for the "official split, for comparability
    #: only" row. Never used to decide our own splits.
    split_hint: str = ""
    published_at: datetime | None = None
    source_domain: str = ""
    source_url: str = ""
    language: str = "en"
    evidence: tuple[ExampleEvidence, ...] = ()
    entities: tuple[str, ...] = ()
    frame_flags: frozenset[FrameFlag] = frozenset()
    fact_check_url: str = ""
    justification: str = ""
    media_path: str = ""

    @property
    def status(self) -> EpistemicStatus:
        return self.label.status

    @property
    def is_gold_nei(self) -> bool:
        return self.label.is_gold_nei

    @property
    def has_date(self) -> bool:
        return self.published_at is not None

    @property
    def evidence_domains(self) -> frozenset[str]:
        return frozenset(e.domain for e in self.evidence if e.domain)

    @property
    def evidence_urls(self) -> frozenset[str]:
        return frozenset(e.url for e in self.evidence if e.url)


# --------------------------------------------------------------------------
# File reading
# --------------------------------------------------------------------------

#: Values that mean "this record has no date", as distinct from a date this
#: loader failed to parse. The distinction matters: the first is a property of
#: the data and is reported as a drop, the second means the release changed its
#: date format and every temporal split since is silently wrong.
_UNDATED_SENTINELS = frozenset({"", "none", "unknown", "n/a", "na", "null", "-"})

#: AVeriTeC publishes ``claim_date`` as dd-mm-yyyy. Pinning the format rather
#: than sniffing it is load-bearing: a sniffer transposes day and month for the
#: ~39% of dates whose day is also a valid month, and does so silently, and a
#: temporal split built on transposed dates leaks in both directions at once.
_AVERITEC_DATE_FORMATS: tuple[str, ...] = ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d")
_ISO_DATE_FORMATS: tuple[str, ...] = ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y")


def _parse_date(raw: Any, formats: Sequence[str], *, dataset: str, field: str) -> datetime | None:
    if raw is None:
        return None
    value = str(raw).strip()
    if value.lower() in _UNDATED_SENTINELS:
        return None
    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise DatasetFormatError(
            f"{dataset}: cannot parse {field}={value!r} with any of {list(formats)}. "
            "This is treated as an error, not a missing date: a changed date "
            "format silently invalidates every temporal split."
        ) from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _read_records(path: Path, dataset: str, *, split: str = "") -> list[dict[str, Any]]:
    if not path.exists():
        raise DatasetNotFoundError(dataset, path)

    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")

    if suffix in {".jsonl", ".ndjson"}:
        records: list[dict[str, Any]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetFormatError(f"{dataset}: {path}:{lineno} is not valid JSON") from exc
        return records

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        return list(csv.DictReader(text.splitlines(), delimiter=delimiter))

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetFormatError(f"{dataset}: {path} is not valid JSON") from exc

    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if split and isinstance(obj.get(split), list):
            return obj[split]
        lists = [v for v in obj.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
        raise DatasetFormatError(
            f"{dataset}: {path} is a mapping with keys {sorted(obj)}; "
            f"pass split=<key> to choose one"
        )
    raise DatasetFormatError(f"{dataset}: {path} holds {type(obj).__name__}, expected a list")


def _first(record: Mapping[str, Any], *keys: str, default: str = "") -> str:
    """First non-empty value among aliased field names.

    Field aliasing is the tolerance point for releases whose column names drift
    between versions. It is deliberately confined to *text* fields -- labels and
    dates go through explicit tables, because a wrong guess there is a silent
    correctness bug rather than a missing string.
    """
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return default


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------


def load_averitec(path: str | Path, *, split: str = "") -> list[VerificationExample]:
    """AVeriTeC train/dev/test JSON.

    Carries ``fact_checking_article`` and ``justification`` onto the record
    rather than discarding them, precisely so the fact-check-suppressed
    condition can strip them. Left implicit, they are a label channel that no
    retrieval-side blocklist can reach.
    """
    p = Path(path)
    records = _read_records(p, "averitec", split=split)
    out: list[VerificationExample] = []
    for i, rec in enumerate(records):
        claim = _first(rec, "claim")
        native = _first(rec, "label")
        url = _first(rec, "original_claim_url", "claim_url")
        speaker = _first(rec, "speaker")
        out.append(
            VerificationExample(
                id=_first(rec, "claim_id", "id", default=f"averitec-{i}"),
                claim=claim,
                label=to_gold("averitec", native),
                dataset="averitec",
                native_label=native,
                split_hint=split or p.stem,
                published_at=_parse_date(
                    rec.get("claim_date"),
                    _AVERITEC_DATE_FORMATS,
                    dataset="averitec",
                    field="claim_date",
                ),
                source_domain=domain_of(url),
                source_url=url,
                language="en",
                evidence=tuple(_averitec_evidence(rec)),
                entities=extract_entities(f"{speaker} {claim}".strip()),
                fact_check_url=_first(rec, "fact_checking_article"),
                justification=_first(rec, "justification"),
            )
        )
    return out


def _averitec_evidence(rec: Mapping[str, Any]) -> Iterable[ExampleEvidence]:
    for q in rec.get("questions") or ():
        if not isinstance(q, Mapping):
            continue
        question = _first(q, "question")
        for a in q.get("answers") or ():
            if not isinstance(a, Mapping):
                continue
            url = _first(a, "source_url", "url")
            yield ExampleEvidence(
                url=url,
                domain=domain_of(url),
                text=_first(a, "answer", "text"),
                question=question,
            )


def load_verite(path: str | Path) -> list[VerificationExample]:
    """VERITE (CSV or JSON export).

    The label carries an Axis-2 frame flag as well as an Axis-1 status, because
    ``out-of-context`` and ``miscaptioned`` are both epistemically REFUTED and
    are the two classes VERITE exists to separate. No claim date is published,
    so these examples are invisible to a temporal split by construction and the
    split reports them as dropped rather than defaulting them into train.
    """
    p = Path(path)
    records = _read_records(p, "verite")
    out: list[VerificationExample] = []
    for i, rec in enumerate(records):
        caption = _first(rec, "caption", "text", "claim")
        native = _first(rec, "label", "true_label")
        label = to_gold("verite", native)
        url = _first(rec, "url", "source_url", "article_url")
        out.append(
            VerificationExample(
                id=_first(rec, "id", "index", default=f"verite-{i}"),
                claim=caption,
                label=label,
                dataset="verite",
                native_label=native,
                split_hint=p.stem,
                source_domain=domain_of(url),
                source_url=url,
                language="en",
                entities=extract_entities(caption),
                frame_flags=label.frame_flags,
                media_path=_first(rec, "image_path", "image", "img_path"),
            )
        )
    return out


def load_fever(path: str | Path) -> list[VerificationExample]:
    """FEVER 1.0 JSONL.

    FEVER evidence is a *pointer* -- (page, sentence index) into a Wikipedia
    dump this loader does not resolve. Every item is flagged ``is_pointer`` so
    that content-based syndication checks skip it rather than reporting a
    syndication rate of zero, which reads as a clean split when it means an
    unmeasured one. FEVER also has no claim dates and one evidence domain, so
    neither the temporal split nor the domain holdout is meaningful on it; it is
    here as a stance/NLI training source, not as a headline evaluation set.
    """
    p = Path(path)
    records = _read_records(p, "fever")
    out: list[VerificationExample] = []
    for i, rec in enumerate(records):
        claim = _first(rec, "claim")
        native = _first(rec, "label", "verifiable_label")
        out.append(
            VerificationExample(
                id=_first(rec, "id", default=f"fever-{i}"),
                claim=claim,
                label=to_gold("fever", native),
                dataset="fever",
                native_label=native,
                split_hint=p.stem,
                source_domain="en.wikipedia.org",
                language="en",
                evidence=tuple(_fever_evidence(rec)),
                entities=extract_entities(claim),
            )
        )
    return out


def _fever_evidence(rec: Mapping[str, Any]) -> Iterable[ExampleEvidence]:
    seen: set[tuple[str, Any]] = set()
    for group in rec.get("evidence") or ():
        if not isinstance(group, Sequence):
            continue
        for item in group:
            if not isinstance(item, Sequence) or len(item) < 4:
                continue
            page, sentence = item[2], item[3]
            if page is None or (page, sentence) in seen:
                continue
            seen.add((page, sentence))
            yield ExampleEvidence(
                url=f"https://en.wikipedia.org/wiki/{quote(str(page))}",
                domain="en.wikipedia.org",
                text=f"{page} sentence {sentence}",
                is_pointer=True,
            )


def load_hifactmix(path: str | Path, *, split: str = "") -> list[VerificationExample]:
    """HiFACTMix: code-mixed Hinglish political claims.

    Field names are read through aliases because the release is small and its
    column naming is not stable across exports; labels and dates are not, for
    the reason given on ``_first``. Language is recorded as ``hi-en`` rather
    than ``hi`` so that per-language slicing does not silently pool code-mixed
    claims with monolingual Hindi -- they are different distributions, and the
    code-mixed one is the harder and the under-reported one.
    """
    p = Path(path)
    records = _read_records(p, "hifactmix", split=split)
    out: list[VerificationExample] = []
    for i, rec in enumerate(records):
        claim = _first(rec, "claim", "statement", "text", "sentence")
        native = _first(rec, "label", "verdict", "gold_label")
        url = _first(rec, "url", "source_url", "source", "claim_url")
        evidence_text = _first(rec, "evidence", "context", "explanation")
        evidence: tuple[ExampleEvidence, ...] = ()
        if evidence_text:
            evidence = (
                ExampleEvidence(url=url, domain=domain_of(url), text=evidence_text),
            )
        out.append(
            VerificationExample(
                id=_first(rec, "id", "claim_id", default=f"hifactmix-{i}"),
                claim=claim,
                label=to_gold("hifactmix", native),
                dataset="hifactmix",
                native_label=native,
                split_hint=split or p.stem,
                published_at=_parse_date(
                    rec.get("date") or rec.get("claim_date"),
                    _ISO_DATE_FORMATS,
                    dataset="hifactmix",
                    field="date",
                ),
                source_domain=domain_of(url),
                source_url=url,
                language="hi-en",
                evidence=evidence,
                entities=extract_entities(claim),
                justification=_first(rec, "justification", "reason"),
            )
        )
    return out


LOADERS: dict[str, Any] = {
    "averitec": load_averitec,
    "verite": load_verite,
    "fever": load_fever,
    "hifactmix": load_hifactmix,
}


def load(dataset: str, path: str | Path, **kwargs: Any) -> list[VerificationExample]:
    """Dispatch by dataset name. Unknown names fail loudly with the valid set."""
    loader = LOADERS.get(dataset)
    if loader is None:
        raise DatasetError(f"unknown dataset {dataset!r}; known: {sorted(LOADERS)}")
    return list(loader(path, **kwargs))


# --------------------------------------------------------------------------
# Synthetic corpus
# --------------------------------------------------------------------------

SYNTHETIC_CUTOFF = datetime(2025, 1, 1, tzinfo=UTC)

_SYN_SUBJECTS = [
    "Election Commission",
    "Health Ministry",
    "Reserve Bank",
    "Water Board",
    "Transport Authority",
    "Census Bureau",
    "Power Corporation",
    "Textile Council",
]
_SYN_TOPICS = [
    "voter turnout",
    "dengue admissions",
    "fuel subsidy claims",
    "canal desilting contracts",
    "school enrolment",
    "wheat procurement",
    "metro ridership",
    "handloom exports",
]
_SYN_PLACES = ["Nagpur", "Kozhikode", "Patna", "Surat", "Ranchi", "Guwahati", "Indore", "Trichy"]
_SYN_UNITS = ["percent", "thousand cases", "crore rupees", "lakh tonnes"]

#: One template family per language. Variants keep the distinctive slot values
#: verbatim and vary only the framing, which is what a recurring claim looks
#: like in the wild: reposted with a new lede, same numbers.
_SYN_TEMPLATES_EN = [
    "{subj} recorded {n} {unit} {topic} in {place} in {year}",
    "In {year} {subj} recorded {n} {unit} {topic} across {place}",
    "{n} {unit} {topic} were recorded by {subj} in {place} in {year}",
]
_SYN_TEMPLATES_HI = [
    "{subj} ne {place} me {year} ke andar {n} {unit} {topic} record kiye",
    "{year} me {subj} ne {place} ke {n} {unit} {topic} ka aankda diya",
    "{n} {unit} {topic} {place} me {subj} dwara {year} me darj kiye gaye",
]

_SYN_PUBLISHERS = [
    "dainik-example.in",
    "morning-herald.example",
    "statewire.example",
    "citypost.example.org",
    "regional-times.example",
    "news-aggregator.example",
]
_SYN_FACT_CHECKERS = ["altnews.in", "boomlive.in", "politifact.com", "fullfact.org"]
_SYN_LABEL_CYCLE = [
    GoldLabel.SUPPORTED,
    GoldLabel.REFUTED,
    GoldLabel.NOT_ENOUGH_EVIDENCE,
    GoldLabel.MIXED,
]


def synthetic_corpus(
    *,
    n_families: int = 24,
    variants: int = 3,
    cutoff: datetime = SYNTHETIC_CUTOFF,
    straddle_rate: float = 0.5,
    fact_check_rate: float = 0.3,
    undated_rate: float = 0.05,
    syndication_rate: float = 0.4,
    seed: int = 0,
) -> list[VerificationExample]:
    """A corpus that contains, by construction, every leak the splits must catch.

    Real data is not required to test split logic, but *clean* synthetic data is
    worse than none: a generator that emits independent claims lets a broken
    cluster-aware split pass every test. So each family here is one claim
    reposted ``variants`` times with the same gold label -- which is why cluster
    leakage is fatal rather than untidy, since memorising the family label gives
    a free correct answer on the test side -- and ``straddle_rate`` of the
    families deliberately span the temporal cutoff.

    Deterministic in ``seed``: split artefacts are meant to be frozen, so the
    fixture they are tested against has to be frozen too.
    """
    rng = random.Random(seed)
    out: list[VerificationExample] = []
    shared_urls: list[str] = []

    for fam in range(n_families):
        subj = _SYN_SUBJECTS[fam % len(_SYN_SUBJECTS)]
        topic = _SYN_TOPICS[(fam * 3) % len(_SYN_TOPICS)]
        place = _SYN_PLACES[(fam * 5) % len(_SYN_PLACES)]
        unit = _SYN_UNITS[fam % len(_SYN_UNITS)]
        number = 100 + fam * 7
        year = 2019 + (fam % 6)
        label = _SYN_LABEL_CYCLE[fam % len(_SYN_LABEL_CYCLE)]
        hinglish = fam % 5 == 0
        templates = _SYN_TEMPLATES_HI if hinglish else _SYN_TEMPLATES_EN
        straddles = rng.random() < straddle_rate

        for v in range(variants):
            text = templates[v % len(templates)].format(
                subj=subj, topic=topic, place=place, unit=unit, n=number, year=year
            )
            if straddles:
                offset = -400 + 800 * (v % 2)  # alternate sides of the cutoff
            else:
                offset = -400 - 30 * v if fam % 2 else 200 + 30 * v
            published: datetime | None = cutoff + timedelta(days=offset)
            if rng.random() < undated_rate:
                published = None

            publisher = _SYN_PUBLISHERS[(fam + v) % len(_SYN_PUBLISHERS)]
            url = f"https://{publisher}/story/{fam}-{v}"

            evidence: list[ExampleEvidence] = []
            # Syndicated evidence: the same URL cited by several examples, which
            # is what defeats a domain holdout.
            if shared_urls and rng.random() < syndication_rate:
                reused = rng.choice(shared_urls)
                evidence.append(
                    ExampleEvidence(url=reused, domain=domain_of(reused), text=f"wire copy {text}")
                )
            evidence_url = f"https://{_SYN_PUBLISHERS[(fam * 2 + v) % len(_SYN_PUBLISHERS)]}/e/{fam}"
            evidence.append(
                ExampleEvidence(
                    url=evidence_url,
                    domain=domain_of(evidence_url),
                    text=f"Records from {place} covering {topic}.",
                )
            )
            shared_urls.append(evidence_url)

            fact_check_url = ""
            if rng.random() < fact_check_rate:
                checker = _SYN_FACT_CHECKERS[(fam + v) % len(_SYN_FACT_CHECKERS)]
                fact_check_url = f"https://{checker}/article/{fam}"
                evidence.append(
                    ExampleEvidence(
                        url=fact_check_url,
                        domain=checker,
                        text=f"Our rating for this claim is {to_native('averitec', label)}.",
                    )
                )

            out.append(
                VerificationExample(
                    id=f"syn-{fam}-{v}",
                    claim=text,
                    label=label,
                    dataset="synthetic",
                    native_label=to_native("averitec", label),
                    split_hint="synthetic",
                    published_at=published,
                    source_domain=publisher,
                    source_url=url,
                    language="hi-en" if hinglish else "en",
                    evidence=tuple(evidence),
                    entities=extract_entities(text),
                    fact_check_url=fact_check_url,
                    justification=f"Fact-checkers rated this {to_native('averitec', label)}.",
                )
            )
    return out
