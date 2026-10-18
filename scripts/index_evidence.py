"""Index evidence shared by the extension and future messaging adapters.

python scripts/index_evidence.py --url https://publisher.example/article --language en
python scripts/index_evidence.py --file corpus.jsonl

JSONL records: {"url": "https://...", "title": "...", "text": "...", "language": "hi"}
Only --url fetches the web, through the existing SSRF guard. A page being
indexed does not establish its accuracy, independence, or publication date.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.i18n import resolve_language
from services.pipeline.retrieval.fetch import PageFetcher
from services.rag.runtime import get_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url")
    source.add_argument("--file", type=Path)
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()
    if args.url:
        page = PageFetcher().fetch(args.url)
        if not page.ok or not page.text:
            parser.exit(1, f"Fetch refused or failed: {page.reason or 'no readable content'}\n")
        records = [
            {
                "url": page.final_url or page.url,
                "title": page.title,
                "text": page.text,
                "language": args.language,
            }
        ]
    else:
        content = args.file.read_text(encoding="utf-8")
        records = (
            json.loads(content)
            if content.lstrip().startswith("[")
            else [json.loads(line) for line in content.splitlines() if line.strip()]
        )
    index = get_index()
    for record in records:
        language = resolve_language(record["text"], record.get("language", args.language))
        doc_id = index.upsert(
            url=record["url"], title=record.get("title", ""), text=record["text"], language=language
        )
        print(f"Indexed {doc_id} [{language}]")
    print(json.dumps(index.stats()))


if __name__ == "__main__":
    main()
