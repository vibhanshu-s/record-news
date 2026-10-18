"""Isolated browser-test API. Never indexes fixtures into the user's corpus."""

from __future__ import annotations

import os

import uvicorn

from services.api import main
from services.rag.runtime import get_index

index = get_index()
index.upsert(
    url="https://example.org/election-report",
    title="Northern districts turnout — test fixture",
    text="The election office published district turnout figures after reviewing polling station records. Turnout in the northern districts was 61 percent, according to the final register.",
    language="en",
)
index.upsert(
    url="https://example.org/hindi-report",
    title="मतदान विवरण — परीक्षण स्रोत",
    text="निर्वाचन कार्यालय ने मतदान का विवरण प्रकाशित किया। उत्तरी जिलों में मतदान 61 प्रतिशत रहा।",
    language="hi",
)
port = int(os.environ["TEST_API_PORT"])
if os.environ.get("RECORD_BROWSER_PREVIEW") == "1":
    # Allow this isolated test server's own origin for the shipped web interface.
    main.EXTENSION_ORIGIN = f"http://127.0.0.1:{port}"
uvicorn.run(main.app, host="127.0.0.1", port=port, log_level="warning")
