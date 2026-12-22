"""Verify the Pages site (`mise run docs`): links resolve inside docs/, GIFs exist, <= 5 MB."""

from html.parser import HTMLParser
from pathlib import Path

DOCS = (Path(__file__).resolve().parent.parent / "docs").resolve()
GIFS = ("ti-latent-walk", "ti-catalog", "training-progression", "realizations")
MAX_BYTES = 5_000_000

class Refs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []
    def handle_starttag(self, tag: str, attrs: list) -> None:
        self.refs += [v for k, v in attrs if k in ("src", "href") and v]

index = DOCS / "index.html"
assert index.exists(), f"{index} not found"
parser = Refs()
parser.feed(index.read_text(encoding="utf-8"))
for ref in parser.refs:
    if ref.startswith(("http://", "https://", "mailto:", "#")):
        continue
    target = (DOCS / ref.split("#", 1)[0].split("?", 1)[0]).resolve()
    assert target.is_relative_to(DOCS) and target.is_file(), f"bad reference in index.html: {ref}"
for name in GIFS:
    assert (DOCS / f"{name}.gif").is_file(), f"missing docs/{name}.gif"
size = sum(f.stat().st_size for f in DOCS.rglob("*") if f.is_file())
assert size <= MAX_BYTES, f"docs/ is {size / 1e6:.2f} MB, limit 5 MB"
print(f"OK: {len(parser.refs)} references checked, docs/ is {size / 1e6:.2f} MB\nPreview: {index.as_uri()}")
