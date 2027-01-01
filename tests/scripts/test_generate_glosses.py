"""Gloss generation: the pure parts — prompt shape, reply parsing, resume."""

import json

from ingest.crawl import save_page
from scripts.generate_glosses import (
    GLOSS_MAX_CHARS,
    batch_prompt,
    compact,
    doc_pages,
    page_excerpt,
    parse_glosses,
    pending_pages,
)


def _page(url, title="T", excerpt="Applies a linear transformation."):
    return {"url": url, "title": title, "excerpt": excerpt}


def test_batch_prompt_numbers_pages_and_uses_symbol():
    prompt = batch_prompt(
        [
            _page("https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html"),
            _page("https://docs.pytorch.org/docs/stable/amp.html", title="AMP page"),
        ]
    )
    assert "### 0" in prompt and "### 1" in prompt
    assert "torch.nn.Linear" in prompt  # symbol derived from the url
    assert "AMP page" in prompt  # no dotted symbol → falls back to the title
    assert "2 glosses" in prompt


def test_parse_glosses_happy_path():
    raw = 'Here you go:\n[{"i": 0, "gloss": "The fully-connected layer."}, {"i": 1, "gloss": "x"}]'
    assert parse_glosses(raw, 2) == {0: "The fully-connected layer.", 1: "x"}


def test_parse_glosses_drops_malformed_and_out_of_range_items():
    raw = json.dumps(
        [
            {"i": 0, "gloss": "ok"},
            {"i": 9, "gloss": "index beyond the batch"},
            {"i": 1, "gloss": ""},  # empty
            {"i": "1", "gloss": "non-int index"},
            "not a dict",
        ]
    )
    assert parse_glosses(raw, 2) == {0: "ok"}


def test_parse_glosses_truncates_runaway_gloss():
    raw = json.dumps([{"i": 0, "gloss": "x" * 1000}])
    assert len(parse_glosses(raw, 1)[0]) == GLOSS_MAX_CHARS


def test_parse_glosses_garbage_is_empty_not_crash():
    assert parse_glosses("no json here", 3) == {}
    assert parse_glosses("[not valid json]", 3) == {}


def test_pending_pages_regenerates_when_the_source_text_changed(tmp_path):
    path = tmp_path / "glosses.jsonl"
    pages = [{"url": u, "source": "new"} for u in ("a", "b", "c", "d")]
    assert pending_pages(pages, path) == pages  # no file yet
    rows = [
        {"url": "a", "gloss": "g", "source": "new"},  # up to date
        {"url": "b", "gloss": "g", "source": "old"},  # page text changed
        {"url": "c", "gloss": "g"},  # row from before sources were recorded
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [p["url"] for p in pending_pages(pages, path)] == ["b", "c", "d"]


def test_compact_keeps_the_latest_row_per_url(tmp_path):
    path = tmp_path / "glosses.jsonl"
    path.write_text('{"url": "a", "gloss": "old"}\n{"url": "b", "gloss": "x"}\n'
                    '{"url": "a", "gloss": "new"}\n')
    compact(path)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert {r["url"]: r["gloss"] for r in rows} == {"a": "new", "b": "x"} and len(rows) == 2


def test_page_excerpt_ignores_link_targets():
    a = page_excerpt("Linear [[source]](https://github.com/x/blob/v2.1/l.py#L1) applies")
    b = page_excerpt("Linear [[source]](https://github.com/x/blob/v2.2/l.py#L9) applies")
    assert a == b and "github" not in a


def test_doc_pages_skips_stubs_and_utility_pages(tmp_path):
    base = "https://docs.pytorch.org/docs/stable/"
    text = "Applies an affine linear transformation to the incoming data. " * 2
    for name, body in {
        "generated/torch.nn.Linear": text,
        "generated/torch.nn.Stub": "Redirecting…",
        "genindex": text,
    }.items():
        save_page(f"{base}{name}.html", "core", f"<main><p>{body}</p></main>", tmp_path)
    pages = doc_pages(tmp_path)
    assert [p["url"] for p in pages] == [f"{base}generated/torch.nn.Linear.html"]
    assert pages[0]["source"]


def test_doc_pages_covers_tutorials_and_guides(tmp_path):
    text = "Learn to train a small image classifier, step by step, from data to accuracy. " * 2
    for url in ("https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html",
                "https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html"):
        save_page(url, "x", f"<main><p>{text}</p></main>", tmp_path)
    assert len(doc_pages(tmp_path)) == 2
