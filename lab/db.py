"""A private copy of the index for one experiment run (read only on Neon).

Copies the chunks table from Neon (LIVE_NEON_URL) into the throwaway Postgres
of the CI job (NEON_URL), so experiments are fast and cannot touch the app.
The copy is kept in _labdb/ (cached by the workflow): every experiment then runs
on exactly the same index, and Neon is read once.

    python -m lab.db
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import psycopg

DUMP = Path("_labdb")
TABLES = {
    "chunks": "chunk_key, url, anchor, page_title, heading_path, library, kind, source_link, "
              "content_hash, index_version, part, embedding, tsv, content",
    "index_meta": "key, value",
}


def main() -> None:
    from index.db import SCHEMA, ensure_schema

    started = time.time()
    url = os.environ["NEON_URL"]
    assert "localhost" in url, "the lab only writes to a local database"
    if not DUMP.exists():
        DUMP.mkdir()
        with psycopg.connect(os.environ["LIVE_NEON_URL"]) as src:
            src.read_only = True
            for table, cols in TABLES.items():
                with (open(DUMP / table, "wb") as f,
                      src.cursor().copy(f"copy {table} ({cols}) to stdout (format binary)") as out):
                    for data in out:
                        f.write(data)
        print(f"read from Neon in {time.time() - started:.0f}s")
    with psycopg.connect(url) as dst:
        ensure_schema(dst)
        # rows first, indexes after: much faster
        dst.execute("drop index chunks_embedding_idx")
        dst.execute("drop index chunks_tsv_idx")
        for table, cols in TABLES.items():
            with (open(DUMP / table, "rb") as f,
                  dst.cursor().copy(f"copy {table} ({cols}) from stdin (format binary)") as into):
                while data := f.read(1 << 20):
                    into.write(data)
        dst.execute("set maintenance_work_mem = '1GB'")
        dst.execute(SCHEMA)
        dst.execute("analyze chunks")
        dst.commit()
        n = dst.execute("select count(*) from chunks").fetchone()[0]
    print(f"{n} chunks ready in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
