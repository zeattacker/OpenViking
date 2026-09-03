"""A failed patch must not cost the operations that worked.

Traced on 2026-09-03 with local OTel export on: iteration 4 produced five
events, one SEARCH/REPLACE patch failed validation, and iteration 5 — asked
to "regenerate the complete operations JSON, including previous successful
operations" — renamed the four survivors and dropped the fifth. The fifth
was the only cross-document observation in the batch:

    "Format laporan mingguan sudah diperbarui tiga minggu berturut-turut,
     namun tautan dokumen pendukung tetap kosong pada laporan tanggal 15
     dan 22 Agustus 2026."

Nothing reported the loss. `final_operations` is whatever the last
iteration said.
"""

import openviking.service  # noqa: F401 — the server's import order
from openviking.session.memory.extract_loop import (_operation_target,
                                                    merge_repaired_operations)


class _Op:
    def __init__(self, uri):
        self.uris = [uri]
        self.old_memory_file_content = None

    def __repr__(self):
        return f"<{self.uris[0].rsplit('/', 1)[-1]}>"


A, B, C = _Op("viking://u/a.md"), _Op("viking://u/b.md"), _Op("viking://u/c.md")
BROKEN = {"viking://u/c.md"}


def test_the_operations_that_worked_are_kept():
    merged, why = merge_repaired_operations([A, B], [_Op("viking://u/c.md")],
                                            BROKEN)
    assert sorted(_operation_target(o) for o in merged) == [
        "viking://u/a.md", "viking://u/b.md", "viking://u/c.md"]
    assert "carried 2" in why


def test_the_repaired_version_replaces_the_broken_one():
    fixed = _Op("viking://u/c.md")
    merged, _ = merge_repaired_operations([A, C], [fixed], BROKEN)
    assert fixed in merged and C not in merged


def test_a_model_that_rewrites_everything_is_taken_whole():
    """Trusting both halves there would write the same fact twice under two
    names — which is exactly what the rewrite does: on 2026-09-03 it renamed
    all four survivors."""
    rewritten = [_Op("viking://u/a2.md"), _Op("viking://u/b2.md"),
                 _Op("viking://u/c.md")]
    merged, why = merge_repaired_operations([A, B], rewritten, BROKEN)
    assert merged == rewritten and "full regeneration" in why


def test_nothing_carried_changes_nothing():
    out = [_Op("viking://u/z.md")]
    merged, why = merge_repaired_operations([], out, BROKEN)
    assert merged is out and why == "no carry"


def test_an_operation_without_uris_is_identified_by_its_target_file():
    class _Old:
        uri = "viking://u/d.md"

    op = _Op("")
    op.uris = []
    op.old_memory_file_content = _Old()
    assert _operation_target(op) == "viking://u/d.md"
