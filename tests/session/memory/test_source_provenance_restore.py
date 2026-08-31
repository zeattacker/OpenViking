"""Provenance survives patch-merge, or the record cannot be cited.

Measured on the night of 2026-08-31: four commitments by named colleagues
landed with an empty `source_uri`, logged as "no cited URI occurs in the
conversation and no session to cite". The extraction had a session; the
merged operation had lost it, because the restore copied `extraction_id`
and nothing else.

`openviking.service` is imported first on purpose: importing the memory
package alone hits a circular import through `storage.queuefs`, and the
server never does because it loads the service first.
"""

import openviking.service  # noqa: F401  — the server's import order; see below
from openviking.session.memory.dataclass import (MemoryOperationSource,
                                                 ResolvedOperation)
from openviking.session.memory.memory_updater import ground_source_uri
from openviking.session.memory.streaming_memory_updater import (
    _inherit_source_metadata_to_merged_operations)

URI = "viking://user/gamatecha/memories/zexus/commitments/orion/x.md"


def _op(uris, source=None):
    return ResolvedOperation(memory_fields={}, memory_type="zexus_commitments",
                             uris=uris, source=source)


def _full():
    return MemoryOperationSource(
        extraction_id="e1", session_id="20260831-152405-abc",
        archive_uri="viking://user/g/sessions/20260831-152405-abc/history/h1",
        task_id="t1", trace_id="tr1", extracted_at="2026-08-31T15:24:05")


def test_the_whole_source_is_restored_not_only_the_extraction_id():
    merged = _op([URI])
    _inherit_source_metadata_to_merged_operations([_op([URI], _full())],
                                                  [merged])
    assert merged.source.extraction_id == "e1"
    assert merged.source.session_id == "20260831-152405-abc"
    assert merged.source.archive_uri and merged.source.task_id == "t1"


def test_provenance_is_restored_without_a_uri_match_too():
    """The single-input fallback path, which is how most nights land."""
    merged = _op(["viking://user/gamatecha/memories/zexus/commitments/o/y.md"])
    _inherit_source_metadata_to_merged_operations([_op([URI], _full())],
                                                  [merged])
    assert merged.source.session_id == "20260831-152405-abc"


def test_what_the_merged_operation_already_knows_wins():
    merged = _op([URI], MemoryOperationSource(extraction_id="e1",
                                              session_id="sudah-ada"))
    _inherit_source_metadata_to_merged_operations([_op([URI], _full())],
                                                  [merged])
    assert merged.source.session_id == "sudah-ada"


def test_an_operation_that_kept_only_its_run_id_is_still_filled():
    """The sibling path: provenance that survived merge as a bare
    extraction_id used to skip the restore entirely, and would have reached
    grounding with no session to cite — the same empty source_uri by another
    route."""
    merged = _op([URI], MemoryOperationSource(extraction_id="e1"))
    _inherit_source_metadata_to_merged_operations([_op([URI], _full())],
                                                  [merged])
    assert merged.source.session_id == "20260831-152405-abc"
    assert merged.source.archive_uri


def test_the_restored_session_is_what_grounding_cites():
    """The end the defect was measured at: with provenance, an unfounded
    citation becomes the session; without it, an empty field the gate
    refuses as missing_source."""

    class _Field:
        name = "source_uri"

    class _Schema:
        fields = [_Field()]

    class _Msg:
        content = "Tidak ada path dokumen yang dikutip verbatim di sini."

    class _Ctx:
        messages = [_Msg()]

    merged = _op([URI])
    _inherit_source_metadata_to_merged_operations([_op([URI], _full())],
                                                  [merged])
    md = {"source_uri": "qmd://zexus-orion/tidak ada.md"}
    reason = ground_source_uri(md, schema=_Schema(), source=merged.source,
                               extract_context=_Ctx(), target_uri=URI)
    assert "cited the session" in (reason or "")
    assert md["source_uri"].endswith("/sessions/20260831-152405-abc")
