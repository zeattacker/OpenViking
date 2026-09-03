"""A schema can say what a record must be. This is how it says what it must not.

Two weeks of extraction produced 87 events whose subject was a kanban card —
the shift writing its own work into the register the company's commitments
are read from. The type's description already said not to; prose does not
hold. A guard downstream can report such a record. Only the writer can
decline to make it.
"""

import openviking.service  # noqa: F401 — the server's import order
from openviking.session.memory.dataclass import MemoryTypeSchema, RefuseRule

RULE = RefuseRule(field="event_name", matches=r"t_[0-9a-f]{8}|kanban",
                  why="kartu kanban")


def test_a_kanban_card_id_is_refused():
    assert RULE.rejects({"event_name": "tugas_kanban_t_702f9da1_selesai"})


def test_the_word_alone_is_enough():
    assert RULE.rejects({"event_name": "kanban_task_completed"})


def test_a_real_fact_phrased_as_a_verification_is_kept():
    """"Klaim divisi Orion mengenai Yusril cuti 2 hari tanpa handover" is
    company knowledge. A wider pattern took a quarter of the sample with it."""
    assert not RULE.rejects({"event_name": "klaim_cuti_yusril_diverifikasi"})


def test_only_the_named_field_is_read():
    """The summary of a real finding routinely says which channel it went
    to. Matching there would have swept ~280 records."""
    assert not RULE.rejects({"event_name": "cr_eboss_hidden_menu_dikonfirmasi",
                             "summary": "Dipublikasikan dari kanban t_9c27183b."})


def test_an_absent_field_matches_nothing():
    assert not RULE.rejects({}) and not RULE.rejects({"event_name": ""})


def test_a_broken_pattern_refuses_nothing_rather_than_everything():
    """A typo in the YAML must not start dropping every record silently."""
    assert not RefuseRule(field="event_name", matches="([").rejects(
        {"event_name": "apa pun"})


def test_a_schema_without_rules_refuses_nothing():
    assert MemoryTypeSchema(memory_type="zexus_commitments").refuse_when == []


def test_rules_survive_the_schema_round_trip():
    s = MemoryTypeSchema(memory_type="zexus_events", refuse_when=[RULE])
    again = MemoryTypeSchema.model_validate(s.model_dump())
    assert again.refuse_when[0].matches == RULE.matches


# ── the write path actually honours it ────────────────────────────────────
#
# Three live extractions on 2026-09-03 produced a kanban event once and not
# the other twice, so "no such record appeared" proves nothing about the
# rule. This drives the apply path directly.


def _updater_with(rule):
    from openviking.session.memory.memory_updater import MemoryUpdater
    from openviking.session.memory.dataclass import MemoryTypeSchema

    class _Registry:
        def get(self, memory_type):
            return MemoryTypeSchema(memory_type=memory_type,
                                    refuse_when=[rule] if rule else [])

    class _FS:
        """Every method raises, so entering the write path is unmistakable.

        `_apply_upsert` swallows read errors on purpose — a missing file is
        normal — so the proof cannot rest on read_file alone.
        """

        def __getattr__(self, _name):
            async def _boom(*a, **k):
                raise RuntimeError("WRITE PATH ENTERED")
            return _boom

    u = MemoryUpdater(registry=_Registry())
    u._viking_fs = _FS()
    return u


def _op(event_name):
    from openviking.session.memory.dataclass import ResolvedOperation
    return ResolvedOperation(
        memory_fields={"event_name": event_name, "summary": "x"},
        memory_type="zexus_events",
        uris=["viking://user/g/memories/zexus/events/2026-09-03/x.md"])


def _run(coro):
    import asyncio
    return asyncio.get_event_loop().run_until_complete(coro)


def test_a_refused_record_never_reaches_the_filesystem():
    u = _updater_with(RULE)
    # _FS.read_file raises if the loop is entered at all.
    _run(u._apply_upsert(_op("tugas_kanban_t_702f9da1_selesai"), ctx=None))


def test_a_permitted_record_does_reach_it():
    """The other half, and the one that matters: a rule refusing everything
    would pass the test above and be catastrophic."""
    u = _updater_with(RULE)
    try:
        _run(u._apply_upsert(_op("sales_handover_ptm_selesai"), ctx=None))
    except Exception as exc:          # noqa: BLE001 — any touch proves entry
        assert "WRITE PATH ENTERED" in str(exc) or isinstance(exc, AttributeError)
    else:
        raise AssertionError("a permitted record never reached the writer")
