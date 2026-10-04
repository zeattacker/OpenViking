"""One record, two slugs: the canonical key and the write redirect built on it.

Ported from the Zexus patch (`infra/openviking/patches/test_canonical_key.py`),
which ran against the live store inside the image. Here the store is a small
fake directory, so what is tested is the decision to fold or not, plus the
guards the v0.4.23 write path needs: a rename, a replacement target and a
sibling scheduled for deletion are never redirect targets.
"""

import openviking.service  # noqa: F401 — the server's import order
from openviking.session.memory.dataclass import (
    MemoryFile,
    ResolvedOperation,
    ResolvedOperations,
    StoredLink,
)
from openviking.session.memory.memory_updater import MemoryUpdater, canonical_key

D = "viking://user/u/memories/zexus/commitments/tim_marketing"

SAME = [
    ("ptm_belanja_masalah_diperdalam", "memperdalam_belanja_masalah_ptm"),
    ("sop_belanja_masalah_dibuat", "menyusun_sop_belanja_masalah"),
    ("riset_alternatif_teknologi", "lanjut_riset_alternatif_teknologi"),
    ("sprint_19_siap_psikologi_selesai", "siap_psikologi_sprint_19_selesai"),
    ("cr_385_cat_ist_disetujui", "cr_cat_ist_385_disetujui"),
]
# The first four once folded together when the key dropped two-letter words;
# the numbers are the only thing that tells those records apart.
DIFFERENT = [
    ("rekonsiliasi_komitmen_6_26_selesai", "rekonsiliasi_komitmen_25_26_selesai"),
    ("rekonsiliasi_komitmen_9_26_selesai", "rekonsiliasi_komitmen_5_26_selesai"),
    ("workflow_ai_backend_disetujui_l1", "workflow_ai_backend_disetujui_go"),
    ("diskusi_handover_cat_ist", "diskusi_handover_cat_ist_dengan_pm"),
    ("penyusunan_draft_cr_psikogram", "penyusunan_draft_change_request_psikogram"),
    ("perbaikan_bug_login", "perbaikan_bug_logout"),
    # Accepted misses: affixes and two languages need a judgement about words.
    ("komunikasi_pengurutan_aspek_pm", "komunikasi_pm_urutan_aspek"),
    ("gtm_strategy_preparation", "persiapan_strategi_gtm"),
]


def test_reordered_and_reworded_slugs_share_a_key():
    for a, b in SAME:
        assert canonical_key(a) == canonical_key(b), (a, b)


def test_distinct_records_keep_distinct_keys():
    for a, b in DIFFERENT:
        assert canonical_key(a) != canonical_key(b), (a, b)


def test_a_name_made_only_of_stop_words_has_no_key():
    assert canonical_key("menyusun dan melakukan") == ""


class _FS:
    def __init__(self, files):
        self.files = set(files)

    async def read_file(self, uri, ctx=None):
        if uri not in self.files:
            raise FileNotFoundError(uri)
        return "---\n---\nbody"

    async def ls(self, uri, ctx=None, **_kw):
        prefix = uri.rstrip("/") + "/"
        return [
            {"name": f[len(prefix):], "uri": f}
            for f in sorted(self.files)
            if f.startswith(prefix) and "/" not in f[len(prefix):]
        ]


EXISTING = [
    f"{D}/ptm_belanja_masalah_diperdalam.md",
    f"{D}/persiapan_strategi_gtm.md",
]


def _updater(fs):
    updater = MemoryUpdater.__new__(MemoryUpdater)
    updater._get_viking_fs = lambda: fs
    return updater


async def test_a_third_spelling_of_an_existing_record_is_redirected():
    fs = _FS(EXISTING)
    got = await _updater(fs)._canonical_uri(f"{D}/pendalaman_belanja_masalah_ptm.md", fs, None)
    assert got == f"{D}/ptm_belanja_masalah_diperdalam.md"


async def test_existing_and_unmatched_files_are_left_alone():
    fs = _FS(EXISTING)
    updater = _updater(fs)
    for uri in (
        f"{D}/ptm_belanja_masalah_diperdalam.md",  # exists: an update, not a duplicate
        f"{D}/gtm_strategy_preparation.md",  # other language: accepted miss
        f"{D}/hal_yang_benar_benar_baru_xyz.md",  # no twin
    ):
        assert await updater._canonical_uri(uri, fs, None) == uri


def _op(uri, old_uri=None):
    return ResolvedOperation(
        memory_fields={"content": "x"},
        memory_type="zexus_commitments",
        uris=[uri],
        old_memory_file_content=MemoryFile(uri=old_uri) if old_uri else None,
    )


async def test_redirect_moves_the_op_and_the_links_that_name_it():
    fs = _FS(EXISTING)
    new_uri = f"{D}/memperdalam_belanja_masalah_ptm.md"
    other = f"{D}/hal_lain.md"
    op = _op(new_uri)
    ops = ResolvedOperations(
        upsert_operations=[op],
        delete_file_contents=[],
        errors=[],
        resolved_links=[StoredLink(from_uri=new_uri, to_uri=other)],
    )
    await _updater(fs)._redirect_to_canonical_siblings([op], ops, None)
    assert op.uris == [f"{D}/ptm_belanja_masalah_diperdalam.md"]
    assert ops.resolved_links[0].from_uri == f"{D}/ptm_belanja_masalah_diperdalam.md"


async def test_a_rename_is_never_redirected_into_its_own_source():
    """Renaming X to a same-key name would otherwise land on X, and the rename's
    delete-old half would then remove the record just written into it."""
    fs = _FS(EXISTING)
    source = f"{D}/ptm_belanja_masalah_diperdalam.md"
    target = f"{D}/memperdalam_belanja_masalah_ptm.md"
    op = _op(target, old_uri=source)
    ops = ResolvedOperations(upsert_operations=[op], delete_file_contents=[], errors=[])
    await _updater(fs)._redirect_to_canonical_siblings([op], ops, None)
    assert op.uris == [target]


async def test_replacement_targets_and_doomed_siblings_are_not_redirect_targets():
    fs = _FS(EXISTING)
    sibling = f"{D}/ptm_belanja_masalah_diperdalam.md"
    replacement = f"{D}/memperdalam_belanja_masalah_ptm.md"
    op = _op(replacement)
    ops = ResolvedOperations(
        upsert_operations=[op],
        delete_file_contents=[],
        errors=[],
        delete_replacements={f"{D}/lama.md": replacement},
    )
    await _updater(fs)._redirect_to_canonical_siblings([op], ops, None)
    assert op.uris == [replacement]

    op2 = _op(f"{D}/pendalaman_belanja_masalah_ptm.md")
    ops2 = ResolvedOperations(
        upsert_operations=[op2],
        delete_file_contents=[MemoryFile(uri=sibling)],
        errors=[],
    )
    await _updater(fs)._redirect_to_canonical_siblings([op2], ops2, None)
    assert op2.uris == [f"{D}/pendalaman_belanja_masalah_ptm.md"]
