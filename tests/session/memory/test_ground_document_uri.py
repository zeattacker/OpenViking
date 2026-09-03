"""The document was in the conversation the whole time.

`shift publish` opens one session per document and puts that document's URI
verbatim in the first message, then asks the model to copy a constant into
every record. It slips — a retyped path, a dropped suffix — and until
2026-09-03 that fell through to citing the session instead.

Measured on the night of 2026-09-02: 19 publish sessions, every one carrying
exactly one `qmd://` URI, 119 records written.
"""

import openviking.service  # noqa: F401 — the server's import order
from openviking.session.memory.memory_updater import (_lone_document_uri,
                                                      ground_source_uri)

DOC = ("qmd://zexus-shared/02. ADMINISTRASI/02.6_(REKAPITULASI) NOTULENSI/"
       "02.6_2026 - 09 September/02.6_20260901_Notulensi Sync PTM.md")
TARGET = "viking://user/gamatecha/memories/zexus/commitments/orion/x.md"
PROMPT = (f"source_uri untuk SETIAP record adalah, persis dan lengkap:\n{DOC}\n"
          f"Salin apa adanya.\n---\n"
          f'drive_url: "https://docs.google.com/document/d/1abc/edit"\n'
          f"Isi notulensi.")


class _Field:
    name = "source_uri"


class _Schema:
    fields = [_Field()]


class _Source:
    session_id = "20260902-1200-abcdef"


def _ctx(*texts):
    class _Msg:
        def __init__(self, t):
            self.content = t

    class _Ctx:
        messages = [_Msg(t) for t in texts]

    return _Ctx()


def _ground(written, *texts):
    md = {"source_uri": written}
    reason = ground_source_uri(md, schema=_Schema(), source=_Source(),
                               extract_context=_ctx(*texts), target_uri=TARGET)
    return md.get("source_uri"), reason or ""


def test_a_retyped_path_is_replaced_by_the_real_one():
    got, why = _ground("qmd://zexus-shared/notulensi ptm sept.md", PROMPT)
    assert got == DOC and "cited the document" in why


def test_an_empty_field_prefers_the_document_over_the_session():
    got, why = _ground("", PROMPT)
    assert got == DOC and "cited the document" in why


def test_a_correct_citation_is_left_alone():
    got, why = _ground(DOC, PROMPT)
    assert got == DOC and why == ""


def test_two_documents_are_not_guessed_between():
    """Ambiguity resolved here would manufacture a citation that looks
    right — the failure this function exists to prevent."""
    got, why = _ground("qmd://salah.md",
                       PROMPT + "\nqmd://zexus-orion/dokumen-lain.md")
    assert "/sessions/" in got and "cited the session" in why


def test_a_conversation_with_no_document_still_cites_the_session():
    got, why = _ground("qmd://salah.md", "Tidak ada dokumen di sini.")
    assert "/sessions/" in got


def test_a_path_with_spaces_survives_extraction():
    """`qmd://zexus-shared/02. ADMINISTRASI/…` — a whitespace-delimited URI
    regex truncates it at the first folder whose name contains a space."""
    assert _lone_document_uri(PROMPT) == DOC


def test_a_backticked_path_is_found_too():
    """The card body writes it as `- Document: `qmd://…``."""
    line = f"- Document: `{DOC}`"
    assert _lone_document_uri(line) == DOC


def test_a_web_url_in_the_document_body_is_not_a_candidate():
    """Every ingested document carries `drive_url:` in its frontmatter. If
    those counted, every conversation would be ambiguous and the rule would
    never fire."""
    assert _lone_document_uri(PROMPT) == DOC
    assert _lone_document_uri('drive_url: "https://docs.google.com/d/1"') is None
