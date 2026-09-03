"""Drive the repair path itself: does what was carried survive the round trip?

`merge_repaired_operations` is unit-tested and `_repair_carried` is set in
the same branch that logs "retry patch repair" — but four live extractions
produced a failing patch only once, and that run predated the instrumentation.
So the loop is driven directly here with a scripted model.
"""
import asyncio, types
import openviking.service  # noqa: F401
from openviking.session.memory.extract_loop import ExtractLoop
from openviking.session.memory.dataclass import ResolvedOperations, ResolvedOperation


def _op(uri, mtype="zexus_events"):
    return ResolvedOperation(memory_fields={"event_name": uri.rsplit("/", 1)[-1]},
                             memory_type=mtype, uris=[uri])


GOOD = [_op("viking://u/e1.md"), _op("viking://u/e2.md")]
BROKEN = _op("viking://u/c1.md", "zexus_commitments")
REPAIRED = _op("viking://u/c1.md", "zexus_commitments")


def build():
    loop = ExtractLoop.__new__(ExtractLoop)
    loop._format_retry_count = 0
    loop._repair_carried = []
    loop._repair_broken_targets = set()
    loop._disable_tools_for_iteration = False
    loop._last_llm_failure_kind = None
    loop._last_llm_failure_content = ""
    loop._extract_context = types.SimpleNamespace(page_id_map=types.SimpleNamespace(
        get_page_id=lambda uri: 1))
    loop.ctx = None
    loop.max_iterations = 3
    loop._isolation_handler = None

    class _CP:
        read_file_contents = {}
        def get_memory_schemas(self, ctx): return []
        def get_tools(self): return []
        def get_output_language(self, *a, **k): return "id"
        def get_extract_context(self):
            return loop._extract_context
        def __getattr__(self, name):
            # anything else the loop reaches for is scaffolding, not the
            # behaviour under test
            def _any(*a, **k): return None
            return _any
        async def prefetch(self): return []
    loop.context_provider = _CP()

    calls = {"n": 0}

    async def _call_llm(messages, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return None, {"round": 1}
        return None, {"round": 2}

    async def _resolve(operations):
        if operations.get("round") == 1:
            return ResolvedOperations(upsert_operations=list(GOOD) + [BROKEN],
                                      delete_file_contents=[], errors=[]), []
        return ResolvedOperations(upsert_operations=[REPAIRED],
                                  delete_file_contents=[], errors=[]), []

    async def _check_unread(_ops): return {}
    def _validate(ops):
        return ([{"uri": "viking://u/c1.md", "page_id": 1, "field": "what",
                  "search": "x", "found_in_other_uris": []}]
                if len(ops.upsert_operations) > 1 else [])
    async def _finalize(ops, links): return None
    def _resolve_links(raw, upsert_operations=None): return []

    loop._call_llm = _call_llm
    loop.resolve_operations = _resolve
    loop._check_unread_existing_files = _check_unread
    loop._validate_patch_operations = _validate
    loop.finalize_operations = _finalize
    loop._resolve_links = _resolve_links
    loop._build_patch_repair_instruction = lambda errs: "repair please"
    loop._build_final_operations_instruction = lambda: "final please"
    loop._add_format_error_message = lambda m: None
    return loop


def test_the_carried_operations_come_back():
    loop = build()
    ops, _links = asyncio.get_event_loop().run_until_complete(loop.run())
    targets = sorted(o.uris[0] for o in ops.upsert_operations)
    assert targets == ["viking://u/c1.md", "viking://u/e1.md",
                       "viking://u/e2.md"], targets
    assert REPAIRED in ops.upsert_operations
