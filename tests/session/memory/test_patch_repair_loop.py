"""Drive the repair path itself: does what was carried survive the round trip?

`merge_repaired_operations` is unit-tested and `_repair_carried` is set in
the same branch that logs "retry patch repair" — but four live extractions
produced a failing patch only once, and that run predated the instrumentation.
So the loop is driven directly here with a scripted model: round one returns
two good operations and one whose patch fails validation, round two returns
only the repair. All three targets must survive.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from openviking.session.memory.dataclass import (
    MemoryTypeSchema,
    ResolvedOperation,
    ResolvedOperations,
)
from openviking.session.memory.extract_loop import ExtractLoop


def _op(uri, mtype="zexus_events"):
    return ResolvedOperation(
        memory_fields={"event_name": uri.rsplit("/", 1)[-1]}, memory_type=mtype, uris=[uri]
    )


GOOD = [_op("viking://u/e1.md"), _op("viking://u/e2.md")]
BROKEN = _op("viking://u/c1.md", "zexus_commitments")
REPAIRED = _op("viking://u/c1.md", "zexus_commitments")
REPAIRED.memory_fields["event_name"] = "c1_repaired"


class _ContextProvider:
    read_file_contents = {}

    def get_memory_schemas(self, ctx):
        return [
            MemoryTypeSchema(
                memory_type="zexus_events",
                description="Events",
                directory="viking://user/{user_space}/memories/events",
                filename_template="{event_name}.md",
                fields=[],
            )
        ]

    def get_tools(self):
        return []

    def get_extract_context(self):
        return MagicMock()

    def get_output_language(self):
        return "id"

    def instruction(self):
        return "Extract memory operations."

    async def prefetch(self):
        return []


def _resolved(ops):
    return ResolvedOperations(upsert_operations=list(ops), delete_file_contents=[], errors=[])


async def test_the_carried_operations_come_back():
    vlm = MagicMock()
    vlm.model = "test-model"
    vlm.get_completion_async = AsyncMock(return_value="{}")
    loop = ExtractLoop(
        vlm=vlm,
        viking_fs=MagicMock(),
        context_provider=_ContextProvider(),
        max_iterations=1,
    )
    loop.resolve_operations = AsyncMock(
        side_effect=[(_resolved(GOOD + [BROKEN]), []), (_resolved([REPAIRED]), [])]
    )
    loop._check_unread_existing_files = AsyncMock(return_value={})

    async def _validate(ops):
        if len(ops.upsert_operations) > 1 and BROKEN in ops.upsert_operations:
            return [
                {
                    "uri": "viking://u/c1.md",
                    "page_id": 1,
                    "field": "what",
                    "search": "x",
                    "found_in_other_uris": [],
                }
            ]
        return []

    loop._validate_patch_operations = _validate
    loop.finalize_operations = AsyncMock()
    config = SimpleNamespace(
        memory=SimpleNamespace(link_enabled=False, extraction_output_format="json")
    )

    with patch(
        "openviking.session.memory.extract_loop.get_openviking_config", return_value=config
    ):
        ops, _tools = await loop.run()

    assert loop.resolve_operations.await_count == 2
    targets = sorted(o.uris[0] for o in ops.upsert_operations)
    assert targets == ["viking://u/c1.md", "viking://u/e1.md", "viking://u/e2.md"]
    assert any(o is REPAIRED for o in ops.upsert_operations)
    assert not any(o is BROKEN for o in ops.upsert_operations)
