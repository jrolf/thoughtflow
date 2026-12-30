"""
Unit tests for the ThoughtFlow MEMORY class.

The MEMORY class is the event-sourced state container at the heart of ThoughtFlow.
It manages:
- Messages (user, assistant, system) with channel tracking
- Logs (internal events)
- Reflections (agent reasoning)
- Variables (with full history)
- Objects (compressed large data)

All state is stored as events, enabling full replayability and cloud sync.
"""

from __future__ import annotations

import json
import pytest

from thoughtflow import MEMORY
from thoughtflow._util import EventStamp, VAR_DELETED


# ============================================================================
# Initialization Tests
# ============================================================================


class TestMemoryInitialization:
    """
    Tests for MEMORY initialization and basic properties.
    """

    def test_creates_unique_id(self):
        """
        Each MEMORY instance must have a unique ID.
        
        The ID is used to identify memory instances for cloud sync,
        debugging, and tracing. It must be unique across instances.
        
        Remove this test if: We change ID generation strategy.
        """
        mem1 = MEMORY()
        mem2 = MEMORY()
        assert mem1.id != mem2.id

    def test_starts_with_empty_state(self):
        """
        New MEMORY instances must start with empty state.
        
        All collections (events, vars, objects, indexes) should be empty.
        
        Remove this test if: We add default initial state.
        """
        mem = MEMORY()
        assert len(mem.events) == 0
        assert len(mem.vars) == 0
        assert len(mem.objects) == 0
        assert len(mem.idx_msgs) == 0
        assert len(mem.idx_logs) == 0
        assert len(mem.idx_refs) == 0
        assert len(mem.idx_all) == 0

    def test_has_valid_roles_set(self):
        """
        MEMORY must have a set of valid message roles defined.
        
        This prevents typos and ensures consistent role usage.
        
        Remove this test if: We remove role validation.
        """
        mem = MEMORY()
        assert 'user' in mem.valid_roles
        assert 'assistant' in mem.valid_roles
        assert 'system' in mem.valid_roles

    def test_has_valid_channels_set(self):
        """
        MEMORY must have a set of valid communication channels defined.
        
        Channels track where messages originate (webapp, ios, telegram, etc.).
        
        Remove this test if: We remove channel validation.
        """
        mem = MEMORY()
        assert 'webapp' in mem.valid_channels
        assert 'telegram' in mem.valid_channels
        assert 'unknown' in mem.valid_channels


# ============================================================================
# Message Operation Tests
# ============================================================================


class TestMessageOperations:
    """
    Tests for message-related MEMORY operations.
    """

    def test_add_msg_stores_message(self, memory):
        """
        add_msg must store a message that can be retrieved.
        
        Messages are the primary data in conversational systems.
        They must be reliably stored and retrieved.
        
        Remove this test if: We change the message API.
        """
        memory.add_msg('user', 'Hello!', channel='webapp')
        msgs = memory.get_msgs()
        
        assert len(msgs) == 1
        assert msgs[0]['content'] == 'Hello!'
        assert msgs[0]['role'] == 'user'

    def test_add_msg_validates_role(self, memory):
        """
        add_msg must reject invalid roles.
        
        Invalid roles could cause issues with LLM APIs that expect
        specific role values.
        
        Remove this test if: We remove role validation.
        """
        with pytest.raises(ValueError, match="Invalid role"):
            memory.add_msg('invalid_role', 'Content', channel='webapp')

    def test_add_msg_validates_channel(self, memory):
        """
        add_msg must reject invalid channels.
        
        Invalid channels could cause issues with analytics and routing.
        
        Remove this test if: We remove channel validation.
        """
        with pytest.raises(ValueError, match="Invalid channel"):
            memory.add_msg('user', 'Content', channel='invalid_channel')

    def test_add_msg_tracks_channel(self, memory):
        """
        add_msg must store the channel with the message.
        
        Channels enable omni-directional communication tracking.
        
        Remove this test if: We remove channel support.
        """
        memory.add_msg('user', 'Hello!', channel='telegram')
        msgs = memory.get_msgs()
        
        assert msgs[0]['channel'] == 'telegram'

    def test_get_msgs_returns_chronological_order(self, memory):
        """
        get_msgs must return messages in chronological order.
        
        Order is critical for conversation reconstruction.
        Note: A small delay is needed between messages to ensure
        timestamp-based ordering works correctly.
        
        Remove this test if: We change ordering behavior.
        """
        import time
        memory.add_msg('user', 'First', channel='webapp')
        time.sleep(0.001)  # Ensure distinct timestamps
        memory.add_msg('user', 'Second', channel='webapp')
        time.sleep(0.001)
        memory.add_msg('user', 'Third', channel='webapp')
        
        msgs = memory.get_msgs()
        contents = [m['content'] for m in msgs]
        
        assert contents == ['First', 'Second', 'Third']

    def test_get_msgs_filters_by_role(self, memory):
        """
        get_msgs must filter by role when include parameter is used.
        
        This enables selective message retrieval for different contexts.
        
        Remove this test if: We remove role filtering.
        """
        memory.add_msg('user', 'User message', channel='webapp')
        memory.add_msg('assistant', 'Assistant message', channel='webapp')
        memory.add_msg('system', 'System message', channel='webapp')
        
        user_msgs = memory.get_msgs(include=['user'])
        
        assert len(user_msgs) == 1
        assert user_msgs[0]['role'] == 'user'

    def test_get_msgs_filters_by_channel(self, memory):
        """
        get_msgs must filter by channel when channel parameter is used.
        
        This enables retrieving messages from specific sources.
        
        Remove this test if: We remove channel filtering.
        """
        memory.add_msg('user', 'Webapp message', channel='webapp')
        memory.add_msg('user', 'Telegram message', channel='telegram')
        
        webapp_msgs = memory.get_msgs(channel='webapp')
        
        assert len(webapp_msgs) == 1
        assert webapp_msgs[0]['channel'] == 'webapp'

    def test_get_msgs_respects_limit(self, memory):
        """
        get_msgs must respect the limit parameter.
        
        Limiting results is important for performance and context windows.
        
        Remove this test if: We remove limit support.
        """
        import time
        for i in range(10):
            memory.add_msg('user', f'Message {i}', channel='webapp')
            time.sleep(0.001)  # Ensure distinct timestamps for ordering
        
        msgs = memory.get_msgs(limit=3)
        
        assert len(msgs) == 3
        # Should return the last 3 (most recent)
        assert msgs[-1]['content'] == 'Message 9'

    def test_last_user_msg_returns_full_event(self, memory):
        """
        last_user_msg must return the full event dict by default.
        
        This follows the event-sourced pattern where events are dicts.
        
        Remove this test if: We change return type.
        """
        import time
        memory.add_msg('user', 'First', channel='webapp')
        time.sleep(0.001)  # Ensure distinct timestamps for ordering
        memory.add_msg('user', 'Last', channel='webapp')
        
        result = memory.last_user_msg()
        assert isinstance(result, dict)
        assert result['content'] == 'Last'
        assert result['role'] == 'user'

    def test_last_user_msg_content_only(self, memory):
        """
        last_user_msg(content_only=True) must return just the content string.
        
        This is a convenience for prompt templates.
        
        Remove this test if: We remove content_only option.
        """
        memory.add_msg('user', 'Test message', channel='webapp')
        
        assert memory.last_user_msg(content_only=True) == 'Test message'

    def test_last_asst_msg_returns_full_event(self, memory):
        """
        last_asst_msg must return the full event dict by default.
        
        This follows the event-sourced pattern where events are dicts.
        
        Remove this test if: We change return type.
        """
        import time
        memory.add_msg('assistant', 'First response', channel='webapp')
        time.sleep(0.001)  # Ensure distinct timestamps for ordering
        memory.add_msg('assistant', 'Last response', channel='webapp')
        
        result = memory.last_asst_msg()
        assert isinstance(result, dict)
        assert result['content'] == 'Last response'
        assert result['role'] == 'assistant'

    def test_last_asst_msg_content_only(self, memory):
        """
        last_asst_msg(content_only=True) must return just the content string.
        
        This is a convenience for prompt templates.
        
        Remove this test if: We remove content_only option.
        """
        memory.add_msg('assistant', 'Test response', channel='webapp')
        
        assert memory.last_asst_msg(content_only=True) == 'Test response'

    def test_last_user_msg_returns_none_if_none(self, memory):
        """
        last_user_msg must return None if no user messages exist.
        
        Remove this test if: We change empty behavior.
        """
        assert memory.last_user_msg() is None

    def test_last_user_msg_content_only_returns_empty_if_none(self, memory):
        """
        last_user_msg(content_only=True) must return empty string if no messages.
        
        This prevents None-related errors in prompt templates.
        
        Remove this test if: We change empty behavior.
        """
        assert memory.last_user_msg(content_only=True) == ''


class TestResultMessageOperations:
    """Tests for result-role message accessors."""

    def test_last_result_msg_returns_full_event(self, memory):
        """last_result_msg must return the full event dict by default."""
        import time
        memory.add_msg('result', 'First result')
        time.sleep(0.001)  # Ensure distinct timestamps for ordering
        memory.add_msg('result', 'Last result')

        result = memory.last_result_msg()
        assert isinstance(result, dict)
        assert result['content'] == 'Last result'
        assert result['role'] == 'result'

    def test_last_result_msg_content_only(self, memory):
        """last_result_msg(content_only=True) must return just the content string."""
        memory.add_msg('result', 'Tool output')

        assert memory.last_result_msg(content_only=True) == 'Tool output'

    def test_last_result_msg_returns_none_if_none(self, memory):
        """last_result_msg must return None if no result messages exist."""
        assert memory.last_result_msg() is None

    def test_last_result_msg_content_only_returns_empty_if_none(self, memory):
        """last_result_msg(content_only=True) must return empty string if no messages."""
        assert memory.last_result_msg(content_only=True) == ''


class TestMessageMetadata:
    """Tests for per-message metadata on MEMORY events."""

    def test_add_msg_stores_metadata(self, memory):
        """add_msg must persist optional metadata on the stored event."""
        memory.add_msg(
            'system',
            'RAG context',
            channel='webapp',
            metadata={'internal': True, 'source': 'rag'},
        )

        msgs = memory.get_msgs()
        assert msgs[0]['metadata'] == {'internal': True, 'source': 'rag'}

    def test_add_msg_omits_empty_metadata(self, memory):
        """add_msg must not add a metadata key when metadata is omitted."""
        memory.add_msg('user', 'Hello', channel='webapp')

        assert 'metadata' not in memory.get_msgs()[0]

    def test_add_msg_rejects_non_dict_metadata(self, memory):
        """add_msg must reject non-dict metadata values."""
        with pytest.raises(ValueError, match='metadata must be a dict'):
            memory.add_msg('user', 'Hello', channel='webapp', metadata='bad')

    def test_get_msgs_exclude_metadata(self, memory):
        """get_msgs(exclude_metadata=...) must hide tagged internal messages."""
        memory.add_msg('user', 'Visible question', channel='webapp')
        memory.add_msg(
            'system',
            'Hidden RAG context',
            channel='webapp',
            metadata={'internal': True},
        )
        memory.add_msg('assistant', 'Visible answer', channel='webapp')

        visible = memory.get_msgs(exclude_metadata={'internal': True})
        contents = [msg['content'] for msg in visible]

        assert contents == ['Visible question', 'Visible answer']

    def test_get_msgs_metadata_filter(self, memory):
        """get_msgs(metadata_filter=...) must keep only matching messages."""
        memory.add_msg('system', 'Public system prompt', channel='webapp')
        memory.add_msg(
            'system',
            'Hidden RAG context',
            channel='webapp',
            metadata={'internal': True},
        )

        internal = memory.get_msgs(metadata_filter={'internal': True})
        assert len(internal) == 1
        assert internal[0]['content'] == 'Hidden RAG context'


class TestLlmViewAugments:
    """Tests for optional LLM-view augmentation (issue #15)."""

    def test_add_augment_stores_metadata(self, memory):
        """add_augment must tag events for optional LLM-view merging."""
        memory.add_augment(
            'Retrieved context',
            metadata={'internal': True, 'source': 'rag'},
        )

        msgs = memory.get_msgs()
        assert msgs[0]['metadata'] == {
            'internal': True,
            'source': 'rag',
            'augments': 'last_user',
        }

    def test_get_llm_msgs_default_matches_separate_messages(self, memory):
        """get_llm_msgs() must forward stored messages without merging."""
        memory.add_msg('user', 'Question?', channel='webapp')
        memory.add_augment('RAG context', metadata={'internal': True})

        llm_msgs = memory.get_llm_msgs()
        stored = memory.get_msgs()

        assert len(llm_msgs) == len(stored)
        assert llm_msgs[0]['content'] == 'Question?'
        assert llm_msgs[1]['content'] == 'RAG context'

    def test_get_llm_msgs_merge_augments_into_user_turn(self, memory):
        """merge_augments must fold augment events into the preceding user turn."""
        memory.add_msg('user', 'Question?', channel='webapp')
        memory.add_augment('RAG context', metadata={'internal': True})

        merged = memory.get_llm_msgs(merge_augments=True)

        assert len(merged) == 1
        assert merged[0]['role'] == 'user'
        assert merged[0]['content'] == 'RAG context\n\nQuestion?'

    def test_get_llm_msgs_merge_is_per_turn(self, memory):
        """Augments must attach to the user message on the same turn only."""
        import time

        memory.add_msg('user', 'Turn one', channel='webapp')
        time.sleep(0.001)
        memory.add_augment('Context one')
        time.sleep(0.001)
        memory.add_msg('assistant', 'Answer one', channel='webapp')
        time.sleep(0.001)
        memory.add_msg('user', 'Turn two', channel='webapp')
        time.sleep(0.001)
        memory.add_augment('Context two')

        merged = memory.get_llm_msgs(merge_augments=True)
        user_contents = [msg['content'] for msg in merged if msg['role'] == 'user']

        assert user_contents == [
            'Context one\n\nTurn one',
            'Context two\n\nTurn two',
        ]
        assert any(msg['content'] == 'Answer one' for msg in merged if msg['role'] == 'assistant')

    def test_get_msgs_unchanged_when_merge_enabled_elsewhere(self, memory):
        """get_msgs must still return separate stored events."""
        memory.add_msg('user', 'Question?', channel='webapp')
        memory.add_augment('RAG context', metadata={'internal': True})

        memory.get_llm_msgs(merge_augments=True)
        stored = memory.get_msgs()

        assert len(stored) == 2
        assert stored[1]['content'] == 'RAG context'

    def test_exclude_metadata_still_hides_augment_events(self, memory):
        """UI filtering must still hide augment events from visible history."""
        memory.add_msg('user', 'Visible question', channel='webapp')
        memory.add_augment('Hidden RAG context', metadata={'internal': True})

        visible = memory.get_msgs(exclude_metadata={'internal': True})
        contents = [msg['content'] for msg in visible]

        assert contents == ['Visible question']

    def test_tool_role_and_structured_tool_fields_roundtrip_and_openai_projection(self, memory):
        """Issue #35: MEMORY stores native assistant tool_calls + tool results and projects OpenAI format."""
        memory.add_msg('user', 'Read a.py', channel='api')
        memory.add_msg(
            'assistant',
            '',
            channel='api',
            tool_calls=[{'id': 'call_1', 'name': 'read', 'arguments': {'path': 'a.py'}}],
        )
        memory.add_msg('tool', '{"text": "print(1)"}', channel='api', tool_call_id='call_1', name='read')
        memory.add_msg('query', 'internal scratch query', channel='api')
        memory.add_msg('assistant', 'File prints 1.', channel='api')

        # Raw projection preserves structured fields
        raw = memory.get_llm_msgs()
        assert raw[1]['tool_calls'][0]['name'] == 'read'
        assert raw[2]['role'] == 'tool'
        assert raw[2]['tool_call_id'] == 'call_1'

        # OpenAI projection drops non-OpenAI roles ('query') and formats wire tool_calls
        openai_msgs = memory.get_llm_msgs(format='openai')
        assert [m['role'] for m in openai_msgs] == ['user', 'assistant', 'tool', 'assistant']
        assert openai_msgs[1]['tool_calls'] == [{
            'id': 'call_1',
            'type': 'function',
            'function': {'name': 'read', 'arguments': '{"path": "a.py"}'},
        }]
        assert openai_msgs[2] == {
            'role': 'tool',
            'content': '{"text": "print(1)"}',
            'tool_call_id': 'call_1',
            'name': 'read',
        }

        # JSON serialization round-trip preserves structured tool fields
        restored = MEMORY.from_json(memory.to_json())
        assert restored.get_llm_msgs(format='openai') == openai_msgs

    def test_tool_message_validation_guards(self, memory):
        """Issue #35: tool role requires tool_call_id; tool_calls requires assistant role."""
        with pytest.raises(ValueError, match="tool_call_id"):
            memory.add_msg('tool', 'output without id')
        with pytest.raises(ValueError, match="only valid on 'assistant'"):
            memory.add_msg('user', 'hi', tool_calls=[{'id': 'c1', 'name': 'x', 'arguments': {}}])


class TestWireToolCallArguments:
    """Issue #84: truncated tool-call arguments must not go back to the provider as invalid JSON."""

    def test_truncated_raw_arguments_are_sent_as_empty_object(self, memory):
        """The issue repro: a cut-off write keeps the raw text in MEMORY and sends '{}' on the wire."""
        truncated = '{"path": "a.py", "content": "def f('
        memory.add_msg('user', 'go')
        memory.add_msg('assistant', '', tool_calls=[{
            'id': 'c1',
            'name': 'write',
            'arguments': {},
            'raw_arguments': truncated,
            'arguments_error': 'Arguments are not valid JSON',
        }])
        memory.add_msg('tool', 'Error: invalid arguments', tool_call_id='c1', name='write')

        wire = memory.get_llm_msgs(format='openai')
        args = wire[1]['tool_calls'][0]['function']['arguments']
        assert args == '{}'
        assert json.loads(args) == {}

        stored = memory.get_msgs(include=['assistant'])[0]['tool_calls'][0]
        assert stored['raw_arguments'] == truncated
        assert stored['arguments_error'] == 'Arguments are not valid JSON'

    def test_valid_raw_arguments_keep_original_spacing(self, memory):
        """A well-formed raw_arguments string is sent unchanged, including unusual spacing."""
        raw = '{ "path" : "a.py" }'
        memory.add_msg('assistant', '', tool_calls=[{
            'id': 'c1',
            'name': 'read',
            'arguments': {'path': 'a.py'},
            'raw_arguments': raw,
            'arguments_error': None,
        }])
        wire = memory.get_llm_msgs(format='openai')
        assert wire[0]['tool_calls'][0]['function']['arguments'] == raw

    def test_wire_format_truncated_arguments_are_sent_as_empty_object(self, memory):
        """Imported transcripts that already use the OpenAI function shape get the same guard."""
        memory.add_msg('assistant', '', tool_calls=[{
            'id': 'c1',
            'type': 'function',
            'function': {
                'name': 'write',
                'arguments': '{"path": "a.py", "content": "def f(',
            },
        }])
        wire = memory.get_llm_msgs(format='openai')
        args = wire[0]['tool_calls'][0]['function']['arguments']
        assert args == '{}'
        assert json.loads(args) == {}


# ============================================================================
# Log Operation Tests
# ============================================================================


class TestLogOperations:
    """
    Tests for log-related MEMORY operations.
    """

    def test_add_log_stores_entry(self, memory):
        """
        add_log must store a log entry that can be retrieved.
        
        Logs track internal events and debugging information.
        
        Remove this test if: We change the logging API.
        """
        memory.add_log('Something happened')
        logs = memory.get_logs()
        
        assert len(logs) == 1
        assert logs[0]['content'] == 'Something happened'

    def test_get_logs_returns_chronological_order(self, memory):
        """
        get_logs must return logs in chronological order.
        
        Order is important for debugging and audit trails.
        
        Remove this test if: We change ordering behavior.
        """
        import time
        memory.add_log('First')
        time.sleep(0.001)  # Ensure distinct timestamps for ordering
        memory.add_log('Second')
        time.sleep(0.001)
        memory.add_log('Third')
        
        logs = memory.get_logs()
        contents = [l['content'] for l in logs]
        
        assert contents == ['First', 'Second', 'Third']

    def test_get_logs_respects_limit(self, memory):
        """
        get_logs must respect the limit parameter.
        
        Limiting results is important for performance.
        
        Remove this test if: We remove limit support.
        """
        for i in range(10):
            memory.add_log(f'Log {i}')
        
        logs = memory.get_logs(limit=3)
        
        assert len(logs) == 3

    def test_last_log_msg_returns_full_event(self, memory):
        """
        last_log_msg must return the full event dict by default.
        
        This follows the event-sourced pattern where events are dicts.
        
        Remove this test if: We change return type.
        """
        memory.add_log('First log')
        memory.add_log('Last log')
        
        result = memory.last_log_msg()
        assert isinstance(result, dict)
        assert result['content'] == 'Last log'

    def test_last_log_msg_content_only(self, memory):
        """
        last_log_msg(content_only=True) must return just the content string.
        
        This is a convenience method for debugging.
        
        Remove this test if: We remove content_only option.
        """
        memory.add_log('Test log')
        
        assert memory.last_log_msg(content_only=True) == 'Test log'


# ============================================================================
# Reflection Operation Tests
# ============================================================================


class TestReflectionOperations:
    """
    Tests for reflection-related MEMORY operations.
    """

    def test_add_ref_stores_reflection(self, memory):
        """
        add_ref must store a reflection that can be retrieved.
        
        Reflections capture agent reasoning and self-analysis.
        
        Remove this test if: We change the reflection API.
        """
        memory.add_ref('I notice the user is frustrated')
        refs = memory.get_refs()
        
        assert len(refs) == 1
        assert refs[0]['content'] == 'I notice the user is frustrated'

    def test_get_refs_returns_chronological_order(self, memory):
        """
        get_refs must return reflections in chronological order.
        
        Order shows the progression of agent reasoning.
        
        Remove this test if: We change ordering behavior.
        """
        import time
        memory.add_ref('First thought')
        time.sleep(0.001)  # Ensure distinct timestamps for ordering
        memory.add_ref('Second thought')
        
        refs = memory.get_refs()
        contents = [r['content'] for r in refs]
        
        assert contents == ['First thought', 'Second thought']

    def test_get_refs_respects_limit(self, memory):
        """
        get_refs must respect the limit parameter.
        
        Limiting results is important for performance.
        
        Remove this test if: We remove limit support.
        """
        for i in range(10):
            memory.add_ref(f'Reflection {i}')
        
        refs = memory.get_refs(limit=3)
        
        assert len(refs) == 3


# ============================================================================
# Variable Operation Tests
# ============================================================================


class TestVariableOperations:
    """
    Tests for variable-related MEMORY operations.
    
    Variables in MEMORY maintain full history - each change is recorded
    with a timestamp. This enables audit trails and undo operations.
    """

    def test_set_var_stores_value(self, memory):
        """
        set_var must store a value that can be retrieved.
        
        Variables store computed values and state.
        
        Remove this test if: We change the variable API.
        """
        memory.set_var('counter', 42)
        assert memory.get_var('counter') == 42

    def test_set_var_appends_to_history(self, memory):
        """
        set_var must append to history, not overwrite.
        
        This is the core event-sourcing principle - all changes are recorded.
        
        Remove this test if: We abandon event-sourcing for variables.
        """
        memory.set_var('counter', 1)
        memory.set_var('counter', 2)
        memory.set_var('counter', 3)
        
        history = memory.get_var_history('counter')
        
        assert len(history) == 3
        values = [h[1] for h in history]
        assert values == [1, 2, 3]

    def test_get_var_returns_latest_value(self, memory):
        """
        get_var must return the most recent value.
        
        Despite storing full history, get_var returns only the latest.
        
        Remove this test if: We change get_var behavior.
        """
        memory.set_var('name', 'Alice')
        memory.set_var('name', 'Bob')
        memory.set_var('name', 'Charlie')
        
        assert memory.get_var('name') == 'Charlie'

    def test_get_var_returns_none_for_missing(self, memory):
        """
        get_var must return None for non-existent variables.
        
        This prevents KeyError exceptions in common use cases.
        
        Remove this test if: We change missing variable behavior.
        """
        assert memory.get_var('nonexistent') is None

    def test_del_var_marks_as_deleted(self, memory):
        """
        del_var must mark the variable as deleted using tombstone.
        
        Deletion preserves history for audit trails.
        
        Remove this test if: We implement hard deletion.
        """
        memory.set_var('temp', 'value')
        memory.del_var('temp')
        
        assert memory.get_var('temp') is None
        assert memory.is_var_deleted('temp') is True

    def test_del_var_preserves_history(self, memory):
        """
        del_var must preserve all historical values.
        
        The deletion marker is appended to history, not a replacement.
        
        Remove this test if: We implement hard deletion.
        """
        memory.set_var('data', 'first')
        memory.set_var('data', 'second')
        memory.del_var('data')
        
        history = memory.get_var_history('data')
        
        assert len(history) == 3
        assert history[0][1] == 'first'
        assert history[1][1] == 'second'
        assert history[2][1] is VAR_DELETED

    def test_set_var_after_deletion_reanimates(self, memory):
        """
        set_var after deletion must "reanimate" the variable.
        
        Variables can be deleted and re-created.
        
        Remove this test if: We prevent reanimation.
        """
        memory.set_var('temp', 'original')
        memory.del_var('temp')
        memory.set_var('temp', 'reanimated')
        
        assert memory.get_var('temp') == 'reanimated'
        assert memory.is_var_deleted('temp') is False

    def test_del_var_raises_for_nonexistent(self, memory):
        """
        del_var must raise KeyError for non-existent variables.
        
        This prevents silent failures when deleting wrong variables.
        
        Remove this test if: We change error behavior.
        """
        with pytest.raises(KeyError):
            memory.del_var('nonexistent')

    def test_get_all_vars_returns_current_values(self, memory):
        """
        get_all_vars must return dict of all current non-deleted values.
        
        This is useful for bulk variable access.
        
        Remove this test if: We remove this convenience method.
        """
        memory.set_var('a', 1)
        memory.set_var('b', 2)
        memory.set_var('c', 3)
        memory.del_var('b')
        
        all_vars = memory.get_all_vars()
        
        assert all_vars == {'a': 1, 'c': 3}

    def test_set_var_with_description(self, memory):
        """
        set_var must store descriptions separately from values.
        
        Descriptions help document what variables are for.
        
        Remove this test if: We remove description support.
        """
        memory.set_var('user_id', '12345', desc='Unique user identifier')
        
        desc = memory.get_var_desc('user_id')
        assert 'identifier' in desc.lower()

    def test_description_persists_across_updates(self, memory):
        """
        Variable description must persist even when value changes.
        
        Descriptions are updated separately from values.
        
        Remove this test if: We change description behavior.
        """
        memory.set_var('count', 1, desc='Running counter')
        memory.set_var('count', 2)  # No desc update
        memory.set_var('count', 3)
        
        desc = memory.get_var_desc('count')
        assert 'counter' in desc.lower()

    def test_var_history_includes_stamps(self, memory):
        """
        Variable history must include event stamps for each change.
        
        Stamps enable precise timing of variable changes.
        
        Remove this test if: We change history format.
        """
        memory.set_var('x', 1)
        memory.set_var('x', 2)
        
        history = memory.get_var_history('x')
        
        for stamp, value in history:
            assert len(stamp) == 16  # EventStamp format

    def test_large_values_auto_convert_to_objects(self, memory):
        """
        Large variable values must auto-convert to compressed objects.
        
        This prevents memory bloat from large values.
        
        Remove this test if: We remove auto-compression.
        """
        large_data = 'x' * 20000  # Exceeds default 10KB threshold
        memory.set_var('big', large_data)
        
        # Value should still be retrievable
        assert memory.get_var('big') == large_data
        
        # But internally stored as reference
        raw_value = memory.get_var('big', resolve_refs=False)
        assert '_obj_ref' in raw_value


# ============================================================================
# Object Storage Tests
# ============================================================================


class TestObjectStorage:
    """
    Tests for object storage operations in MEMORY.
    
    Objects provide compressed storage for large data that would
    bloat the event stream.
    """

    def test_set_obj_returns_stamp(self, memory):
        """
        set_obj must return the stamp of the stored object.
        
        The stamp can be used for direct retrieval later.
        
        Remove this test if: We change the object API.
        """
        stamp = memory.set_obj("Large data here")
        
        assert len(stamp) == 16
        assert isinstance(stamp, str)

    def test_get_obj_retrieves_data(self, memory):
        """
        get_obj must retrieve and decompress the stored data.
        
        Data should survive the compress/decompress roundtrip.
        
        Remove this test if: We change the object API.
        """
        original = {'key': 'value', 'numbers': [1, 2, 3]}
        stamp = memory.set_obj(original)
        
        retrieved = memory.get_obj(stamp)
        
        assert retrieved == original

    def test_set_obj_with_name_creates_var_reference(self, memory):
        """
        set_obj with name must create a variable pointing to the object.
        
        This enables both direct stamp access and variable access.
        
        Remove this test if: We remove named object support.
        """
        data = "Large binary data here"
        memory.set_obj(data, name='document', desc='A large document')
        
        # Should be accessible via variable
        assert memory.get_var('document') == data

    def test_get_obj_returns_none_for_missing(self, memory):
        """
        get_obj must return None for non-existent stamps.
        
        This prevents KeyError exceptions.
        
        Remove this test if: We change error behavior.
        """
        assert memory.get_obj('nonexistent_stamp') is None

    def test_get_obj_info_returns_metadata(self, memory):
        """
        get_obj_info must return metadata without decompressing.
        
        This enables checking object properties efficiently.
        
        Remove this test if: We remove metadata access.
        """
        data = "x" * 10000
        stamp = memory.set_obj(data)
        
        info = memory.get_obj_info(stamp)
        
        assert 'size_original' in info
        assert 'size_compressed' in info
        assert 'compression_ratio' in info
        assert info['size_original'] == len(data)

    def test_objects_are_compressed(self, memory):
        """
        Stored objects must be compressed to save space.
        
        Compression is especially important for repetitive data.
        
        Remove this test if: We remove compression.
        """
        data = "x" * 10000
        stamp = memory.set_obj(data)
        
        info = memory.get_obj_info(stamp)
        
        assert info['size_compressed'] < info['size_original']


# ============================================================================
# Serialization Tests
# ============================================================================


class TestSerialization:
    """
    Tests for MEMORY serialization and deserialization.
    
    MEMORY must support full state export/import for persistence
    and cloud sync.
    """

    def test_snapshot_captures_state(self, populated_memory):
        """
        snapshot must capture complete memory state.
        
        The snapshot should include all events and objects.
        
        Remove this test if: We change snapshot format.
        """
        snapshot = populated_memory.snapshot()
        
        assert 'id' in snapshot
        assert 'events' in snapshot
        assert 'objects' in snapshot
        assert len(snapshot['events']) > 0

    def test_from_events_rehydrates_messages(self, memory):
        """
        from_events must restore messages from event list.
        
        This is the core event-sourcing rehydration.
        
        Remove this test if: We abandon event-sourcing.
        """
        memory.add_msg('user', 'Hello', channel='webapp')
        memory.add_msg('assistant', 'Hi there', channel='webapp')
        
        events = list(memory.events.values())
        restored = MEMORY.from_events(events)
        
        assert len(restored.get_msgs()) == 2
        assert restored.last_user_msg(content_only=True) == 'Hello'

    def test_from_events_rehydrates_variables(self, memory):
        """
        from_events must restore variables from event list.
        
        Variable history must be fully reconstructed.
        
        Remove this test if: We abandon event-sourcing.
        """
        memory.set_var('count', 1)
        memory.set_var('count', 2)
        memory.set_var('count', 3)
        
        events = list(memory.events.values())
        restored = MEMORY.from_events(events)
        
        assert restored.get_var('count') == 3
        assert len(restored.get_var_history('count')) == 3

    def test_from_events_preserves_id(self, memory):
        """
        from_events must preserve the original memory ID.
        
        This enables identifying the same memory across rehydrations.
        
        Remove this test if: We change ID handling.
        """
        original_id = memory.id
        memory.add_msg('user', 'Test', channel='webapp')
        
        events = list(memory.events.values())
        restored = MEMORY.from_events(events, memory_id=original_id)
        
        assert restored.id == original_id

    def test_to_json_creates_valid_json(self, populated_memory):
        """
        to_json must create valid JSON string.
        
        The output must be parseable by standard JSON parser.
        
        Remove this test if: We remove JSON export.
        """
        json_str = populated_memory.to_json()
        
        # Should not raise
        data = json.loads(json_str)
        assert 'id' in data
        assert 'events' in data

    def test_from_json_roundtrip(self, memory):
        """
        to_json + from_json must roundtrip memory state.
        
        State exported to JSON and imported back must be equivalent.
        
        Remove this test if: We remove JSON serialization.
        """
        memory.add_msg('user', 'Test message', channel='webapp')
        memory.set_var('name', 'Alice')
        
        json_str = memory.to_json()
        restored = MEMORY.from_json(json_str)
        
        assert restored.last_user_msg(content_only=True) == 'Test message'
        assert restored.get_var('name') == 'Alice'

    def test_save_load_roundtrip(self, memory, temp_file):
        """
        save + load must roundtrip memory state via file.
        
        State saved to file and loaded back must be equivalent.
        
        Remove this test if: We remove file persistence.
        """
        memory.add_msg('user', 'Hello', channel='webapp')
        memory.set_var('counter', 42)
        
        memory.save(str(temp_file))
        
        restored = MEMORY()
        restored.load(str(temp_file))
        
        assert restored.last_user_msg(content_only=True) == 'Hello'
        assert restored.get_var('counter') == 42

    def test_copy_creates_independent_instance(self, memory):
        """
        copy must create a deep copy that is independent.
        
        Changes to the copy must not affect the original.
        
        Remove this test if: We remove copy method.
        """
        memory.set_var('x', 1)
        
        copy = memory.copy()
        copy.set_var('x', 2)
        
        assert memory.get_var('x') == 1
        assert copy.get_var('x') == 2

    def test_copy_preserves_messages_and_indexes(self, memory):
        """
        copy must preserve message history and keep indexes independent.
        
        Remove this test if: We remove copy method.
        """
        memory.add_msg('user', 'Original message', channel='webapp')
        
        duplicate = memory.copy()
        duplicate.add_msg('assistant', 'Only in the copy', channel='webapp')
        
        assert duplicate.last_user_msg(content_only=True) == 'Original message'
        assert len(memory.get_msgs()) == 1
        assert len(duplicate.get_msgs()) == 2


# ============================================================================
# Prepare Context Tests
# ============================================================================


class TestPrepareContext:
    """
    Tests for prepare_context method.
    
    prepare_context prepares messages for LLM input with smart
    truncation to fit context windows.
    """

    def test_returns_messages_for_llm(self, populated_memory):
        """
        prepare_context must return messages suitable for LLM API.
        
        Each message should have role and content.
        
        Remove this test if: We change context preparation.
        """
        context = populated_memory.prepare_context()
        
        assert len(context) > 0
        for msg in context:
            assert 'role' in msg
            assert 'content' in msg

    def test_preserves_recent_messages(self, memory):
        """
        prepare_context must preserve recent messages untruncated.
        
        The most recent messages are most relevant and should be intact.
        
        Remove this test if: We change truncation strategy.
        """
        import time
        # Add many messages with distinct timestamps
        for i in range(10):
            memory.add_msg('user', f'Message {i}', channel='webapp')
            time.sleep(0.001)  # Ensure distinct timestamps for ordering
        
        context = memory.prepare_context(recent_count=3)
        
        # Last few should be untruncated
        assert 'Message 9' in context[-1]['content']

    def test_truncates_old_messages(self, memory):
        """
        prepare_context must truncate old messages beyond recent_count.
        
        Old messages can be truncated to save context space.
        
        Remove this test if: We change truncation strategy.
        """
        # Add a very long old message
        memory.add_msg('user', 'x' * 2000, channel='webapp')
        memory.add_msg('user', 'Recent short message', channel='webapp')
        
        context = memory.prepare_context(
            recent_count=1,
            truncate_threshold=100,
        )
        
        # Old message should be truncated
        old_msg = context[0]['content']
        assert len(old_msg) < 2000

    def test_includes_expansion_marker_in_truncated(self, memory):
        """
        Truncated messages must include an expansion marker.
        
        The marker includes the stamp so the full message can be retrieved.
        
        Remove this test if: We change truncation format.
        """
        memory.add_msg('user', 'x' * 2000, channel='webapp')
        memory.add_msg('user', 'Recent', channel='webapp')
        
        context = memory.prepare_context(
            recent_count=1,
            truncate_threshold=100,
        )
        
        old_msg = context[0]['content']
        assert 'TRUNCATED' in old_msg

    def test_openai_format_returns_compatible_messages(self, populated_memory):
        """
        prepare_context with format='openai' must return OpenAI-compatible messages.
        
        The messages should be directly usable with OpenAI API.
        
        Remove this test if: We remove OpenAI format support.
        """
        context = populated_memory.prepare_context(format='openai')
        
        # Should only have role and content
        for msg in context:
            assert 'role' in msg
            assert 'content' in msg


# ============================================================================
# Render Tests
# ============================================================================


class TestRender:
    """
    Tests for the render method.
    
    render provides flexible output formatting for memory contents.
    """

    def test_render_plain_format(self, populated_memory):
        """
        render with format='plain' must return plain text.
        
        This is suitable for logging and debugging.
        
        Remove this test if: We remove plain format.
        """
        result = populated_memory.render(format='plain')
        
        assert isinstance(result, str)
        assert 'Hello' in result or 'USER' in result

    def test_render_conversation_format(self, populated_memory):
        """
        render with format='conversation' must return LLM-ready text.
        
        This format is optimized for including in prompts.
        
        Remove this test if: We remove conversation format.
        """
        result = populated_memory.render(format='conversation')
        
        assert isinstance(result, str)

    def test_render_json_format(self, populated_memory):
        """
        render with format='json' must return valid JSON.
        
        This enables programmatic access to memory contents.
        
        Remove this test if: We remove JSON format.
        """
        result = populated_memory.render(format='json')
        
        # Should be valid JSON
        data = json.loads(result)
        assert isinstance(data, list)

    def test_render_respects_role_filter(self, memory):
        """
        render must respect role_filter parameter.
        
        This enables selective rendering of specific roles.
        
        Remove this test if: We remove role filtering.
        """
        memory.add_msg('user', 'User says hi', channel='webapp')
        memory.add_msg('assistant', 'Assistant responds', channel='webapp')
        
        result = memory.render(
            format='plain',
            role_filter=['user'],
        )
        
        assert 'User says hi' in result or 'USER' in result
        # Assistant message should not be in filtered output


# ============================================================================
# Get Events Tests
# ============================================================================


class TestGetEvents:
    """
    Tests for the get_events method.
    """

    def test_get_events_returns_all_types(self, memory):
        """
        get_events must return events of all types by default.
        
        This enables full event stream inspection.
        
        Remove this test if: We change get_events behavior.
        """
        memory.add_msg('user', 'Message', channel='webapp')
        memory.add_log('Log entry')
        memory.add_ref('Reflection')
        memory.set_var('x', 1)
        
        events = memory.get_events()
        
        types = {e['type'] for e in events}
        assert 'msg' in types
        assert 'log' in types
        assert 'ref' in types
        assert 'var' in types

    def test_get_events_filters_by_type(self, memory):
        """
        get_events must filter by event_types parameter.
        
        This enables selective event retrieval.
        
        Remove this test if: We remove type filtering.
        """
        memory.add_msg('user', 'Message', channel='webapp')
        memory.add_log('Log entry')
        
        events = memory.get_events(event_types=['msg'])
        
        assert all(e['type'] == 'msg' for e in events)

    def test_get_events_returns_chronological_order(self, memory):
        """
        get_events must return events in insertion order.

        Stamps embed a random component and are not guaranteed to sort
        lexicographically when events are created in the same clock tick.
        """
        memory.add_msg('user', 'First', channel='webapp')
        memory.add_log('Second')
        memory.add_ref('Third')

        events = memory.get_events()
        contents = [e['content'] for e in events]

        assert contents == ['First', 'Second', 'Third']

    def test_get_events_respects_limit(self, memory):
        """
        get_events must respect the limit parameter.
        
        This enables efficient retrieval of recent events.
        
        Remove this test if: We remove limit support.
        """
        for i in range(10):
            memory.add_log(f'Log {i}')
        
        events = memory.get_events(limit=3)
        
        assert len(events) == 3


class TestEmitOperations:
    """
    Tests for typed MEMORY.emit / get_emits lifecycle events.
    """

    def test_emit_stores_typed_event(self, memory):
        """emit must store a machine-readable event retrievable via get_emits."""
        memory.emit("plan_rejected", {"reason": "bad step", "step": 1})

        emits = memory.get_emits()
        assert len(emits) == 1
        assert emits[0]["type"] == "emit"
        assert emits[0]["kind"] == "plan_rejected"
        assert emits[0]["payload"] == {"reason": "bad step", "step": 1}
        assert emits[0]["schema_version"] == 1
        assert "stamp" in emits[0]
        assert "dt_utc" in emits[0]
        assert "dt_bog" in emits[0]

    def test_get_emits_filters_by_kind(self, memory):
        """get_emits(kind=...) must return only matching kinds in order."""
        memory.emit("run_started", {"run_id": "a"})
        memory.emit("plan_rejected", {"reason": "x"})
        memory.emit("run_started", {"run_id": "b"})

        started = memory.get_emits(kind="run_started")
        assert [event["payload"]["run_id"] for event in started] == ["a", "b"]

        rejected = memory.get_emits(kind="plan_rejected")
        assert len(rejected) == 1
        assert rejected[0]["payload"]["reason"] == "x"

    def test_get_emits_respects_limit(self, memory):
        """get_emits(limit=N) must return the most recent N events after filtering."""
        for i in range(5):
            memory.emit("tick", {"n": i})

        recent = memory.get_emits(kind="tick", limit=2)
        assert [event["payload"]["n"] for event in recent] == [3, 4]

    def test_emit_validates_before_mutation(self, memory):
        """Invalid emit calls must raise before changing MEMORY state."""
        with pytest.raises(ValueError, match="non-empty string"):
            memory.emit("", {"x": 1})

        with pytest.raises(ValueError, match="must be a dict"):
            memory.emit("bad", ["not", "a", "dict"])

        with pytest.raises(ValueError, match="JSON-serializable"):
            memory.emit("bad", {"obj": object()})

        with pytest.raises(ValueError, match="schema_version"):
            memory.emit("bad", {"x": 1}, schema_version=0)

        assert len(memory.events) == 0
        assert memory.get_emits() == []

    def test_emit_rejects_whitespace_only_kind(self, memory):
        """emit must reject whitespace-only kinds before storing an event."""
        with pytest.raises(ValueError, match="non-empty string"):
            memory.emit("   \t", {"x": 1})

        assert memory.events == {}

    def test_emit_preserves_original_non_whitespace_kind(self, memory):
        """emit must validate with strip without normalizing the stored kind."""
        kind = "  plan_rejected  "
        memory.emit(kind, {"reason": "bad step"})

        emits = memory.get_emits(kind=kind)
        assert len(emits) == 1
        assert emits[0]["kind"] == kind

    def test_get_emits_validates_kind_filter(self, memory):
        """get_emits must reject an empty kind filter string."""
        memory.emit("ok", {"x": 1})

        with pytest.raises(ValueError, match="non-empty string"):
            memory.get_emits(kind="")

    def test_get_emits_rejects_whitespace_only_kind(self, memory):
        """get_emits must reject a whitespace-only kind filter."""
        memory.emit("ok", {"x": 1})

        with pytest.raises(ValueError, match="non-empty string"):
            memory.get_emits(kind=" \n ")

    def test_emit_deep_copies_payload_on_write(self, memory):
        """Caller mutation after emit must not rewrite stored history."""
        payload = {"items": [1, 2]}
        memory.emit("snapshot", payload)

        payload["items"].append(3)
        payload["extra"] = "added"

        stored = memory.get_emits()[0]["payload"]
        assert stored == {"items": [1, 2]}

    def test_get_emits_returns_independent_event_copies(self, memory):
        """Caller mutation after reading must not rewrite stored history."""
        memory.emit("snapshot", {"items": [1, 2]})

        returned = memory.get_emits()
        returned[0]["payload"]["items"].append(3)

        stored = memory.get_emits()[0]["payload"]
        assert stored == {"items": [1, 2]}

    def test_repeated_emits_same_tick_preserved(self, memory, monkeypatch):
        """Identical emits must retry a colliding stamp instead of overwriting."""
        stamps = iter(["same_stamp", "same_stamp", "unique_stamp"])
        monkeypatch.setattr(
            "thoughtflow.memory.event_stamp",
            lambda doc=None: next(stamps),
        )
        payload = {"same": True}
        memory.emit("duplicate", payload)
        memory.emit("duplicate", payload)

        emits = memory.get_emits(kind="duplicate")
        assert len(emits) == 2
        assert emits[0]["stamp"] != emits[1]["stamp"]

    def test_emits_survive_snapshot_from_events(self, memory):
        """emit events must round-trip through snapshot and from_events."""
        memory.emit("run_started", {"run_id": "r1"})
        memory.add_msg("user", "Hello", channel="webapp")

        snap = memory.snapshot()
        restored = MEMORY.from_events(snap["events"].values(), objects=snap["objects"])

        assert restored.get_emits("run_started")[0]["payload"] == {"run_id": "r1"}
        assert restored.last_user_msg(content_only=True) == "Hello"

    def test_emits_survive_json_roundtrip(self, memory):
        """emit events must round-trip through to_json and from_json."""
        memory.emit("plan_rejected", {"reason": "schema", "step": 2})

        restored = MEMORY.from_json(memory.to_json())
        emits = restored.get_emits("plan_rejected")

        assert len(emits) == 1
        assert emits[0]["payload"] == {"reason": "schema", "step": 2}

    def test_emits_survive_pickle_save_load(self, memory, temp_file):
        """emit events must round-trip through pickle save and load."""
        memory.emit("run_completed", {"run_id": "r1", "status": "ok"})

        memory.save(str(temp_file))
        restored = MEMORY()
        restored.load(str(temp_file))

        assert restored.get_emits("run_completed")[0]["payload"]["status"] == "ok"

    def test_emits_survive_copy(self, memory):
        """copy must preserve emit events independently from the original."""
        memory.emit("checkpoint", {"n": 1})

        duplicate = memory.copy()
        duplicate.emit("checkpoint", {"n": 2})

        assert memory.get_emits()[0]["payload"]["n"] == 1
        assert duplicate.get_emits()[-1]["payload"]["n"] == 2
        assert len(memory.get_emits()) == 1
        assert len(duplicate.get_emits()) == 2

    def test_get_exchanges_unaffected_by_emit(self, memory):
        """emit must not interfere with add_exchange / get_exchanges."""
        memory.emit("run_started", {"run_id": "r1"})
        memory.add_exchange(
            "chat",
            "key123",
            "openai",
            "gpt-4",
            {"messages": []},
            {"content": "hi"},
        )
        memory.emit("run_completed", {"run_id": "r1"})

        exchanges = memory.get_exchanges(kind="chat")
        assert len(exchanges) == 1
        assert exchanges[0]["type"] == "llm"
        assert exchanges[0]["response"] == {"content": "hi"}

        emits = memory.get_emits()
        assert len(emits) == 2
        assert all(event["type"] == "emit" for event in emits)


# ============================================================================
# Causal Event Ordering & Scoped Views
# ============================================================================


class TestCausalOrderingAndScopes:
    """Tests for sub-millisecond from_events ordering, get_llm_msgs filters, and memory.scope()."""

    def test_from_events_unordered_preserves_submillisecond_writes_and_tombstones(self, memory):
        """
        from_events() documents that input order does not matter; reversed tight
        sub-millisecond writes and deletions must still replay in causal order.
        """
        memory.set_var("phase", "step_1")
        memory.set_var("phase", "step_2")
        memory.set_var("phase", "step_3")
        memory.set_var("temp_secret", "ephemeral")
        memory.del_var("temp_secret")

        snap = memory.snapshot()
        shuffled = list(reversed(list(snap["events"].values())))
        restored = MEMORY.from_events(shuffled, memory_id=memory.id, objects=snap["objects"])

        assert restored.get_var("phase") == "step_3"
        assert restored.is_var_deleted("temp_secret") is True
        assert restored.get_var("temp_secret") is None

        # Duplicate ancestor events (e.g. from branch event-list union) are deduplicated cleanly.
        merged_union = MEMORY.from_events(shuffled + list(snap["events"].values()), memory_id=memory.id)
        assert len(merged_union.events) == len(memory.events)
        assert len(merged_union.idx_all) == len(memory.idx_all)
        assert merged_union.get_var("phase") == "step_3"

    def test_get_llm_msgs_supports_channel_and_metadata_filters(self, memory):
        """get_llm_msgs() must forward channel, metadata_filter, and exclude_metadata."""
        memory.add_msg("user", "Public brief", channel="webapp", metadata={"room": "public"})
        memory.add_msg("assistant", "Private counsel note", channel="api", metadata={"room": "private", "internal": True})

        public_only = memory.get_llm_msgs(metadata_filter={"room": "public"})
        non_internal = memory.get_llm_msgs(exclude_metadata={"internal": True})
        webapp_only = memory.get_llm_msgs(channel="webapp")

        assert public_only == [{"role": "user", "content": "Public brief"}]
        assert non_internal == [{"role": "user", "content": "Public brief"}]
        assert webapp_only == [{"role": "user", "content": "Public brief"}]

    def test_scope_isolates_rooms_and_scratchpad_variables_with_thought(self, memory, mock_llm):
        """
        memory.scope() must isolate private room messages and actor scratchpad
        variables ({name}_result) while sharing public_keys and export_keys.
        """
        from thoughtflow import THOUGHT

        memory.set_var("deal_target", "CloudPulse")
        alpha = memory.scope(
            "alpha",
            read_rooms={"public_room", "alpha_board"},
            write_room="alpha_board",
            public_keys={"deal_target"},
            export_keys={"shared_verdict"},
        )
        beta = memory.scope(
            "beta",
            read_rooms={"public_room", "beta_board"},
            write_room="beta_board",
            public_keys={"deal_target"},
        )

        alpha.set_var("ceiling", 78)
        beta.set_var("ceiling", 92)
        alpha.add_msg("user", "ALPHA-SECRET: cap is 78")
        beta.add_msg("user", "BETA-SECRET: cap is 92")

        llm_b = mock_llm(responses=["Bid 90"])
        step = THOUGHT(
            name="bid",
            llm=llm_b,
            prompt="Target={deal_target} ceiling={ceiling} note={last_user_msg}",
        )
        step(beta)
        alpha.set_var("shared_verdict", "ready")

        sent_blob = str(step.last_msgs)
        assert "CloudPulse" in sent_blob
        assert "92" in sent_blob
        assert "ALPHA-SECRET" not in sent_blob
        assert "78" not in sent_blob
        assert beta.get_var("bid_result") == "Bid 90"
        assert "beta__bid_result" in memory.vars
        assert "bid_result" not in memory.vars
        assert memory.get_var("shared_verdict") == "ready"
        assert beta.get_var("ceiling") == 92
        assert alpha.get_var("ceiling") == 78

    def test_scope_rejects_blank_actor(self, memory):
        """scope() must reject empty or whitespace-only actor identifiers."""
        with pytest.raises(ValueError, match="actor"):
            memory.scope("   ")

    def test_from_events_forked_branch_merge_is_order_independent_on_seq_ties(self, memory):
        """
        Two branches forked from a common MEMORY share post-fork _seq values;
        merging their event lists via from_events() must break (dt_utc, _seq)
        ties deterministically by stamp regardless of argument order.
        """
        memory.set_var("shared_seed", "init")
        branch_a = memory.copy()
        branch_b = memory.copy()

        # Force identical dt_utc and _seq across the two independent branches.
        branch_a.set_var("outcome", "from_a")
        branch_b.set_var("outcome", "from_b")
        ev_a = [e for s, e in branch_a.events.items() if s not in memory.events][0]
        ev_b = [e for s, e in branch_b.events.items() if s not in memory.events][0]
        ev_b["dt_utc"] = ev_a["dt_utc"]
        assert ev_a["_seq"] == ev_b["_seq"]

        events_a = list(branch_a.snapshot()["events"].values())
        events_b = list(branch_b.snapshot()["events"].values())

        merged_ab = MEMORY.from_events(events_a + events_b, memory_id=memory.id)
        merged_ba = MEMORY.from_events(events_b + events_a, memory_id=memory.id)

        assert merged_ab.get_var("outcome") == merged_ba.get_var("outcome")
        assert [p[-1] for p in merged_ab.idx_all] == [p[-1] for p in merged_ba.idx_all]

    def test_nested_scope_unwraps_root_and_filters_events_and_last_result_msg(self, memory):
        """
        Nested scope.scope() must unwrap directly to the root MEMORY (preserving
        vars/del_var/is_var_deleted), filter scope.events to visible rooms/vars,
        support concurrent room creation, and expose last_result_msg().
        """
        from concurrent.futures import ThreadPoolExecutor

        memory.set_var("global_cfg", "v1")
        alpha = memory.scope(
            "alpha",
            read_rooms={"public", "alpha_room"},
            write_room="alpha_room",
            public_keys={"global_cfg"},
            export_keys={"final_report"},
        )
        beta = memory.scope(
            "beta",
            read_rooms={"public", "beta_room"},
            write_room="beta_room",
        )
        beta.add_msg("user", "BETA-PRIVATE-NOTE")
        beta.set_var("secret_num", 999)

        alpha.set_var("team_brief", "focus on latency")
        sub = alpha.scope(
            "worker",
            public_keys={"global_cfg", "team_brief"},
            export_keys={"draft", "final_report"},
        )
        assert sub.base is memory
        assert sub.get_var("global_cfg") == "v1"
        assert sub.get_var("team_brief") == "focus on latency"

        sub.set_var("scratch", "tmp")
        sub.del_var("scratch")
        assert sub.is_var_deleted("scratch") is True
        assert sub.get_var("scratch") is None

        # draft exports to parent scope alpha; final_report exports to root memory
        sub.set_var("draft", "worker draft")
        sub.set_var("final_report", "published")
        assert alpha.get_var("draft") == "worker draft"
        assert memory.get_var("draft") is None
        assert memory.get_var("final_report") == "published"

        # scope.events must exclude beta's private room message and secret var
        visible_contents = [str(ev.get("content", "")) for ev in sub.events.values()]
        assert all("BETA-PRIVATE-NOTE" not in c for c in visible_contents)
        assert all(ev.get("var_name") != "beta__secret_num" for ev in sub.events.values())

        # last_result_msg mirrors MEMORY.last_result_msg within visible rooms
        alpha.add_msg("result", "tool-output-42")
        beta.add_msg("result", "beta-hidden-result")
        assert alpha.last_result_msg(content_only=True) == "tool-output-42"

        # Concurrent scope creation across worker threads registers channels atomically
        def make_worker_scope(i):
            room = "parallel_room_{}".format(i)
            sc = memory.scope("w{}".format(i), read_rooms={room}, write_room=room)
            sc.add_msg("user", "hi {}".format(i))
            return room

        with ThreadPoolExecutor(max_workers=8) as pool:
            rooms = list(pool.map(make_worker_scope, range(16)))
        assert set(rooms).issubset(memory.valid_channels)




# ============================================================================
# Token budget, compaction, suspend/resume (#46, #44)
# ============================================================================


def _chatty_memory(n=10):
    memory = MEMORY()
    memory.add_msg('system', 'Be brief.')
    for i in range(n):
        memory.add_msg('user', 'question {} '.format(i) + 'x' * 40)
        memory.add_msg('assistant', 'answer {} '.format(i) + 'y' * 40)
    return memory


class TestTokenBudget:
    def test_budget_drops_oldest_and_pins_system_and_last_user(self):
        memory = _chatty_memory()
        msgs = memory.get_llm_msgs(budget_tokens=60)
        assert msgs[0]['role'] == 'system'
        assert any(m['role'] == 'user' and 'question 9' in m['content'] for m in msgs)
        assert not any('question 0' in m['content'] for m in msgs)
        assert len(memory.get_msgs()) == 21

    def test_no_budget_returns_everything(self):
        assert len(_chatty_memory().get_llm_msgs()) == 21

    def test_summarizer_digest_inserted_after_system(self):
        memory = _chatty_memory()
        msgs = memory.get_llm_msgs(
            budget_tokens=60, summarizer=lambda dropped: '{} dropped'.format(len(dropped))
        )
        assert msgs[1]['role'] == 'system' and 'dropped' in msgs[1]['content']

    def test_orphan_tool_results_are_not_returned(self):
        memory = MEMORY()
        memory.add_msg('user', 'go')
        memory.add_msg('assistant', 'z' * 400, tool_calls=[{'id': 'c1', 'name': 't', 'arguments': {}}])
        memory.add_msg('tool', 'ok', tool_call_id='c1', name='t')
        memory.add_msg('user', 'again')
        msgs = memory.get_llm_msgs(budget_tokens=10)
        assert not any(m['role'] == 'tool' for m in msgs)

    def test_scope_supports_budget(self):
        memory = _chatty_memory()
        scoped = memory.scope('a')
        assert len(scoped.get_llm_msgs(budget_tokens=60)) < 21


class TestCompact:
    def test_compact_is_non_destructive(self):
        memory = _chatty_memory()
        result = memory.compact(keep=4)
        assert result['covered'] == 16
        assert len(memory.get_msgs(include=['user', 'assistant'])) == 20
        view = memory.get_llm_msgs()
        assert len(view) < 21
        assert any('Summary' in m['content'] for m in view)
        assert memory.get_emits('memory_compacted')

    def test_compact_twice_does_not_recover_summarized(self):
        memory = _chatty_memory()
        memory.compact(keep=4)
        assert memory.compact(keep=4) is None

    def test_custom_summarizer(self):
        memory = _chatty_memory(4)
        memory.compact(keep=2, summarizer=lambda msgs: 'S{}'.format(len(msgs)))
        assert memory.get_llm_msgs()[0]['content'] in ('Be brief.', 'S6')
        assert any(m['content'] == 'S6' for m in memory.get_llm_msgs())


class TestSuspension:
    def test_suspend_and_resolve_once(self):
        memory = MEMORY()
        assert not memory.is_suspended()
        memory.suspend('approval_required', pending={'calls': ['c1']})
        assert memory.is_suspended()
        first = memory.resolve_suspension({'approve': True})
        second = memory.resolve_suspension({'approve': False})
        assert first['status'] == 'resolved'
        assert second['status'] == 'already_resolved'
        assert second['suspension']['decision'] == {'approve': True}
        assert not memory.is_suspended()
        assert len(memory.get_emits('run_resumed')) == 1

    def test_suspension_survives_round_trip(self):
        memory = MEMORY()
        memory.suspend('wait', pending={'x': 1})
        restored = MEMORY.from_json(memory.to_json())
        assert restored.is_suspended()
        assert restored.get_suspension()['pending'] == {'x': 1}

    def test_resolve_without_suspension(self):
        assert MEMORY().resolve_suspension()['status'] == 'not_suspended'


class TestToolPairBoundaries:
    """Review feedback on PR 59: tool turns stay paired under compact and budgets."""

    def _tool_memory(self):
        memory = MEMORY()
        memory.add_msg('user', 'first')
        memory.add_msg('assistant', 'a' * 20, tool_calls=[{'id': 'c1', 'name': 't', 'arguments': {}}])
        memory.add_msg('tool', 'r1', tool_call_id='c1', name='t')
        memory.add_msg('assistant', 'done')
        return memory

    def _valid(self, msgs):
        calls = set()
        for m in msgs:
            for tc in m.get('tool_calls') or []:
                calls.add(tc['id'])
        results = {m['tool_call_id'] for m in msgs if m['role'] == 'tool'}
        return results == calls

    def test_compact_does_not_split_assistant_from_tool_result(self):
        memory = self._tool_memory()
        memory.compact(keep=2)  # naive cut would keep [tool, assistant]
        assert self._valid(memory.get_llm_msgs(format='openai'))

    def test_budget_drops_assistant_when_its_result_was_dropped(self):
        memory = MEMORY()
        memory.add_msg('user', 'q')
        memory.add_msg('assistant', '', tool_calls=[
            {'id': 'a', 'name': 't', 'arguments': {}}, {'id': 'b', 'name': 't', 'arguments': {}},
        ])
        memory.add_msg('tool', 'x' * 400, tool_call_id='a', name='t')
        memory.add_msg('tool', 'y', tool_call_id='b', name='t')
        memory.add_msg('user', 'again')
        for budget in (5, 20, 40, 80, 200):
            assert self._valid(memory.get_llm_msgs(format='openai', budget_tokens=budget))

    def test_scope_compact_with_write_only_room(self):
        memory = MEMORY()
        for i in range(6):
            memory.add_msg('user', 'm{}'.format(i), channel='api')
        scoped = memory.scope('x', read_rooms=['api'], write_room='cli')
        result = scoped.compact(keep=2)
        assert result['covered'] == 4 and result['stamp']

    def test_upsert_noop_metadata_find_vars_and_events_since(self):
        """Issue #47: upsert skips unchanged values, stores structured metadata, and supports find_vars + since=."""
        mem = MEMORY()
        mem.add_msg('user', 'Initial turn')
        checkpoint_stamp = mem.last_user_msg()['stamp']

        assert mem.upsert('plan_budget', 15000, desc='Approved cap', source={'turn': 1, 'confidence': 0.9}) is True
        rev_after_first = mem.revision
        # Identical write is a true no-op: no history bloat, no new event, revision unchanged
        assert mem.upsert('plan_budget', 15000, desc='Approved cap', source={'turn': 1, 'confidence': 0.9}) is False
        assert mem.revision == rev_after_first
        assert len(mem.get_var_history('plan_budget')) == 1

        # Type-distinct values (1 vs True) are NOT conflated
        assert mem.upsert('flag', 1) is True
        assert mem.upsert('flag', True) is True
        assert len(mem.get_var_history('flag')) == 2

        mem.upsert('plan_owner', 'alice', desc='Owner handle', metadata={'team': 'ops'})
        mem.upsert('other_key', 'ignore')

        assert mem.get_var_meta('plan_budget') == {'source': {'turn': 1, 'confidence': 0.9}}
        assert mem.find_vars(prefix='plan_') == {'plan_budget': 15000, 'plan_owner': 'alice'}
        assert mem.find_vars(desc_contains='approved') == {'plan_budget': 15000}
        assert mem.find_vars(metadata_filter={'turn': 1}) == {'plan_budget': 15000}
        assert mem.find_vars(changed_since=checkpoint_stamp, prefix='plan_') == {
            'plan_budget': 15000,
            'plan_owner': 'alice',
        }

        detailed = mem.find_vars(prefix='plan_budget', include_meta=True)
        assert detailed['plan_budget']['value'] == 15000
        assert detailed['plan_budget']['metadata']['source']['turn'] == 1

        since_events = mem.get_events(since=checkpoint_stamp)
        assert len(since_events) == 5
        assert all(ev['stamp'] != checkpoint_stamp for ev in since_events)

        # Scope forwarding works with logical names
        scoped = mem.scope('worker', public_keys=['plan_budget'])
        assert scoped.upsert('local_step', 'done', source={'worker': 'w1'}) is True
        assert scoped.upsert('local_step', 'done', source={'worker': 'w1'}) is False
        assert scoped.find_vars(prefix='local_') == {'local_step': 'done'}

    def test_slim_json_revision_merge_and_atomic_json_save(self, tmp_path):
        """Issues #39 & #51: to_json(slim=True), revision counter, merge(), and atomic .json save/load."""
        base = MEMORY()
        base.add_msg('user', 'Turn 1')
        base.add_log('verbose log 1')
        base.add_ref('old reflection 1')
        for step in range(5):
            base.set_var('counter', step, desc='step counter')
        base.add_msg('assistant', 'Reply 1')
        base.add_msg('user', 'Turn 2')
        base.add_log('recent log 2')

        full_json = base.to_json(indent=None)
        slim_json = base.to_json(slim=True, indent=None)
        assert len(slim_json) < len(full_json)

        slim_restored = MEMORY.from_json(slim_json)
        assert slim_restored.get_var('counter') == 4
        assert len(slim_restored.get_var_history('counter')) == 1
        assert slim_restored.get_logs() == []
        assert slim_restored.get_refs() == []
        assert len(slim_restored.get_msgs()) == 3
        assert slim_restored.revision == base.revision

        # keep_recent_turns=1 retains logs from Turn 2 onward while dropping Turn 1 logs
        window_restored = MEMORY.from_json(base.to_json(slim=True, keep_recent_turns=1))
        assert len(window_restored.get_logs()) == 1
        assert 'recent log 2' in window_restored.get_logs()[0]['content']

        # Concurrent serverless branches rehydrated from the same snapshot merge cleanly by stamp
        branch_a = MEMORY.from_json(full_json)
        branch_b = MEMORY.from_json(full_json)
        base_rev = branch_a.revision
        branch_a.set_var('from_a', 'alpha', source={'branch': 'a'})
        branch_b.set_var('from_b', 'beta', source={'branch': 'b'})

        merged = branch_a.merge(branch_b)
        assert merged.id == base.id
        assert merged.get_var('from_a') == 'alpha'
        assert merged.get_var('from_b') == 'beta'
        assert merged.get_var_meta('from_b') == {'source': {'branch': 'b'}}
        assert merged.revision > base_rev

        # Atomic save/load with .json path
        json_file = tmp_path / 'session' / 'state.json'
        merged.save(json_file, slim=True)
        assert json_file.is_file()
        loaded = MEMORY()
        loaded.load(json_file)
        assert loaded.get_var('from_a') == 'alpha'
        assert loaded.get_var('from_b') == 'beta'


class TestMemoryDictExport:
    """Issue #111: MEMORY.to_dict and from_dict round-trip without a second parse."""

    def _sample(self):
        memory = MEMORY()
        memory.add_msg('user', 'hello')
        memory.set_var('keep', 'yes')
        memory.set_var('gone', 'soon')
        memory.del_var('gone')
        memory.set_obj('x' * 2000, name='blob')
        memory.suspend('wait', pending={'x': 1})
        memory.add_log('note')
        return memory

    def test_round_trip_messages_vars_objects_and_suspension(self):
        memory = self._sample()
        restored = MEMORY.from_dict(memory.to_dict())
        assert restored.get_msgs()[0]['content'] == 'hello'
        assert restored.get_var('keep') == 'yes'
        assert restored.get_var('gone') is None
        assert restored.get_var('blob') == 'x' * 2000
        assert restored.is_suspended()
        assert restored.get_suspension()['pending'] == {'x': 1}

    def test_to_dict_is_json_safe_and_matches_to_json(self):
        memory = self._sample()
        exported = memory.to_dict()
        assert json.loads(json.dumps(exported)) == exported
        assert json.loads(memory.to_json()) == memory.to_dict()
        assert json.loads(memory.to_json(slim=True)) == memory.to_dict(slim=True)
        assert json.loads(memory.to_json(keep_recent_turns=1)) == memory.to_dict(keep_recent_turns=1)

    def test_snapshot_and_load_are_independent(self):
        memory = self._sample()
        snapshot = memory.to_dict()
        memory.add_msg('user', 'later')
        assert snapshot['events'] != memory.to_dict()['events']

        loaded = MEMORY.from_dict(snapshot)
        snapshot['id'] = 'changed'
        assert loaded.id != 'changed'

    def test_from_json_accepts_a_dict(self):
        memory = self._sample()
        restored = MEMORY.from_json(memory.to_dict())
        assert restored.get_var('keep') == 'yes'

    def test_from_json_loads_legacy_event_stamps(self):
        memory = MEMORY()
        memory.add_msg('user', 'saved before the stamp sequence change')
        data = memory.to_dict()
        current_stamp = next(iter(data['events']))
        legacy_stamp = (
            EventStamp.encode_time()
            + EventStamp.encode_doc({'legacy': True})
            + EventStamp.encode_rando()
        )[:16]
        event = data['events'].pop(current_stamp)
        event['stamp'] = legacy_stamp
        data['events'][legacy_stamp] = event
        for index_name in ('idx_msgs', 'idx_all'):
            for pair in data[index_name]:
                if pair[-1] == current_stamp:
                    pair[-1] = legacy_stamp

        restored = MEMORY.from_json(data)

        assert restored.get_msgs()[0]['content'] == 'saved before the stamp sequence change'
        assert legacy_stamp in restored.events
        assert len(legacy_stamp) == 16
        assert EventStamp.decode_time(legacy_stamp) == pytest.approx(
            EventStamp.decode_time(current_stamp), abs=1
        )

    def test_to_json_file_output_is_unchanged(self, tmp_path):
        memory = self._sample()
        path = tmp_path / 'state.json'
        memory.to_json(path)
        assert path.read_text(encoding='utf-8') == memory.to_json()
