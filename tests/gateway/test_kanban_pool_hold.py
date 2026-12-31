"""A managed Kanban worker reports the first reopening of its exhausted route."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.credential_pool import CredentialPool, PooledCredential
from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli.kanban_db_connect import connect_closing
from tests.gateway.test_kanban_result_exit import _bound_claim
from tests.hermes_cli.test_kanban_rate_limit_hold import _exited_status, _run_metadata


HERE = 'https://api.example.com/v1'
THERE = 'https://other.example.com/v1'


def _entry(name, reset, endpoint=HERE):
    return PooledCredential(
        provider='anthropic', id=name, label=name, auth_type='api_key', priority=0,
        source='manual', access_token='fixture-' + name, base_url=endpoint,
        model_cooldowns={'model-a': reset, 'model-b': time.time() + 60},
    )


def _run(monkeypatch, context, pool, last, *, reason='rate_limit', provider='anthropic'):
    agent = SimpleNamespace(provider=provider, model='model-a', base_url=HERE, _credential_pool=pool)
    result = {'failed': True, 'failure_reason': reason, 'failure_resets_at': last}
    monkeypatch.setattr(session_kanban, '_run_task_turns', lambda *_: result)
    frame = {'policy': {'kanban_json': json.dumps(context)}}
    assert session_kanban.run_worker_turns(agent, frame, []) is result
    assert result['failure_resets_at'] == last
    with connect_closing(Path(context['db'])) as conn:
        row = conn.execute("SELECT payload FROM task_events WHERE run_id=? AND kind='worker_result'",
                           (context['run_id'],)).fetchone()
    return json.loads(row[0])


@pytest.mark.parametrize('delays', [(7200, 21600), (21600, 7200)])
def test_guard_releases_at_first_route_reset(tmp_path, monkeypatch, delays):
    path, context = _bound_claim(tmp_path, monkeypatch)
    monkeypatch.setenv('HERMES_KANBAN_CRASH_GRACE_SECONDS', '0')
    monkeypatch.setattr(kb, '_pid_alive', lambda _: False)
    monkeypatch.setattr(kb, '_claimer_id', lambda: 'private-host:dispatcher')
    now = int(time.time())
    pool = CredentialPool('anthropic', [
        _entry('first', now + delays[0]), _entry('last', now + delays[1]),
        _entry('other', now + 120, THERE),
    ])
    tid, pid = context['task_id'], os.getpid()
    with connect_closing(path) as conn:
        with kb.write_txn(conn):
            conn.execute('UPDATE tasks SET worker_pid=? WHERE id=?', (pid, tid))
        receipt = _run(monkeypatch, context, pool, now + delays[1])
        assert receipt['exit_code'] == kb.KANBAN_RATE_LIMIT_EXIT_CODE
        dispatch._record_worker_exit(pid, _exited_status(receipt['exit_code']))
        dispatch.detect_crashed_workers(conn)
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == 'ready'
        assert _run_metadata(conn, context['run_id'])['quota_resets_at'] == now + 7200
        monkeypatch.setattr(time, 'time', lambda: now + 7199)
        assert dispatch.check_respawn_guard(conn, tid) == 'rate_limit_cooldown'
        monkeypatch.setattr(time, 'time', lambda: now + 7200)
        assert dispatch.check_respawn_guard(conn, tid) is None


@pytest.mark.parametrize('account, model', [(7200, 14400), (14400, 7200), (-1, 14400)])
def test_both_holds_must_expire_on_the_same_credential(tmp_path, monkeypatch, account, model):
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    first = _entry('first', now + model)
    first.last_status = 'exhausted'
    first.last_error_reset_at = now + account
    empty = _entry('empty', now + 60)
    empty.access_token = ''
    pool = CredentialPool('anthropic', [first, empty, _entry('last', now + 21600)])
    assert _run(monkeypatch, context, pool, now + 21600)['failure_resets_at'] == now + 14400


@pytest.mark.parametrize('case', ['missing', 'available', 'wrong-endpoint', 'wrong-provider',
                                  'past', 'invalid', 'infinite', 'error', 'timeout', 'last-earlier'])
def test_keep_last_reset(tmp_path, monkeypatch, case):
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    rows = [_entry('one', now + 7200, THERE if case == 'wrong-endpoint' else HERE)]
    if case == 'available':
        rows.append(_entry('free', now - 1))
    pool = None if case == 'missing' else CredentialPool('anthropic', rows)
    bad = {'past': now - 1, 'invalid': 'unknown', 'infinite': float('inf')}
    if case in bad:
        rows[0].model_cooldowns['model-a'] = bad[case]
    if case == 'error':
        def unavailable(**kwargs):
            raise ValueError('bad cooldown')
        monkeypatch.setattr(pool, 'next_available_at', unavailable)
    last = now + (3600 if case == 'last-earlier' else 21600)
    receipt = _run(monkeypatch, context, pool, last,
                   provider='openai' if case == 'wrong-provider' else 'anthropic',
                   reason='timeout' if case == 'timeout' else 'rate_limit')
    assert receipt['failure_resets_at'] == last


@pytest.mark.parametrize('last', [None, 'unreadable', 1, float('inf')])
def test_only_pool_has_a_future_reset(tmp_path, monkeypatch, last):
    _, context = _bound_claim(tmp_path, monkeypatch)
    first = int(time.time()) + 7200
    pool = CredentialPool('anthropic', [_entry('one', first)])
    assert _run(monkeypatch, context, pool, last)['failure_resets_at'] == first


@pytest.mark.parametrize('kind', ['account', 'transient', 'quota', 'entitlement'])
def test_local_backoff_is_not_a_reset(tmp_path, monkeypatch, kind):
    _, context = _bound_claim(tmp_path, monkeypatch)
    entry = _entry('only', time.time() + 30)
    pool = CredentialPool('anthropic', [entry])
    if kind == 'account':
        entry.model_cooldowns = {}
        pool._mark_exhausted(entry, 429, {}, persist=False, failure_reason='rate_limit')
    else:
        entry.model_cooldown_kinds = {'model-a': kind}
    assert pool.next_available_at(model='model-a') is not None
    assert _run(monkeypatch, context, pool, None).get('failure_resets_at') is None
