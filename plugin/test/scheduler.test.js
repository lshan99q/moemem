import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { openDatabase, closeDatabase } from '../src/db.js';
import { Ledger } from '../src/ledger.js';
import {
  Scheduler, nextDailyAt, parseScheduledTime, SCHEDULED_INTERVALS, CHAT_QUIET_MS,
} from '../src/scheduler.js';

function setup(config = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'moemem-sched-'));
  const db = openDatabase(path.join(dir, 'moemem.db'));
  const ledger = new Ledger(db);
  const state = {
    config: {
      enabled: true,
      frequency: { idleMinutes: 15, scheduled: 'off', scheduledTime: '03:00', ...(config.frequency || {}) },
      ...config,
    },
    paused: Boolean(config.paused),
  };
  let started = 0;
  let startResult = true;
  const scheduler = new Scheduler({
    getConfig: () => state.config,
    isPaused: () => state.paused,
    ledger,
    startJob: () => { started += 1; return startResult; },
    now: () => 0,
    tickMs: 1000,
    idleRetryMs: 30000,
  });
  return {
    ledger, scheduler, state,
    get started() { return started; },
    setStartResult(value) { startResult = value; },
    cleanup() { closeDatabase(db); fs.rmSync(dir, { recursive: true, force: true }); },
  };
}

const MIN = 60000;

test('parseScheduledTime and nextDailyAt', () => {
  assert.deepEqual(parseScheduledTime('03:30'), { hours: 3, minutes: 30 });
  assert.deepEqual(parseScheduledTime('7:05'), { hours: 7, minutes: 5 });
  assert.deepEqual(parseScheduledTime('bad'), { hours: 3, minutes: 0 });
  assert.deepEqual(parseScheduledTime('25:99'), { hours: 23, minutes: 59 });

  const now = new Date(2026, 0, 10, 2, 0, 0).getTime();
  const next = nextDailyAt(now, '03:00');
  assert.equal(next, new Date(2026, 0, 10, 3, 0, 0).getTime());
  const after = nextDailyAt(new Date(2026, 0, 10, 4, 0, 0).getTime(), '03:00');
  assert.equal(after, new Date(2026, 0, 11, 3, 0, 0).getTime());
});

test('idle trigger: requires pending turns, not paused, and idleMinutes elapsed', () => {
  const ctx = setup();
  try {
    const { scheduler, ledger, state } = ctx;
    assert.equal(scheduler.idleDueAt(0), null, 'no pending turns');

    ledger.addTurn({ role: 'user', content: 'hello' });
    const t0 = 1_000_000;
    scheduler.onActivity(t0);
    assert.equal(scheduler.idleDueAt(t0), t0 + 15 * MIN);
    assert.equal(scheduler.evaluateIdle(t0), null);
    assert.equal(scheduler.evaluateIdle(t0 + 15 * MIN - 1), null);
    assert.deepEqual(scheduler.evaluateIdle(t0 + 15 * MIN), { trigger: 'idle', due: t0 + 15 * MIN });

    // New chat activity resets the idle timer.
    scheduler.onActivity(t0 + 5 * MIN);
    assert.equal(scheduler.evaluateIdle(t0 + 15 * MIN), null);
    assert.equal(scheduler.evaluateIdle(t0 + 20 * MIN).trigger, 'idle');

    // Paused / disabled suppress the trigger.
    state.paused = true;
    assert.equal(scheduler.evaluateIdle(t0 + 100 * MIN), null);
    state.paused = false;
    state.config.enabled = false;
    assert.equal(scheduler.evaluateIdle(t0 + 100 * MIN), null);
    state.config.enabled = true;

    // Changing idleMinutes changes the due time.
    state.config.frequency.idleMinutes = 5;
    assert.equal(scheduler.evaluateIdle(t0 + 10 * MIN).trigger, 'idle');
    assert.equal(scheduler.evaluateIdle(t0 + 9 * MIN), null);
  } finally {
    ctx.cleanup();
  }
});

test('idle trigger: tick starts a single job, retry cooldown prevents busy loops', async () => {
  const ctx = setup();
  try {
    const { scheduler, ledger } = ctx;
    ledger.addTurn({ role: 'user', content: 'hello' });
    const t0 = 2_000_000;
    scheduler.onActivity(t0);

    const first = await scheduler.tick(t0 + 15 * MIN);
    assert.deepEqual(first, { trigger: 'idle', started: true });
    assert.equal(ctx.started, 1);
    assert.equal(ledger.getSetting('lastIdleAttemptAt', null), new Date(t0 + 15 * MIN).toISOString());
    assert.equal(scheduler.lastTrigger, 'idle');

    // Cooldown: another tick right away does nothing.
    const second = await scheduler.tick(t0 + 15 * MIN + 1000);
    assert.deepEqual(second, { trigger: null, started: false });
    assert.equal(ctx.started, 1);

    // After the retry window it tries again (e.g. previous job was still active).
    const third = await scheduler.tick(t0 + 15 * MIN + 30000);
    assert.equal(third.trigger, 'idle');
    assert.equal(ctx.started, 2);
  } finally {
    ctx.cleanup();
  }
});

test('idle trigger: failed start does not record attempt', async () => {
  const ctx = setup();
  try {
    const { scheduler, ledger } = ctx;
    ledger.addTurn({ role: 'user', content: 'hello' });
    const t0 = 3_000_000;
    scheduler.onActivity(t0);
    ctx.setStartResult(false);
    const result = await scheduler.tick(t0 + 15 * MIN);
    assert.deepEqual(result, { trigger: 'idle', started: false });
    assert.equal(ledger.getSetting('lastIdleAttemptAt', null), null);
    assert.equal(ctx.started, 1);

    ctx.setStartResult(true);
    const retry = await scheduler.tick(t0 + 15 * MIN + 30000);
    assert.deepEqual(retry, { trigger: 'idle', started: true });
    assert.equal(ctx.started, 2);
  } finally {
    ctx.cleanup();
  }
});

test('scheduled trigger: markScheduledRun only on success', async () => {
  const ctx = setup({ frequency: { idleMinutes: 100000, scheduled: '1h' } });
  try {
    const { scheduler, ledger } = ctx;
    ledger.addTurn({ role: 'user', content: 'hello' });
    const t0 = 3_000_000;
    scheduler.onActivity(t0);
    ledger.setSetting('lastDigestAt', new Date(t0 - 1).toISOString());
    ctx.setStartResult(false);
    const failed = await scheduler.tick(t0 + 62 * MIN);
    assert.deepEqual(failed, { trigger: 'scheduled', started: false });
    assert.equal(ledger.getSetting('lastScheduledRunAt', null), null);

    ctx.setStartResult(true);
    const ok = await scheduler.tick(t0 + 62 * MIN + 1000);
    assert.deepEqual(ok, { trigger: 'scheduled', started: true });
    assert.ok(ledger.getSetting('lastScheduledRunAt', null));
    const d = new Date(t0 + 62 * MIN + 1000);
    const expectedDate = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
    assert.equal(ledger.getSetting('lastDailyRunDate', null), expectedDate);
  } finally {
    ctx.cleanup();
  }
});

test('scheduled trigger: interval, quiet window, and activity after last digest', () => {
  const ctx = setup({ frequency: { scheduled: '1h' } });
  try {
    const { scheduler, ledger, state } = ctx;
    ledger.addTurn({ role: 'user', content: 'hello' });
    const t0 = 4_000_000;
    scheduler.onActivity(t0);
    ledger.setSetting('lastDigestAt', new Date(t0 - 10 * MIN).toISOString());

    // Chat activity within the quiet window defers the job.
    assert.equal(scheduler.evaluateScheduled(t0 + CHAT_QUIET_MS - 1), null);
    // Quiet window satisfied, but the 1h interval (base t0-10m + 1h) has not elapsed.
    assert.equal(scheduler.evaluateScheduled(t0 + CHAT_QUIET_MS + 1), null);
    assert.equal(scheduler.evaluateScheduled(t0 + 30 * MIN), null);

    const due = scheduler.evaluateScheduled(t0 + 50 * MIN);
    assert.equal(due.trigger, 'scheduled');
    assert.equal(due.due, t0 + 50 * MIN);
    assert.equal(due.kind, '1h');

    // No activity since the last digest => nothing new to consolidate.
    ledger.setSetting('lastDigestAt', new Date(t0 + 1).toISOString());
    assert.equal(scheduler.evaluateScheduled(t0 + 2 * 3600000), null);
    ledger.setSetting('lastDigestAt', new Date(t0 - 10 * MIN).toISOString());
    state.paused = true;
    assert.equal(scheduler.evaluateScheduled(t0 + 2 * 3600000), null);
  } finally {
    ctx.cleanup();
  }
});

test('scheduled trigger: off disables, 6h/12h intervals work, nextScheduledAt', () => {
  const ctx = setup();
  try {
    const { scheduler, ledger, state } = ctx;
    ledger.addTurn({ role: 'user', content: 'hello' });
    const t0 = 5_000_000;
    scheduler.onActivity(t0);
    ledger.setSetting('lastDigestAt', new Date(t0 - 1).toISOString());
    assert.equal(scheduler.evaluateScheduled(t0 + 24 * 3600000), null);
    assert.equal(scheduler.nextScheduledAt(t0), null);

    state.config.frequency.scheduled = '6h';
    assert.equal(scheduler.nextScheduledAt(t0), t0 - 1 + SCHEDULED_INTERVALS['6h']);
    assert.equal(scheduler.evaluateScheduled(t0 + 6 * 3600000 - 2), null);
    assert.equal(scheduler.evaluateScheduled(t0 + 6 * 3600000 - 1).kind, '6h');

    state.config.frequency.scheduled = '12h';
    ledger.setSetting('lastScheduledRunAt', new Date(t0 + 1000).toISOString());
    assert.equal(scheduler.nextScheduledAt(t0 + 2000), t0 + 1000 + SCHEDULED_INTERVALS['12h']);
  } finally {
    ctx.cleanup();
  }
});

test('scheduled trigger: daily slot and once per day', async () => {
  const ctx = setup({ frequency: { idleMinutes: 100000, scheduled: 'daily', scheduledTime: '03:00' } });
  try {
    const { scheduler, ledger } = ctx;
    ledger.addTurn({ role: 'user', content: 'hello' });
    const day = new Date(2026, 0, 10, 0, 0, 0).getTime();
    scheduler.onActivity(day);

    // Before the daily slot.
    assert.equal(scheduler.evaluateScheduled(new Date(2026, 0, 10, 2, 0, 0).getTime()), null);
    // At/after the slot.
    const atSlot = new Date(2026, 0, 10, 3, 0, 0).getTime();
    const due = scheduler.evaluateScheduled(atSlot + 1000);
    assert.equal(due.trigger, 'scheduled');
    assert.equal(due.kind, 'daily');
    assert.equal(due.due, atSlot);

    const tickResult = await scheduler.tick(atSlot + 1000);
    assert.deepEqual(tickResult, { trigger: 'scheduled', started: true });
    assert.equal(ledger.getSetting('lastDailyRunDate', null), '2026-01-10');

    // Same day again: suppressed even with new activity.
    scheduler.onActivity(atSlot + 2 * 3600000);
    assert.equal(scheduler.evaluateScheduled(new Date(2026, 0, 10, 8, 0, 0).getTime()), null);

    // Next day after the slot: due again.
    const nextDay = new Date(2026, 0, 11, 4, 0, 0).getTime();
    assert.equal(scheduler.evaluateScheduled(nextDay).kind, 'daily');

    // nextScheduledAt for daily returns the next HH:MM occurrence.
    assert.equal(
      scheduler.nextScheduledAt(new Date(2026, 0, 10, 2, 0, 0).getTime()),
      new Date(2026, 0, 10, 3, 0, 0).getTime(),
    );
  } finally {
    ctx.cleanup();
  }
});

test('nextIdleAt accounts for the retry cooldown', async () => {
  const ctx = setup();
  try {
    const { scheduler, ledger } = ctx;
    ledger.addTurn({ role: 'user', content: 'hello' });
    const t0 = 6_000_000;
    scheduler.onActivity(t0);
    assert.equal(scheduler.nextIdleAt(t0), t0 + 15 * MIN);
    await scheduler.tick(t0 + 15 * MIN);
    assert.equal(scheduler.nextIdleAt(t0 + 15 * MIN), t0 + 15 * MIN + 30000);
  } finally {
    ctx.cleanup();
  }
});
