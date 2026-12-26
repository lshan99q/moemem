/**
 * Consolidation scheduler: idle trigger, scheduled trigger and manual trigger
 * (CONTRACT.md §4.4). Pure logic with an injectable clock so it can be tested
 * without real timers. A single job is started at a time by `startJob`.
 */

export const SCHEDULED_INTERVALS = { '1h': 3600000, '6h': 21600000, '12h': 43200000 };
export const CHAT_QUIET_MS = 2 * 60 * 1000;
export const DEFAULT_TICK_MS = 15000;

export function parseScheduledTime(value) {
  const match = /^(\d{1,2}):(\d{2})$/.exec(String(value ?? ''));
  if (!match) return { hours: 3, minutes: 0 };
  const hours = Math.min(23, Number(match[1]));
  const minutes = Math.min(59, Number(match[2]));
  return { hours, minutes };
}

/** Timestamp of the next HH:MM local occurrence strictly after `now`. */
export function nextDailyAt(now, scheduledTime) {
  const { hours, minutes } = parseScheduledTime(scheduledTime);
  const date = new Date(now);
  const candidate = new Date(date.getFullYear(), date.getMonth(), date.getDate(), hours, minutes, 0, 0).getTime();
  if (candidate > now) return candidate;
  const tomorrow = new Date(date.getFullYear(), date.getMonth(), date.getDate() + 1, hours, minutes, 0, 0).getTime();
  return tomorrow;
}

export class Scheduler {
  /**
   * @param {object} deps
   * @param {() => object} deps.getConfig effective config
   * @param {() => boolean} deps.isPaused
   * @param {import('./ledger.js').Ledger} deps.ledger
   * @param {(trigger: 'idle'|'scheduled') => (boolean|Promise<boolean>)} deps.startJob
   * @param {() => number} [deps.now]
   * @param {number} [deps.tickMs]
   * @param {number} [deps.idleRetryMs]
   * @param {() => void} [deps.onTrigger]
   */
  constructor(deps) {
    this.getConfig = deps.getConfig;
    this.isPaused = deps.isPaused;
    this.ledger = deps.ledger;
    this.startJob = deps.startJob;
    this.now = deps.now || (() => Date.now());
    this.tickMs = deps.tickMs ?? DEFAULT_TICK_MS;
    this.idleRetryMs = deps.idleRetryMs ?? 30000;
    this.quietMs = deps.quietMs ?? CHAT_QUIET_MS;
    this.lastActivityAt = 0;
    this.lastAttemptAt = 0;
    this.timer = null;
    this.ticking = false;
    this.lastTrigger = null;
  }

  start() {
    if (this.timer) return;
    this.timer = setInterval(() => {
      this.tick().catch(() => {});
    }, this.tickMs);
    if (typeof this.timer.unref === 'function') this.timer.unref();
  }

  stop() {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  /** Record chat activity (called from the session capture hook). */
  onActivity(at = this.now()) {
    this.lastActivityAt = Math.max(this.lastActivityAt, at);
  }

  lastDigestAt() {
    const value = this.ledger.getSetting('lastDigestAt', null);
    const time = value ? Date.parse(value) : NaN;
    return Number.isFinite(time) ? time : 0;
  }

  lastScheduledAt() {
    const value = this.ledger.getSetting('lastScheduledRunAt', null);
    const time = value ? Date.parse(value) : NaN;
    return Number.isFinite(time) ? time : 0;
  }

  hasPendingTurns() {
    return this.ledger.countUncapturedTurns() > 0;
  }

  idleBaseAt() {
    return Math.max(this.lastActivityAt, this.lastDigestAt());
  }

  /**
   * When the idle trigger is due, returns its due timestamp; else null.
   */
  idleDueAt(now = this.now()) {
    const config = this.getConfig();
    if (!config.enabled || this.isPaused()) return null;
    if (!this.hasPendingTurns()) return null;
    const idleMs = Math.max(1, Number(config.frequency?.idleMinutes) || 15) * 60000;
    const due = this.idleBaseAt() + idleMs;
    return due;
  }

  evaluateIdle(now = this.now()) {
    const due = this.idleDueAt(now);
    if (due === null) return null;
    if (now < due) return null;
    if (this.lastAttemptAt && now - this.lastAttemptAt < this.idleRetryMs) return null;
    return { trigger: 'idle', due };
  }

  /** Evaluate the scheduled trigger. */
  evaluateScheduled(now = this.now()) {
    const config = this.getConfig();
    if (!config.enabled || this.isPaused()) return null;
    const scheduled = config.frequency?.scheduled || 'off';
    if (scheduled === 'off') return null;
    if (!this.hasPendingTurns()) return null;
    if (!this.lastActivityAt || this.lastActivityAt <= this.lastDigestAt()) return null;
    if (now - this.lastActivityAt < this.quietMs) return null;

    if (scheduled === 'daily') {
      const { hours, minutes } = parseScheduledTime(config.frequency?.scheduledTime);
      const date = new Date(now);
      const slotToday = new Date(date.getFullYear(), date.getMonth(), date.getDate(), hours, minutes, 0, 0).getTime();
      const today = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`;
      const lastDate = this.ledger.getSetting('lastDailyRunDate', null);
      if (lastDate === today) return null;
      if (now < slotToday) return null;
      return { trigger: 'scheduled', due: slotToday, kind: 'daily' };
    }

    const interval = SCHEDULED_INTERVALS[scheduled];
    if (!interval) return null;
    const base = Math.max(this.lastScheduledAt(), this.lastDigestAt());
    const due = base + interval;
    if (now < due) return null;
    return { trigger: 'scheduled', due, kind: scheduled };
  }

  /** Inspect triggers without starting work. */
  nextIdleAt(now = this.now()) {
    const due = this.idleDueAt(now);
    if (due === null) return null;
    return Math.max(due, this.lastAttemptAt ? this.lastAttemptAt + this.idleRetryMs : 0);
  }

  nextScheduledAt(now = this.now()) {
    const config = this.getConfig();
    if (!config.enabled || this.isPaused()) return null;
    const scheduled = config.frequency?.scheduled || 'off';
    if (scheduled === 'off') return null;
    if (scheduled === 'daily') return nextDailyAt(now, config.frequency?.scheduledTime);
    const interval = SCHEDULED_INTERVALS[scheduled];
    if (!interval) return null;
    return Math.max(this.lastScheduledAt(), this.lastDigestAt()) + interval;
  }

  markScheduledRun(now = this.now()) {
    this.ledger.setSetting('lastScheduledRunAt', new Date(now).toISOString());
    const date = new Date(now);
    this.ledger.setSetting('lastDailyRunDate', `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`);
  }

  /**
   * Evaluate both triggers and start at most one job.
   * @returns {Promise<{trigger:string|null, started:boolean}>}
   */
  async tick(now = this.now()) {
    if (this.ticking) return { trigger: null, started: false };
    this.ticking = true;
    try {
      const due = this.evaluateIdle(now) || this.evaluateScheduled(now);
      if (!due) return { trigger: null, started: false };
      this.lastAttemptAt = now;
      let started = false;
      try {
        started = Boolean(await this.startJob(due.trigger));
      } catch {
        started = false;
      }
      if (started) {
        this.lastTrigger = due.trigger;
        if (due.trigger === 'scheduled') this.markScheduledRun(now);
        else this.ledger.setSetting('lastIdleAttemptAt', new Date(now).toISOString());
      }
      return { trigger: due.trigger, started };
    } finally {
      this.ticking = false;
    }
  }
}
