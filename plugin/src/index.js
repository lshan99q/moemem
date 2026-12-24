/**
 * dsh-moemem host plugin entry (CONTRACT.md §4).
 * Registers the HTTP API on the DSH webServer and captures session events.
 */
import { MoememRuntime } from './runtime.js';
import { createHttpAdapter } from './http.js';

export const name = 'dsh-moemem';
export const inject = ['webServer'];

export function apply(ctx, config = {}) {
  const logger = ctx.logger ?? console;
  const runtime = new MoememRuntime({ config: config || {}, logger });

  const adapter = createHttpAdapter(runtime, { logger });
  ctx.effect(() => ctx.webServer.register({
    kind: 'prefix',
    path: '/api/moemem',
    auth: 'required',
    handler: adapter,
  }), 'moemem: http api');

  ctx.on('session/event', (session, event) => {
    try {
      runtime.captureSessionEvent(session, event);
    } catch (error) {
      logger?.warn?.(`[moemem] failed to capture session event: ${error.message}`);
    }
  });

  ctx.effect(() => () => {
    try {
      runtime.dispose();
    } catch (error) {
      logger?.warn?.(`[moemem] failed to dispose runtime: ${error.message}`);
    }
  }, 'moemem: runtime');

  runtime.start();
  logger?.info?.('[moemem] plugin loaded');
}

export default { name, inject, apply };
