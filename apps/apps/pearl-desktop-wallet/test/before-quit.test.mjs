import assert from 'node:assert/strict';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

const {createBeforeQuitHandler} = loadSource()('src/main/services/before-quit.ts');

function createQuitEvent() {
  let prevented = false;
  return {
    event: {
      preventDefault() {
        prevented = true;
      },
    },
    get prevented() {
      return prevented;
    },
  };
}

test('prevents initial and repeat before-quit events until cleanup finishes, then quits once', async () => {
  let resolveCleanup;
  let cleanupCalls = 0;
  let quitCalls = 0;

  const handler = createBeforeQuitHandler(
    () => {
      cleanupCalls++;
      return new Promise(resolve => {
        resolveCleanup = resolve;
      });
    },
    () => {
      quitCalls++;
    }
  );

  const first = createQuitEvent();
  handler(first.event);
  assert.equal(first.prevented, true);
  assert.equal(cleanupCalls, 1);
  assert.equal(quitCalls, 0);

  // Repeat before-quit while cleanup is still running must also be prevented and must not re-run cleanup.
  const repeat = createQuitEvent();
  handler(repeat.event);
  assert.equal(repeat.prevented, true);
  assert.equal(cleanupCalls, 1);
  assert.equal(quitCalls, 0);

  resolveCleanup();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(quitCalls, 1);

  // Re-entered before-quit triggered by app.quit() is allowed through.
  const finalEvent = createQuitEvent();
  handler(finalEvent.event);
  assert.equal(finalEvent.prevented, false);
  assert.equal(cleanupCalls, 1);
});

test('still finishes quitting when cleanup rejects', async () => {
  let quitCalls = 0;
  const handler = createBeforeQuitHandler(
    async () => {
      throw new Error('shutdown boom');
    },
    () => {
      quitCalls++;
    }
  );

  const first = createQuitEvent();
  handler(first.event);
  assert.equal(first.prevented, true);

  await new Promise(resolve => setImmediate(resolve));
  assert.equal(quitCalls, 1);

  const finalEvent = createQuitEvent();
  handler(finalEvent.event);
  assert.equal(finalEvent.prevented, false);
});
