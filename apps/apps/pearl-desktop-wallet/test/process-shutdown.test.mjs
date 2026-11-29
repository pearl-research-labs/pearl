import assert from 'node:assert/strict';
import {spawn as realSpawn} from 'node:child_process';
import {EventEmitter} from 'node:events';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

function loadShutdown(spawnImpl) {
  const mocks = spawnImpl ? {child_process: {spawn: spawnImpl}} : {};
  return loadSource(mocks)('src/main/services/process-shutdown.ts');
}

class FakeProcess extends EventEmitter {
  constructor(exitsOn = [], {killResult = true, killError = null, emitErrorOnKill = null, onKill = null} = {}) {
    super();
    this.pid = 4242;
    this.exitCode = null;
    this.signalCode = null;
    this.exitsOn = exitsOn;
    this.killResult = killResult;
    this.killError = killError;
    this.emitErrorOnKill = emitErrorOnKill;
    this.onKill = onKill;
    this.signals = [];
  }

  kill(signal) {
    this.signals.push(signal);
    this.onKill?.(signal, this);
    if (this.killError) {
      throw this.killError;
    }
    if (this.emitErrorOnKill) {
      // Mirror Node's ChildProcess.prototype.kill emitting 'error' synchronously on EPERM.
      this.emit('error', this.emitErrorOnKill);
      return false;
    }
    if (!this.killResult) {
      return false;
    }
    // Emit exit via setImmediate so waitForExit's listener path is exercised without timing races.
    if (this.exitsOn.includes(signal)) {
      setImmediate(() => {
        if (this.exitCode === null && this.signalCode === null) {
          this.exit(null, signal);
        }
      });
    }
    return true;
  }

  exit(code, signal = null) {
    this.exitCode = code;
    this.signalCode = signal;
    this.emit('exit', code, signal);
  }
}

async function shutdownWith(shutdownProcess, proc, {platform = 'linux', ...options} = {}) {
  const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  Object.defineProperty(process, 'platform', {...realPlatform, value: platform});
  try {
    return await shutdownProcess(proc, {
      requestStop: async () => {},
      stopTimeoutMs: 25,
      signalTimeoutMs: 25,
      ...options,
    });
  } finally {
    Object.defineProperty(process, 'platform', realPlatform);
  }
}

test('already-exited process or missing pid returns immediately without calling requestStop', async () => {
  const {shutdownProcess} = loadShutdown();
  let called = 0;

  const exited = new FakeProcess();
  exited.exitCode = 0;
  assert.equal(
    await shutdownWith(shutdownProcess, exited, {
      requestStop: async () => {
        called++;
      },
    }),
    true
  );

  const noPid = new FakeProcess();
  noPid.pid = undefined;
  assert.equal(
    await shutdownWith(shutdownProcess, noPid, {
      requestStop: async () => {
        called++;
      },
    }),
    true
  );

  assert.equal(called, 0);
  assert.equal(exited.listenerCount('exit'), 0);
  assert.equal(noPid.listenerCount('exit'), 0);
});

test('a process that exits when asked to stop is not signalled', async () => {
  const {shutdownProcess} = loadShutdown();
  const proc = new FakeProcess();
  const requestStop = async () => {
    setImmediate(() => proc.exit(0));
  };

  const started = Date.now();
  assert.equal(await shutdownWith(shutdownProcess, proc, {requestStop, stopTimeoutMs: 10_000}), true);
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(proc.signals, []);
  assert.equal(proc.listenerCount('exit'), 0);
});

test('a process that ignores the stop request exits asynchronously after SIGTERM, then SIGKILL, or times out', async () => {
  const {shutdownProcess} = loadShutdown();
  for (const [exitsOn, signals, signalTimeoutMs] of [
    [['SIGTERM'], ['SIGTERM'], 2000],
    [['SIGKILL'], ['SIGTERM', 'SIGKILL'], 20],
    [[], ['SIGTERM', 'SIGKILL'], 20],
  ]) {
    const proc = new FakeProcess(exitsOn);
    assert.equal(await shutdownWith(shutdownProcess, proc, {stopTimeoutMs: 15, signalTimeoutMs}), exitsOn.length > 0);
    assert.deepEqual(proc.signals, signals);
    assert.equal(proc.listenerCount('exit'), 0);
  }
});

test('a stop request that rejects, throws synchronously, or gets HTTP 429 is not waited for', async () => {
  const {shutdownProcess} = loadShutdown();
  const failures = [
    async () => {
      throw new Error('connect ECONNREFUSED');
    },
    () => {
      throw new Error('sync stop failure');
    },
    async () => {
      throw new Error('RPC call failed (HTTP 429): http://127.0.0.1:8335 Request failed with status code 429');
    },
  ];

  for (const requestStop of failures) {
    const proc = new FakeProcess(['SIGTERM']);
    const started = Date.now();
    assert.equal(
      await shutdownWith(shutdownProcess, proc, {requestStop, stopTimeoutMs: 10_000, signalTimeoutMs: 2000}),
      true
    );
    assert.ok(Date.now() - started < 2000);
    assert.deepEqual(proc.signals, ['SIGTERM']);
    assert.equal(proc.listenerCount('exit'), 0);
  }
});

test('a hanging requestStop is bounded by stopTimeoutMs, aborted, and escalated', async () => {
  const {shutdownProcess} = loadShutdown();
  const proc = new FakeProcess(['SIGTERM']);
  let aborted = false;
  let rejectLate;
  const unhandled = [];
  const onUnhandled = err => unhandled.push(err);
  process.on('unhandledRejection', onUnhandled);

  try {
    const requestStop = signal => {
      signal?.addEventListener('abort', () => {
        aborted = true;
      });
      return new Promise((_, reject) => {
        rejectLate = reject;
      });
    };

    const started = Date.now();
    assert.equal(
      await shutdownWith(shutdownProcess, proc, {requestStop, stopTimeoutMs: 20, signalTimeoutMs: 2000}),
      true
    );
    assert.ok(Date.now() - started < 2000);
    assert.equal(aborted, true);
    assert.deepEqual(proc.signals, ['SIGTERM']);
    assert.equal(proc.listenerCount('exit'), 0);

    // Trigger a late rejection after timeout to confirm no unhandled rejection escapes.
    rejectLate(new Error('late socket reset'));
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(unhandled, []);
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

test('child exit during a hung requestStop returns immediately without signalling or unhandled rejections', async () => {
  const {shutdownProcess} = loadShutdown();
  const proc = new FakeProcess();
  let aborted = false;
  let rejectLate;
  const unhandled = [];
  const onUnhandled = err => unhandled.push(err);
  process.on('unhandledRejection', onUnhandled);

  try {
    const requestStop = signal => {
      signal?.addEventListener('abort', () => {
        aborted = true;
      });
      setImmediate(() => proc.exit(0));
      return new Promise((_, reject) => {
        rejectLate = reject;
      });
    };

    const started = Date.now();
    assert.equal(await shutdownWith(shutdownProcess, proc, {requestStop, stopTimeoutMs: 10_000}), true);
    assert.ok(Date.now() - started < 2000);
    assert.equal(aborted, true);
    assert.deepEqual(proc.signals, []);
    assert.equal(proc.listenerCount('exit'), 0);

    rejectLate(new Error('late ECONNRESET'));
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(unhandled, []);
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
});

test('skipping the termination request calls requestStop first and then goes straight to SIGKILL', async () => {
  const {shutdownProcess} = loadShutdown();
  const proc = new FakeProcess(['SIGKILL']);
  let requested = 0;

  assert.equal(
    await shutdownWith(shutdownProcess, proc, {
      requestStop: async () => {
        requested++;
      },
      stopTimeoutMs: 15,
      signalTimeoutMs: 2000,
      skipTerminate: true,
    }),
    true
  );
  assert.equal(requested, 1);
  assert.deepEqual(proc.signals, ['SIGKILL']);
  assert.equal(proc.listenerCount('exit'), 0);
});

test('proc.kill failing via error event, throw, or false does not stall for signalTimeoutMs', async () => {
  const {shutdownProcess} = loadShutdown();
  const cases = [
    new FakeProcess([], {killResult: false}),
    new FakeProcess([], {killError: new Error('EPERM')}),
    new FakeProcess([], {emitErrorOnKill: Object.assign(new Error('kill EPERM'), {code: 'EPERM'})}),
  ];
  for (const proc of cases) {
    const started = Date.now();
    assert.equal(
      await shutdownWith(shutdownProcess, proc, {
        requestStop: async () => {
          throw new Error('ECONNREFUSED');
        },
        signalTimeoutMs: 10_000,
      }),
      false
    );
    assert.ok(Date.now() - started < 2000);
    assert.deepEqual(proc.signals, ['SIGTERM', 'SIGKILL']);
    assert.equal(proc.listenerCount('exit'), 0);
    assert.equal(proc.listenerCount('error'), 0);
  }
});

test('UV_ESRCH kill returning false waits briefly for imminent exit event', async () => {
  const {shutdownProcess} = loadShutdown();

  // Case 1: process exits in kernel right before SIGTERM; exit fires next tick without escalating to SIGKILL.
  const exitedOnTerm = new FakeProcess([], {
    killResult: false,
    onKill: (sig, proc) => {
      if (sig === 'SIGTERM') {
        setImmediate(() => proc.exit(0));
      }
    },
  });
  assert.equal(
    await shutdownWith(shutdownProcess, exitedOnTerm, {
      requestStop: async () => {
        throw new Error('ECONNREFUSED');
      },
      signalTimeoutMs: 2000,
    }),
    true
  );
  assert.deepEqual(exitedOnTerm.signals, ['SIGTERM']);
  assert.equal(exitedOnTerm.listenerCount('exit'), 0);

  // Case 2: process exits in kernel right before SIGKILL; resolves true once next-tick exit arrives.
  const exitedOnKill = new FakeProcess([], {
    killResult: false,
    onKill: (sig, proc) => {
      if (sig === 'SIGKILL') {
        setImmediate(() => proc.exit(0));
      }
    },
  });
  assert.equal(
    await shutdownWith(shutdownProcess, exitedOnKill, {
      requestStop: async () => {
        throw new Error('ECONNREFUSED');
      },
      skipTerminate: true,
      signalTimeoutMs: 2000,
    }),
    true
  );
  assert.deepEqual(exitedOnKill.signals, ['SIGKILL']);
  assert.equal(exitedOnKill.listenerCount('exit'), 0);
});

test('on Windows shutdown never spawns taskkill, waits for stop RPC flush, and escalates directly to SIGKILL on failure', async () => {
  let spawnCalls = 0;
  const {shutdownProcess} = loadShutdown(() => {
    spawnCalls++;
    throw new Error('taskkill must not be spawned');
  });

  // Accepted stop RPC flushes and exits cleanly without SIGKILL or taskkill.
  const flushing = new FakeProcess();
  assert.equal(
    await shutdownWith(shutdownProcess, flushing, {
      platform: 'win32',
      requestStop: async () => {
        setImmediate(() => flushing.exit(0));
      },
      stopTimeoutMs: 2000,
      signalTimeoutMs: 2000,
    }),
    true
  );
  assert.equal(spawnCalls, 0);
  assert.deepEqual(flushing.signals, []);
  assert.equal(flushing.listenerCount('exit'), 0);

  // Failed stop RPC escalates directly to SIGKILL (TerminateProcess) without spawning taskkill.
  const stuck = new FakeProcess(['SIGKILL']);
  assert.equal(
    await shutdownWith(shutdownProcess, stuck, {
      platform: 'win32',
      requestStop: async () => {
        throw new Error('ECONNREFUSED');
      },
      stopTimeoutMs: 10_000,
      signalTimeoutMs: 2000,
    }),
    true
  );
  assert.equal(spawnCalls, 0);
  assert.deepEqual(stuck.signals, ['SIGKILL']);
  assert.equal(stuck.listenerCount('exit'), 0);

  // Child exiting while stop RPC fails skips SIGKILL too.
  const alreadyGone = new FakeProcess();
  assert.equal(
    await shutdownWith(shutdownProcess, alreadyGone, {
      platform: 'win32',
      requestStop: async () => {
        alreadyGone.exit(0);
        throw new Error('ECONNRESET');
      },
    }),
    true
  );
  assert.equal(spawnCalls, 0);
  assert.deepEqual(alreadyGone.signals, []);
  assert.equal(alreadyGone.listenerCount('exit'), 0);
});

test('post-acceptance flush wait starts when stop RPC is delivered rather than when request begins', async () => {
  const {shutdownProcess} = loadShutdown();
  const proc = new FakeProcess(['SIGKILL']);
  let flushTimer;
  try {
    const exited = await shutdownWith(shutdownProcess, proc, {
      platform: 'win32',
      stopTimeoutMs: 120,
      signalTimeoutMs: 500,
      requestStop: () =>
        new Promise(resolve => {
          setTimeout(() => {
            flushTimer = setTimeout(() => {
              if (proc.exitCode === null && proc.signalCode === null) {
                proc.exit(0);
              }
            }, 60);
            resolve();
          }, 80);
        }),
    });
    assert.equal(exited, true);
    assert.deepEqual(proc.signals, []);
    assert.equal(proc.listenerCount('exit'), 0);
  } finally {
    clearTimeout(flushTimer);
  }
});

test('real child process exits asynchronously on SIGTERM with no leaked exit listeners', async () => {
  if (process.platform === 'win32') {
    return;
  }
  const {shutdownProcess} = loadSource({})('src/main/services/process-shutdown.ts');
  const child = realSpawn(
    process.execPath,
    [
      '-e',
      'process.on("SIGTERM", () => setTimeout(() => process.exit(0), 20)); process.stdout.write("ready\\n"); setInterval(() => {}, 1000);',
    ],
    {stdio: ['ignore', 'pipe', 'ignore']}
  );

  try {
    await new Promise((resolve, reject) => {
      child.stdout.on('data', chunk => {
        if (chunk.toString().includes('ready')) resolve();
      });
      child.once('exit', code => reject(new Error(`child exited before ready (code ${code})`)));
    });

    const exited = await shutdownProcess(child, {
      requestStop: async () => {
        throw new Error('ECONNREFUSED');
      },
      stopTimeoutMs: 500,
      signalTimeoutMs: 2000,
    });
    assert.equal(exited, true);
    assert.equal(child.exitCode, 0);
    assert.equal(child.listenerCount('exit'), 0);
  } finally {
    if (child.exitCode === null && child.signalCode === null) {
      child.kill('SIGKILL');
    }
  }
});

test('terminatePids sends SIGTERM first and only SIGKILLs survivors', async () => {
  const {terminatePids} = loadShutdown();
  const alive = new Set([101, 202]);
  const calls = [];
  const realKill = process.kill;
  process.kill = (pid, signal) => {
    calls.push([pid, signal]);
    if (signal === 0) {
      if (!alive.has(pid)) {
        const err = new Error('ESRCH');
        err.code = 'ESRCH';
        throw err;
      }
      return true;
    }
    if (signal === 'SIGTERM' && pid === 101) {
      // Remove 101 deterministically via setImmediate so there is no real-time race with timeoutMs.
      setImmediate(() => alive.delete(101));
    }
    if (signal === 'SIGKILL') {
      alive.delete(pid);
    }
    return true;
  };

  try {
    await terminatePids([101, 202, 101, process.pid], 30, 5);
    assert.deepEqual(
      calls.filter(([, sig]) => sig !== 0),
      [
        [101, 'SIGTERM'],
        [202, 'SIGTERM'],
        [202, 'SIGKILL'],
      ]
    );
  } finally {
    process.kill = realKill;
  }
});

test('terminatePids drops EPERM pids without stalling or sending SIGKILL and respects AbortSignal', async () => {
  const {terminatePids} = loadShutdown();
  const calls = [];
  const realKill = process.kill;
  process.kill = (pid, signal) => {
    calls.push([pid, signal]);
    if (pid === 303) {
      const err = new Error('EPERM');
      err.code = 'EPERM';
      throw err;
    }
    return true;
  };

  try {
    const started = Date.now();
    await terminatePids([303], 10_000, 10);
    assert.ok(Date.now() - started < 1000, 'EPERM pid must not stall for timeoutMs');
    assert.deepEqual(calls, [[303, 'SIGTERM']]);

    calls.length = 0;
    const ac = new AbortController();
    const pending = terminatePids([404], 10_000, 50, ac.signal);
    setImmediate(() => ac.abort());
    const abortStart = Date.now();
    await pending;
    assert.ok(Date.now() - abortStart < 1000, 'abort must exit terminatePids promptly');
    assert.deepEqual(
      calls.filter(([, sig]) => sig !== 0),
      [[404, 'SIGTERM']]
    );
  } finally {
    process.kill = realKill;
  }
});
