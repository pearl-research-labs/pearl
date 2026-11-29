import assert from 'node:assert/strict';
import {spawn as realSpawn} from 'node:child_process';
import {EventEmitter} from 'node:events';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

class FakeTaskkill extends EventEmitter {
  constructor() {
    super();
    this.exitCode = null;
    this.signalCode = null;
    this.killed = false;
  }

  kill() {
    this.killed = true;
    return true;
  }

  finish(code) {
    this.exitCode = code;
    this.emit('exit', code, null);
  }
}

function loadShutdown(spawnImpl) {
  const childProcess = {
    spawn:
      spawnImpl ??
      (() => {
        const child = new FakeTaskkill();
        setImmediate(() => child.finish(0));
        return child;
      }),
  };
  return loadSource({child_process: childProcess})('src/main/services/process-shutdown.ts');
}

class FakeProcess extends EventEmitter {
  constructor(exitsOn = [], {exitDelayMs = 0, killResult = true, killError = null} = {}) {
    super();
    this.pid = 4242;
    this.exitCode = null;
    this.signalCode = null;
    this.exitsOn = exitsOn;
    this.exitDelayMs = exitDelayMs;
    this.killResult = killResult;
    this.killError = killError;
    this.signals = [];
  }

  kill(signal) {
    this.signals.push(signal);
    if (this.killError) {
      throw this.killError;
    }
    if (!this.killResult) {
      return false;
    }
    // Emit exit asynchronously so waitForExit's listener and timeout paths are exercised instead of the sync fast path.
    if (this.exitsOn.includes(signal)) {
      const doExit = () => {
        if (this.exitCode === null && this.signalCode === null) {
          this.exit(null, signal);
        }
      };
      if (this.exitDelayMs > 0) {
        setTimeout(doExit, this.exitDelayMs);
      } else {
        setImmediate(doExit);
      }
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
      stopTimeoutMs: 50,
      signalTimeoutMs: 50,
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
    setTimeout(() => proc.exit(0), 10);
  };

  const started = Date.now();
  assert.equal(await shutdownWith(shutdownProcess, proc, {requestStop, stopTimeoutMs: 10_000}), true);
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(proc.signals, []);
  assert.equal(proc.listenerCount('exit'), 0);
});

test('a process that ignores the stop request exits asynchronously after SIGTERM, then SIGKILL, or times out', async () => {
  const {shutdownProcess} = loadShutdown();
  for (const [exitsOn, signals] of [
    [['SIGTERM'], ['SIGTERM']],
    [['SIGKILL'], ['SIGTERM', 'SIGKILL']],
    [[], ['SIGTERM', 'SIGKILL']],
  ]) {
    const proc = new FakeProcess(exitsOn, {exitDelayMs: 15});
    assert.equal(
      await shutdownWith(shutdownProcess, proc, {stopTimeoutMs: 25, signalTimeoutMs: 80}),
      exitsOn.length > 0
    );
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
    const proc = new FakeProcess(['SIGTERM'], {exitDelayMs: 10});
    const started = Date.now();
    assert.equal(await shutdownWith(shutdownProcess, proc, {requestStop, stopTimeoutMs: 10_000}), true);
    assert.ok(Date.now() - started < 2000);
    assert.deepEqual(proc.signals, ['SIGTERM']);
    assert.equal(proc.listenerCount('exit'), 0);
  }
});

test('a hanging requestStop is bounded by stopTimeoutMs, aborted, and escalated', async () => {
  const {shutdownProcess} = loadShutdown();
  const proc = new FakeProcess(['SIGTERM'], {exitDelayMs: 5});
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
      await shutdownWith(shutdownProcess, proc, {requestStop, stopTimeoutMs: 40, signalTimeoutMs: 100}),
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
      setTimeout(() => proc.exit(0), 15);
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
  const proc = new FakeProcess(['SIGKILL'], {exitDelayMs: 5});
  let requested = 0;

  assert.equal(
    await shutdownWith(shutdownProcess, proc, {
      requestStop: async () => {
        requested++;
      },
      skipTerminate: true,
    }),
    true
  );
  assert.equal(requested, 1);
  assert.deepEqual(proc.signals, ['SIGKILL']);
  assert.equal(proc.listenerCount('exit'), 0);
});

test('proc.kill returning false or throwing does not stall for signalTimeoutMs', async () => {
  const {shutdownProcess} = loadShutdown();
  for (const proc of [new FakeProcess([], {killResult: false}), new FakeProcess([], {killError: new Error('EPERM')})]) {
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
  }
});

test('on Windows taskkill uses stdio ignore + windowsHide and console failure skips waiting', async () => {
  const spawned = [];
  let nextExitCode = 0;
  let onSpawn;
  const {shutdownProcess} = loadShutdown((command, args, opts) => {
    spawned.push({command, args, opts});
    const child = new FakeTaskkill();
    const code = nextExitCode;
    onSpawn?.(child);
    setImmediate(() => child.finish(code));
    return child;
  });

  const closing = new FakeProcess();
  nextExitCode = 0;
  onSpawn = () => setTimeout(() => closing.exit(0), 10);
  assert.equal(await shutdownWith(shutdownProcess, closing, {platform: 'win32'}), true);
  assert.deepEqual(spawned[0], {
    command: 'taskkill',
    args: ['/PID', '4242', '/T'],
    opts: {stdio: 'ignore', windowsHide: true},
  });
  assert.deepEqual(closing.signals, []);
  assert.equal(closing.listenerCount('exit'), 0);

  // Console programs have no window so taskkill exits 1 and shutdown escalates immediately to SIGKILL.
  const consoleProgram = new FakeProcess(['SIGKILL'], {exitDelayMs: 5});
  nextExitCode = 1;
  onSpawn = null;
  const started = Date.now();
  assert.equal(await shutdownWith(shutdownProcess, consoleProgram, {platform: 'win32', signalTimeoutMs: 10_000}), true);
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(consoleProgram.signals, ['SIGKILL']);
  assert.equal(consoleProgram.listenerCount('exit'), 0);
});

test('on Windows a hanging taskkill is bounded, killed, and escalated to SIGKILL', async () => {
  const helpers = [];
  const {shutdownProcess} = loadShutdown(() => {
    const hung = new FakeTaskkill();
    helpers.push(hung);
    return hung;
  });

  const proc = new FakeProcess(['SIGKILL'], {exitDelayMs: 5});
  const started = Date.now();
  assert.equal(
    await shutdownWith(shutdownProcess, proc, {
      platform: 'win32',
      requestStop: async () => {
        throw new Error('ECONNREFUSED');
      },
      stopTimeoutMs: 20,
      signalTimeoutMs: 40,
    }),
    true
  );
  assert.ok(Date.now() - started < 2000);
  assert.equal(helpers.length, 1);
  assert.equal(helpers[0].killed, true);
  assert.deepEqual(proc.signals, ['SIGKILL']);
  assert.equal(proc.listenerCount('exit'), 0);
});

test('on Windows taskkill error event or sync spawn throw falls through to SIGKILL', async () => {
  const {shutdownProcess: shutdownOnError} = loadShutdown(() => {
    const helper = new FakeTaskkill();
    setImmediate(() => helper.emit('error', new Error('ENOENT')));
    return helper;
  });
  const proc1 = new FakeProcess(['SIGKILL'], {exitDelayMs: 5});
  assert.equal(
    await shutdownWith(shutdownOnError, proc1, {
      platform: 'win32',
      requestStop: async () => {
        throw new Error('ECONNREFUSED');
      },
      signalTimeoutMs: 10_000,
    }),
    true
  );
  assert.deepEqual(proc1.signals, ['SIGKILL']);
  assert.equal(proc1.listenerCount('exit'), 0);

  const {shutdownProcess: shutdownOnThrow} = loadShutdown(() => {
    throw new Error('spawn ENOENT');
  });
  const proc2 = new FakeProcess(['SIGKILL'], {exitDelayMs: 5});
  assert.equal(
    await shutdownWith(shutdownOnThrow, proc2, {
      platform: 'win32',
      requestStop: async () => {
        throw new Error('ECONNREFUSED');
      },
      signalTimeoutMs: 10_000,
    }),
    true
  );
  assert.deepEqual(proc2.signals, ['SIGKILL']);
  assert.equal(proc2.listenerCount('exit'), 0);
});

test('on Windows child exit before or during taskkill skips taskkill/SIGKILL and avoids reused PIDs', async () => {
  let spawnCount = 0;
  let helper;
  const {shutdownProcess} = loadShutdown(() => {
    spawnCount++;
    helper = new FakeTaskkill();
    return helper;
  });

  // Case 1: child exits while requestStop rejects — taskkill must never be spawned for the dead PID.
  const exitedBeforeTaskkill = new FakeProcess();
  assert.equal(
    await shutdownWith(shutdownProcess, exitedBeforeTaskkill, {
      platform: 'win32',
      requestStop: async () => {
        exitedBeforeTaskkill.exit(0);
        throw new Error('ECONNRESET');
      },
    }),
    true
  );
  assert.equal(spawnCount, 0);
  assert.deepEqual(exitedBeforeTaskkill.signals, []);
  assert.equal(exitedBeforeTaskkill.listenerCount('exit'), 0);

  // Case 2: child exits while taskkill is running — returns true immediately without SIGKILL.
  const exitedDuringTaskkill = new FakeProcess();
  const started = Date.now();
  const promise = shutdownWith(shutdownProcess, exitedDuringTaskkill, {
    platform: 'win32',
    requestStop: async () => {
      throw new Error('ECONNREFUSED');
    },
    signalTimeoutMs: 10_000,
  });
  setTimeout(() => exitedDuringTaskkill.exit(0), 15);
  assert.equal(await promise, true);
  assert.ok(Date.now() - started < 2000);
  assert.equal(spawnCount, 1);
  assert.equal(helper.killed, true);
  assert.deepEqual(exitedDuringTaskkill.signals, []);
  assert.equal(exitedDuringTaskkill.listenerCount('exit'), 0);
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
      setTimeout(() => alive.delete(101), 15);
    }
    if (signal === 'SIGKILL') {
      alive.delete(pid);
    }
    return true;
  };

  try {
    await terminatePids([101, 202, 101], 60, 10);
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
