import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

const {shutdownProcess} = loadSource()('src/main/services/process-shutdown.ts');

class FakeProcess extends EventEmitter {
  constructor(exitsOn = [], options = {}) {
    super();
    this.pid = Object.hasOwn(options, 'pid') ? options.pid : 4242;
    this.exitCode = options.exitCode ?? null;
    this.signalCode = options.signalCode ?? null;
    this.exitsOn = exitsOn;
    this.killResult = options.killResult ?? true;
    this.signals = [];
    this.stdout = new EventEmitter();
    this.stderr = new EventEmitter();
  }

  kill(signal) {
    this.signals.push(signal);
    const result = typeof this.killResult === 'function' ? this.killResult(signal) : this.killResult;
    if (this.exitsOn.includes(signal)) {
      setImmediate(() => this.exit(null, signal));
    }
    return result;
  }

  exit(code, signal = null) {
    if (this.exitCode !== null || this.signalCode !== null) return;
    this.exitCode = code;
    this.signalCode = signal;
    this.emit('exit', code, signal);
    this.emit('close', code, signal);
  }
}

async function shutdown(proc, {platform = 'linux', ...options} = {}) {
  const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  Object.defineProperty(process, 'platform', {...realPlatform, value: platform});
  try {
    return await shutdownProcess(proc, {
      requestStop: async () => {},
      stopTimeoutMs: 40,
      signalTimeoutMs: 40,
      ...options,
    });
  } finally {
    Object.defineProperty(process, 'platform', realPlatform);
  }
}

function loadWalletProcess(mocks = {}) {
  return loadSource({
    child_process: {
      spawn: () => {
        throw new Error('unexpected spawn');
      },
    },
    electron: {app: {isPackaged: false}},
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({rpcPort: 8335, walletFlag: '', dataSubdir: 'mainnet'}),
    },
    './setup-file': {
      removeSetupFile: () => {},
      setupFileGeneration: () => 1,
      untrackSetupFile: () => {},
      writeSetupFile: () => '/tmp/wallet-setup.json',
      removeRpcConfigFile: () => {},
      rpcConfigFileGeneration: () => 1,
      untrackRpcConfigFile: () => {},
      writeRpcConfigFile: () => '/tmp/oyster-rpc.conf',
    },
    './wallet-service/wallet-service': {},
    ...mocks,
  })('src/main/services/wallet-process.ts').WalletProcess;
}

test('a process that has already exited or has no pid is skipped immediately', async () => {
  for (const proc of [new FakeProcess([], {exitCode: 0}), new FakeProcess([], {pid: undefined})]) {
    let called = false;
    const result = await shutdown(proc, {
      requestStop: async () => {
        called = true;
      },
      stopTimeoutMs: 10_000,
    });
    assert.equal(result, true);
    assert.equal(called, false);
    assert.deepEqual(proc.signals, []);
  }
});

test('a process that exits when asked to stop is not signalled', async () => {
  const proc = new FakeProcess();
  const requestStop = async () => {
    setTimeout(() => proc.exit(0), 5);
  };

  assert.equal(await shutdown(proc, {requestStop, stopTimeoutMs: 10_000}), true);
  assert.deepEqual(proc.signals, []);
});

test('a process that exits while requestStop is still pending resolves immediately', async () => {
  const proc = new FakeProcess();
  let rejectPending;
  const requestStop = () =>
    new Promise((_resolve, reject) => {
      rejectPending = reject;
      setTimeout(() => proc.exit(0), 10);
    });

  const started = Date.now();
  assert.equal(await shutdown(proc, {requestStop, stopTimeoutMs: 10_000}), true);
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(proc.signals, []);

  // A late rejection after the process already exited must not become an unhandled rejection.
  rejectPending(new Error('socket hang up'));
  await new Promise(resolve => setImmediate(resolve));
});

test('a hanging requestStop is bounded by stopTimeoutMs', async () => {
  const proc = new FakeProcess(['SIGTERM']);
  const requestStop = () => new Promise(() => {});

  const started = Date.now();
  assert.equal(await shutdown(proc, {requestStop, stopTimeoutMs: 30, signalTimeoutMs: 100}), true);
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(proc.signals, ['SIGTERM']);
});

test('a process that ignores the stop request is terminated, then killed', async () => {
  for (const [exitsOn, signals] of [
    [['SIGTERM'], ['SIGTERM']],
    [['SIGKILL'], ['SIGTERM', 'SIGKILL']],
    [[], ['SIGTERM', 'SIGKILL']],
  ]) {
    const proc = new FakeProcess(exitsOn);
    assert.equal(await shutdown(proc), exitsOn.length > 0);
    assert.deepEqual(proc.signals, signals);
  }
});

test('a stop request that throws synchronously or rejects is not waited for', async () => {
  for (const requestStop of [
    async () => {
      throw new Error('connect ECONNREFUSED');
    },
    () => {
      throw new Error('sync failure');
    },
  ]) {
    const proc = new FakeProcess(['SIGTERM']);
    const started = Date.now();
    assert.equal(await shutdown(proc, {requestStop, stopTimeoutMs: 10_000}), true);
    assert.ok(Date.now() - started < 2000);
    assert.deepEqual(proc.signals, ['SIGTERM']);
  }
});

test('when SIGTERM returns false shutdown escalates to SIGKILL without waiting signalTimeoutMs', async () => {
  const proc = new FakeProcess(['SIGKILL'], {killResult: signal => signal !== 'SIGTERM'});

  const started = Date.now();
  assert.equal(await shutdown(proc, {stopTimeoutMs: 10, signalTimeoutMs: 10_000}), true);
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(proc.signals, ['SIGTERM', 'SIGKILL']);
});

test('skipping the termination request goes straight to SIGKILL', async () => {
  const proc = new FakeProcess(['SIGKILL']);

  assert.equal(await shutdown(proc, {skipTerminate: true}), true);
  assert.deepEqual(proc.signals, ['SIGKILL']);
});

test('on Windows shutdown skips SIGTERM and escalates from RPC stop straight to SIGKILL', async () => {
  const graceful = new FakeProcess();
  assert.equal(
    await shutdown(graceful, {
      platform: 'win32',
      requestStop: async () => {
        setTimeout(() => graceful.exit(0), 5);
      },
      stopTimeoutMs: 10_000,
    }),
    true
  );
  assert.deepEqual(graceful.signals, []);

  const stubborn = new FakeProcess(['SIGKILL']);
  assert.equal(await shutdown(stubborn, {platform: 'win32', stopTimeoutMs: 10, signalTimeoutMs: 100}), true);
  assert.deepEqual(stubborn.signals, ['SIGKILL']);

  // ECONNREFUSED on Windows does not stall for stopTimeoutMs before escalating.
  const refused = new FakeProcess(['SIGKILL']);
  const started = Date.now();
  assert.equal(
    await shutdown(refused, {
      platform: 'win32',
      requestStop: async () => {
        throw new Error('Cannot connect to RPC server: http://127.0.0.1:8335');
      },
      stopTimeoutMs: 10_000,
      signalTimeoutMs: 100,
    }),
    true
  );
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(refused.signals, ['SIGKILL']);

  // A socket hang-up while flushing waits out the stop budget instead of hard-killing immediately, even with skipTerminate.
  for (const skipTerminate of [false, true]) {
    const flushing = new FakeProcess();
    assert.equal(
      await shutdown(flushing, {
        platform: 'win32',
        skipTerminate,
        requestStop: async () => {
          setTimeout(() => flushing.exit(0), 15);
          throw new Error('RPC call failed: http://127.0.0.1:8335 socket hang up');
        },
        stopTimeoutMs: 500,
        signalTimeoutMs: 100,
      }),
      true
    );
    assert.deepEqual(flushing.signals, []);
  }
});

test('a throwing proc.kill does not reject shutdownProcess', async () => {
  const proc = new FakeProcess();
  proc.kill = signal => {
    proc.signals.push(signal);
    throw new Error('ESRCH');
  };

  assert.equal(await shutdown(proc, {stopTimeoutMs: 10, signalTimeoutMs: 20}), false);
  assert.deepEqual(proc.signals, ['SIGTERM', 'SIGKILL']);
});

test('a failed shutdown preserves the live handle and prevents a replacement', async () => {
  const proc = new FakeProcess();
  const WalletProcess = loadWalletProcess({
    './process-shutdown': {shutdownProcess: async () => false},
    child_process: {spawn: () => proc},
  });
  const wallet = new WalletProcess({dataDir: '/tmp/w', rpcUser: 'u', rpcPassword: 'p'}, {getBalance: async () => 1});
  wallet.getBinaryPath = () => '/fake/oyster';
  const started = await wallet.spawnAndWaitForReady('/fake/oyster', wallet.startGeneration);
  assert.equal(started.success, true);
  proc.emit('error', new Error('kill failed'));
  await assert.rejects(wallet.stop(), /still running/);
  assert.equal(wallet.process, proc);
  assert.ok(wallet.isRunning());
  await assert.rejects(wallet.killExistingWalletProcesses(), /still running/);
  proc.exit(0);
  assert.equal(wallet.process, null);
});

test('concurrent WalletProcess.stop calls share one shutdown and clear state afterward', async () => {
  const WalletProcess = loadWalletProcess();
  let activeProc = new FakeProcess();
  let stopCalls = 0;
  let inFlightStops = 0;
  const walletProcess = new WalletProcess(
    {},
    {
      stopDaemon: async () => {
        stopCalls++;
        inFlightStops++;
        if (inFlightStops > 1) throw new Error('connect ECONNREFUSED');
        const target = activeProc;
        setTimeout(() => {
          inFlightStops--;
          target.exit(0);
        }, 25);
      },
    }
  );
  walletProcess.process = activeProc;

  const first = walletProcess.stop();
  assert.equal(walletProcess.isStopping(), true);
  const second = walletProcess.stop({force: true});
  assert.equal(first, second);
  await Promise.all([first, second]);

  assert.equal(walletProcess.isStopping(), false);
  assert.equal(stopCalls, 1);
  assert.deepEqual(activeProc.signals, []);
  assert.equal(activeProc.exitCode, 0);

  // Subsequent stop on a fresh process runs a new shutdown.
  activeProc = new FakeProcess();
  walletProcess.process = activeProc;
  await walletProcess.stop();
  assert.equal(stopCalls, 2);
  assert.deepEqual(activeProc.signals, []);
  assert.equal(activeProc.exitCode, 0);
});

test('concurrent WalletProcess.stop calls coalesce setupChild teardown too', async () => {
  const WalletProcess = loadWalletProcess();
  const setupChild = new FakeProcess(['SIGTERM']);
  const walletProcess = new WalletProcess({}, {stopDaemon: async () => {}});
  walletProcess.setupChild = setupChild;
  walletProcess.setupFile = '/tmp/wallet-setup.json';

  const first = walletProcess.stop();
  const second = walletProcess.stop();
  assert.equal(first, second);
  await Promise.all([first, second]);

  assert.deepEqual(setupChild.signals, ['SIGTERM']);
  assert.equal(walletProcess.isStopping(), false);
});

test('WalletProcess.stop during pre-spawn startup delay prevents spawning an orphan daemon', async () => {
  let spawnCalls = 0;
  const WalletProcess = loadWalletProcess({
    child_process: {
      spawn: () => {
        spawnCalls++;
        return new FakeProcess();
      },
    },
    fs: {
      existsSync: () => true,
      accessSync: () => {},
      constants: {F_OK: 0, X_OK: 1},
    },
  });

  const walletProcess = new WalletProcess(
    {dataDir: '/tmp/w', rpcUser: 'u', rpcPassword: 'p'},
    {getBalance: async () => 0, stopDaemon: async () => {}}
  );
  walletProcess.getBinaryPath = () => '/fake/oyster';
  walletProcess.killExistingWalletProcesses = async () => {
    await new Promise(resolve => setTimeout(resolve, 20));
  };

  const startPromise = walletProcess.start();
  await new Promise(resolve => setTimeout(resolve, 5));
  await walletProcess.stop();

  const result = await startPromise;
  assert.equal(result.success, false);
  assert.equal(spawnCalls, 0);
  assert.equal(walletProcess.isRunning(), false);
});

test('WalletProcess.stop during startup polling stops the spawned daemon and does not mark it running', async () => {
  let spawnedProc;
  const WalletProcess = loadWalletProcess({
    child_process: {
      spawn: () => {
        spawnedProc = new FakeProcess();
        return spawnedProc;
      },
    },
  });

  let stopCalls = 0;
  const walletProcess = new WalletProcess(
    {dataDir: '/tmp/w', rpcUser: 'u', rpcPassword: 'p'},
    {
      getBalance: async () => {
        throw new Error('ECONNREFUSED');
      },
      stopDaemon: async () => {
        stopCalls++;
        setTimeout(() => spawnedProc.exit(0), 10);
      },
    }
  );
  walletProcess.getBinaryPath = () => '/fake/oyster';
  walletProcess.killExistingWalletProcesses = async () => {};

  const startPromise = walletProcess.start();
  // Wait for spawn to happen (after the 500ms settle delay).
  while (!spawnedProc) {
    await new Promise(resolve => setTimeout(resolve, 20));
  }

  await walletProcess.stop();
  const result = await startPromise;
  assert.equal(result.success, false);
  assert.equal(stopCalls, 1);
  assert.equal(spawnedProc.exitCode, 0);
  assert.equal(walletProcess.isRunning(), false);
});

test('orphan detection recognizes the actual mainnet and testnet launch arguments', () => {
  const {parseOrphanDaemons} = loadSource()('src/main/services/orphan-daemon.ts');
  const binary = '/Applications/Pearl Wallet/bin/oyster';
  const dir = '/tmp/Pearl Wallet';
  for (const walletFlag of ['', '--testnet2']) {
    const WalletProcess = loadWalletProcess({
      '../config/network-config': {getCurrentNetworkConfig: () => ({rpcPort: 8335, walletFlag})},
    });
    const command = dataDir => {
      const wallet = new WalletProcess({dataDir}, {});
      return [binary, ...wallet.getWalletArgs(dataDir + '/rpc.conf')].join(' ');
    };
    const output = [`501 ${command(dir)}`, `502 ${command(dir + ' backup')}`, `503 ${command(dir + ' --testnet2')}`].join('\n');
    assert.deepEqual(parseOrphanDaemons(output, binary, dir, []), [501]);
  }
});
