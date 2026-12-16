import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {EventEmitter} from 'node:events';
import {mkdtempSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

const BINARY = '/Applications/Pearl Wallet.app/Contents/Resources/bin/oyster-darwin-arm64';
const DATA_DIR = '/Users/me/Library/Application Support/@pearl/pearl-desktop-wallet/wallet';

function loadOrphanDaemon(mocks = {}) {
  return loadSource(mocks)('src/main/services/orphan-daemon.ts');
}

function errno(code) {
  return Object.assign(new Error(code), {code});
}

// fakeKill simulates process.kill for the given live pids. exitsOn maps a pid to the signals it exits on.
function fakeKill(exitsOn, {eperm = []} = {}) {
  const alive = new Set(Object.keys(exitsOn).map(Number));
  const signals = [];
  const kill = (pid, signal) => {
    if (eperm.includes(pid)) throw errno('EPERM');
    if (!alive.has(pid)) throw errno('ESRCH');
    if (signal === 0) return true;
    signals.push([pid, signal]);
    if (exitsOn[pid].includes(signal)) alive.delete(pid);
    return true;
  };
  return {kill, signals, alive};
}

function fakeSpawnProcess(stdout, code = 0) {
  const proc = new EventEmitter();
  proc.stdout = new EventEmitter();
  proc.stderr = new EventEmitter();
  setImmediate(() => {
    if (stdout) proc.stdout.emit('data', Buffer.from(stdout));
    proc.emit('close', code);
  });
  return proc;
}

test('parseOrphanDaemons matches only the app binary with the app data dir', () => {
  const {parseOrphanDaemons} = loadOrphanDaemon();
  const output = [
    `  101 ${BINARY} --appdata=${DATA_DIR} --configfile=${DATA_DIR}/oyster-rpc.conf`,
    `102 ${BINARY} --appdata=${DATA_DIR}`,
    `  103 ${BINARY} --appdata=${DATA_DIR}2 --configfile=/x`,
    `  104 ${BINARY} --appdata=/other/wallet --configfile=/x`,
    `  105 /usr/local/bin/oyster --appdata=${DATA_DIR} --configfile=/x`,
    `  106 ${BINARY}-old --appdata=${DATA_DIR}`,
    `  107 /bin/sh -c ${BINARY} --appdata=${DATA_DIR}`,
    `  108 ${BINARY} --appdata=${DATA_DIR} --configfile=/x`,
    `  109 ${BINARY} --appdata=${DATA_DIR}/sub --configfile=/x`,
    `  110 ${BINARY} --appdata=${DATA_DIR} backup --configfile=/x`,
    `  ${process.pid} ${BINARY} --appdata=${DATA_DIR}`,
    '',
    'garbage',
    '   ',
    `abc ${BINARY} --appdata=${DATA_DIR}`,
  ].join('\n');

  assert.deepEqual(parseOrphanDaemons(output, BINARY, DATA_DIR, [108]), [101, 102]);
});

test('terminateProcesses stops at SIGTERM when the process exits', async () => {
  const {terminateProcesses} = loadOrphanDaemon();
  const fake = fakeKill({11: ['SIGTERM']});
  const sleeps = [];
  await terminateProcesses([11], {timeoutMs: 100, pollMs: 10, kill: fake.kill, sleep: async ms => sleeps.push(ms)});
  assert.deepEqual(fake.signals, [[11, 'SIGTERM']]);
  assert.deepEqual(sleeps, []);
});

test('terminateProcesses sends SIGKILL after the timeout', async () => {
  const {terminateProcesses} = loadOrphanDaemon();
  const fake = fakeKill({11: ['SIGKILL'], 12: ['SIGTERM']});
  const sleeps = [];
  await terminateProcesses([11, 12], {timeoutMs: 30, pollMs: 10, kill: fake.kill, sleep: async ms => sleeps.push(ms)});
  assert.deepEqual(fake.signals, [
    [11, 'SIGTERM'],
    [12, 'SIGTERM'],
    [11, 'SIGKILL'],
  ]);
  assert.deepEqual(sleeps, [10, 10, 10]);
  assert.equal(fake.alive.size, 0);
});

test('terminateProcesses gives up after the SIGKILL wait without rejecting', async () => {
  const {terminateProcesses} = loadOrphanDaemon();
  const fake = fakeKill({11: []});
  const sleeps = [];
  await terminateProcesses([11], {timeoutMs: 20, pollMs: 10, kill: fake.kill, sleep: async ms => sleeps.push(ms)});
  assert.deepEqual(fake.signals, [
    [11, 'SIGTERM'],
    [11, 'SIGKILL'],
  ]);
  assert.deepEqual(sleeps, [10, 10, 10, 10]);
});

test('terminateProcesses skips processes that are gone or not ours, and never rejects', async () => {
  const {terminateProcesses} = loadOrphanDaemon();
  const fake = fakeKill({}, {eperm: [12]});
  const sleeps = [];
  const sleep = async ms => sleeps.push(ms);
  await terminateProcesses([11, 12], {timeoutMs: 100, pollMs: 10, kill: fake.kill, sleep});
  assert.deepEqual(fake.signals, []);
  assert.deepEqual(sleeps, []);

  await terminateProcesses([11], {
    timeoutMs: 100,
    kill: () => {
      throw new Error('boom');
    },
    sleep,
  });
  await terminateProcesses([11], {
    timeoutMs: 100,
    pollMs: 10,
    kill: () => true,
    sleep: async () => {
      throw new Error('boom');
    },
  });
});

test('findOrphanDaemons returns nothing on win32 or when ps fails', async () => {
  const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  const commands = [];
  const {findOrphanDaemons} = loadOrphanDaemon({
    child_process: {
      spawn: command => {
        commands.push(command);
        return fakeSpawnProcess(`1 ${BINARY} --appdata=${DATA_DIR}\n`);
      },
    },
  });
  Object.defineProperty(process, 'platform', {...realPlatform, value: 'win32'});
  try {
    assert.deepEqual(await findOrphanDaemons(BINARY, DATA_DIR, []), []);
  } finally {
    Object.defineProperty(process, 'platform', realPlatform);
  }
  assert.deepEqual(commands, []);

  for (const spawnMock of [
    () => fakeSpawnProcess(`1 ${BINARY} --appdata=${DATA_DIR}\n`, 1),
    () => {
      const proc = fakeSpawnProcess('');
      proc.removeAllListeners();
      setImmediate(() => proc.emit('error', errno('ENOENT')));
      return proc;
    },
    () => {
      throw new Error('spawn failed');
    },
  ]) {
    const {findOrphanDaemons: find} = loadOrphanDaemon({child_process: {spawn: spawnMock}});
    assert.deepEqual(await find(BINARY, DATA_DIR, []), []);
  }
});

function loadWalletProcess(spawnMock) {
  return loadSource({
    child_process: {spawn: spawnMock},
    electron: {app: {isPackaged: false}},
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({rpcPort: 8335, walletFlag: '', dataSubdir: 'mainnet'}),
    },
    './setup-file': {},
    './wallet-service/wallet-service': {},
  })('src/main/services/wallet-process.ts').WalletProcess;
}

async function withFakeKill(fake, fn) {
  const realKill = process.kill;
  process.kill = fake.kill;
  try {
    return await fn();
  } finally {
    process.kill = realKill;
  }
}

test('killExistingWalletProcesses terminates an orphan daemon that holds no port', async () => {
  const commands = [];
  const WalletProcess = loadWalletProcess((command, args) => {
    commands.push([command, ...args]);
    if (command === 'ps') {
      return fakeSpawnProcess(
        [
          `  501 ${BINARY} --appdata=${DATA_DIR} --configfile=${DATA_DIR}/oyster-rpc.conf`,
          `  502 ${BINARY} --appdata=${DATA_DIR} --configfile=${DATA_DIR}/oyster-rpc.conf`,
          `  503 ${BINARY} --appdata=${DATA_DIR} --createfromfile=${DATA_DIR}/wallet-setup.json`,
        ].join('\n')
      );
    }
    throw new Error(`unexpected spawn ${command}`);
  });
  const walletProcess = new WalletProcess({dataDir: DATA_DIR, rpcUser: 'u', rpcPassword: 'p'}, {});
  walletProcess.getBinaryPath = () => BINARY;
  walletProcess.process = {pid: 502};
  walletProcess.setupChild = {pid: 503};
  // A stop in flight owns the tracked daemon: it is waited for, and the daemon is not signalled by pid.
  walletProcess.stoppingPromise = Promise.resolve();

  const fake = fakeKill({501: ['SIGTERM'], 502: ['SIGTERM'], 503: ['SIGTERM']});
  await withFakeKill(fake, () => walletProcess.killExistingWalletProcesses());

  assert.deepEqual(fake.signals, [[501, 'SIGTERM']]);
  assert.deepEqual(
    commands.map(command => command[0]),
    ['ps']
  );
});

// FakeChild stands in for the ChildProcess handle of the tracked daemon.
class FakeChild extends EventEmitter {
  constructor(pid, exitsOn = []) {
    super();
    this.pid = pid;
    this.exitCode = null;
    this.signalCode = null;
    this.exitsOn = exitsOn;
    this.signals = [];
  }

  kill(signal) {
    this.signals.push(signal);
    if (this.exitsOn.includes(signal)) setImmediate(() => this.exit(null, signal));
    return true;
  }

  exit(code, signal = null) {
    if (this.exitCode !== null || this.signalCode !== null) return;
    this.exitCode = code;
    this.signalCode = signal;
    this.emit('exit', code, signal);
    this.emit('close', code, signal);
  }
}

// trackedLeftover builds a WalletProcess whose tracked daemon is still alive while the wallet is neither running nor
// starting, as after a start that never became ready. ps lists the tracked daemon and the setup child.
function trackedLeftover(child, stopDaemon) {
  const WalletProcess = loadWalletProcess(command => {
    if (command === 'ps') {
      return fakeSpawnProcess(
        [
          `  502 ${BINARY} --appdata=${DATA_DIR} --configfile=${DATA_DIR}/oyster-rpc.conf`,
          `  503 ${BINARY} --appdata=${DATA_DIR} --createfromfile=${DATA_DIR}/wallet-setup.json`,
        ].join('\n')
      );
    }
    return fakeSpawnProcess('', 1);
  });
  const walletProcess = new WalletProcess({dataDir: DATA_DIR, rpcUser: 'u', rpcPassword: 'p'}, {stopDaemon});
  walletProcess.getBinaryPath = () => BINARY;
  walletProcess.process = child;
  walletProcess.setupChild = {pid: 503};
  return walletProcess;
}

test('killExistingWalletProcesses shuts down a tracked daemon left by a start that never became ready', async () => {
  const child = new FakeChild(502, ['SIGTERM']);
  let stopCalls = 0;
  const walletProcess = trackedLeftover(child, async () => {
    stopCalls++;
    throw new Error('Cannot connect to RPC server: http://127.0.0.1:8335');
  });

  // The daemon is asked to stop over RPC first and signalled through its handle, never by pid.
  const fake = fakeKill({502: ['SIGTERM'], 503: ['SIGTERM']});
  await withFakeKill(fake, () => walletProcess.killExistingWalletProcesses());

  assert.equal(stopCalls, 1);
  assert.deepEqual(child.signals, [process.platform === 'win32' ? 'SIGKILL' : 'SIGTERM']);
  assert.deepEqual(fake.signals, []);
  assert.equal(walletProcess.isStopping(), false);
});

test('a stop() during the leftover shutdown joins it for the daemon and still stops the setup child', async () => {
  const child = new FakeChild(502);
  const setup = new FakeChild(503, ['SIGTERM']);
  let stopCalls = 0;
  const walletProcess = trackedLeftover(child, async () => {
    stopCalls++;
    // The daemon accepted the stop and is flushing.
    setTimeout(() => child.exit(0), 40);
  });
  walletProcess.setupChild = setup;

  const fake = fakeKill({502: ['SIGTERM', 'SIGKILL'], 503: ['SIGTERM']});
  await withFakeKill(fake, async () => {
    const killing = walletProcess.killExistingWalletProcesses();
    assert.equal(walletProcess.isStopping(), true);
    const stopping = walletProcess.stop();
    await stopping;
    // stop() resolves only once both the setup child and the daemon are gone.
    assert.deepEqual(setup.signals, ['SIGTERM']);
    assert.equal(setup.signalCode, 'SIGTERM');
    assert.equal(child.exitCode, 0);
    await killing;
  });

  assert.equal(stopCalls, 1);
  assert.deepEqual(child.signals, []);
  assert.deepEqual(
    fake.signals.filter(([pid]) => pid === 502),
    []
  );
  assert.equal(walletProcess.isStopping(), false);
});

test('the leftover search waits for a stop() already in flight instead of starting a second shutdown', async () => {
  const child = new FakeChild(502);
  let stopCalls = 0;
  const walletProcess = trackedLeftover(child, async () => {
    stopCalls++;
    setTimeout(() => child.exit(0), 40);
  });

  const fake = fakeKill({502: ['SIGTERM', 'SIGKILL'], 503: ['SIGTERM']});
  await withFakeKill(fake, async () => {
    const stopping = walletProcess.stop();
    // Let stop() get as far as asking the daemon to stop before the search begins.
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(stopCalls, 1);
    await walletProcess.killExistingWalletProcesses();
    assert.equal(child.exitCode, 0);
    await stopping;
  });

  assert.equal(stopCalls, 1);
  assert.deepEqual(child.signals, []);
  // stop() also drops the setup child, which the search then treats as any other leftover.
  assert.deepEqual(fake.signals, [[503, 'SIGTERM']]);
});

test('killExistingWalletProcesses on win32 does not run ps', async () => {
  const commands = [];
  const WalletProcess = loadWalletProcess(command => {
    commands.push(command);
    return fakeSpawnProcess('', 1);
  });
  const walletProcess = new WalletProcess({dataDir: DATA_DIR, rpcUser: 'u', rpcPassword: 'p'}, {});
  walletProcess.getBinaryPath = () => BINARY;

  const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  Object.defineProperty(process, 'platform', {...realPlatform, value: 'win32'});
  try {
    await walletProcess.killExistingWalletProcesses();
  } finally {
    Object.defineProperty(process, 'platform', realPlatform);
  }
  assert.deepEqual(commands, []);
});

test('a real orphan is found by binary and data dir and terminated', {skip: process.platform === 'win32'}, async () => {
  const {findOrphanDaemons, terminateProcesses} = loadOrphanDaemon();
  const dataDir = mkdtempSync(join(tmpdir(), 'orphan daemon '));
  const child = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)', '--', `--appdata=${dataDir}`], {
    stdio: 'ignore',
  });
  try {
    const exited = new Promise(resolve => child.once('exit', (code, signal) => resolve(signal)));
    // ps can miss a child that has not finished exec yet.
    let pids = [];
    for (let i = 0; i < 50 && pids.length === 0; i++) {
      pids = await findOrphanDaemons(process.execPath, dataDir, []);
      if (pids.length === 0) await new Promise(resolve => setTimeout(resolve, 10));
    }
    assert.deepEqual(pids, [child.pid]);
    assert.deepEqual(await findOrphanDaemons(process.execPath, `${dataDir}x`, []), []);

    await terminateProcesses(pids, {timeoutMs: 2_000, pollMs: 10});
    assert.equal(await exited, 'SIGTERM');
  } finally {
    child.kill('SIGKILL');
    rmSync(dataDir, {recursive: true, force: true});
  }
});
