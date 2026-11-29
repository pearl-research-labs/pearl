import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import http from 'node:http';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

class FakeOyster extends EventEmitter {
  constructor({exitsOn = [], pid = 4242, onKill = null} = {}) {
    super();
    this.pid = pid;
    this.exitCode = null;
    this.signalCode = null;
    this.signals = [];
    this.exitsOn = new Set(exitsOn);
    this.onKill = onKill;
    this.stdout = new EventEmitter();
    this.stderr = new EventEmitter();
  }

  kill(signal) {
    this.signals.push(signal);
    this.onKill?.(signal, this);
    if (this.exitsOn.has(signal)) {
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
    this.emit('close', code, signal);
  }
}

function packagedApp(t) {
  process.resourcesPath = '/opt/wallet/resources';
  t.after(() => {
    delete process.resourcesPath;
  });
}

async function until(condition, timeoutMs = 5000) {
  for (let waited = 0; !condition(); waited += 5) {
    assert.ok(waited < timeoutMs, 'timed out waiting for condition');
    await new Promise(resolve => setTimeout(resolve, 5));
  }
}

const FAST_TIMINGS = {
  preSpawnDelayMs: 0,
  pollIntervalMs: 5,
  lsofTimeoutMs: 50,
  signalTimeoutMs: 50,
};

function createWalletProcess({oyster, walletService, onLsof, timings = FAST_TIMINGS, terminatePidsMock}) {
  const spawned = [];
  const spawn = (command, args, options) => {
    spawned.push({command, args, options});
    if (command === 'lsof') {
      const lsof = new EventEmitter();
      lsof.stdout = new EventEmitter();
      lsof.exitCode = null;
      lsof.signalCode = null;
      lsof.killed = false;
      lsof.kill = () => {
        lsof.killed = true;
        return true;
      };
      if (onLsof) {
        onLsof(lsof);
      } else {
        setImmediate(() => {
          lsof.exitCode = 1;
          lsof.emit('close', 1);
        });
      }
      return lsof;
    }
    return typeof oyster === 'function' ? oyster(args, options) : oyster;
  };

  const mocks = {
    child_process: {spawn},
    electron: {app: {isPackaged: true}},
    fs: {
      existsSync: () => true,
      accessSync() {},
      rmSync() {},
      unlinkSync() {},
      constants: {F_OK: 0, X_OK: 1},
    },
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({rpcPort: 8335, walletFlag: '', dataSubdir: 'mainnet'}),
    },
    './setup-file': {
      removeSetupFile() {},
      setupFileGeneration: () => 1,
      untrackSetupFile() {},
      writeSetupFile: () => '/tmp/wallet-setup.json',
    },
  };
  if (terminatePidsMock) {
    const realShutdown = loadSource({})('src/main/services/process-shutdown.ts');
    mocks['./process-shutdown'] = {
      shutdownProcess: realShutdown.shutdownProcess,
      terminatePids: terminatePidsMock,
    };
  }

  const load = loadSource(mocks);
  const {WalletProcess, parseLsofListeningDaemonPids} = load('src/main/services/wallet-process.ts');
  const config = {dataDir: '/tmp/wallet', rpcUser: 'user', rpcPassword: 'pass'};
  return {wallet: new WalletProcess(config, walletService, timings), spawned, parseLsofListeningDaemonPids};
}

test('stop asks oyster to exit over RPC and leaves it unsignalled', async t => {
  packagedApp(t);
  const oyster = new FakeOyster();
  const stopRequests = [];
  const walletService = {
    getBalance: async () => 0,
    stopDaemon: async timeoutMs => {
      stopRequests.push(timeoutMs);
      setImmediate(() => oyster.exit(0));
      return 'oyster stopping';
    },
  };
  const {wallet} = createWalletProcess({oyster, walletService});

  await wallet.start();
  assert.equal(wallet.isRunning(), true);

  await wallet.stop();

  assert.deepEqual(stopRequests, [10_000]);
  assert.deepEqual(oyster.signals, []);
  assert.equal(wallet.isRunning(), false);
  assert.equal(wallet.getStatus().pid, undefined);
});

test('concurrent double stop shares one promise and does not SIGKILL when the RPC port closes', async t => {
  packagedApp(t);
  const oyster = new FakeOyster({exitsOn: ['SIGKILL']});
  let rpcOpen = true;
  let stopCalls = 0;
  let releaseExit;
  const walletService = {
    getBalance: async () => 0,
    stopDaemon: async () => {
      stopCalls++;
      if (!rpcOpen) {
        throw new Error('Cannot connect to RPC server: http://127.0.0.1:8335');
      }
      // Mirror oyster closing its RPC listener immediately while flushing databases before exiting.
      rpcOpen = false;
      releaseExit = () => oyster.exit(0);
      return 'oyster stopping';
    },
  };
  const {wallet} = createWalletProcess({oyster, walletService});

  await wallet.start();

  // Pin win32 after start() so getBinaryPath() uses the host arch while stop() exercises the Windows path.
  const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  Object.defineProperty(process, 'platform', {...realPlatform, value: 'win32'});
  t.after(() => Object.defineProperty(process, 'platform', realPlatform));

  const first = wallet.stop();
  const second = wallet.stop();
  const third = wallet.stop({force: true});

  assert.strictEqual(first, second);
  assert.strictEqual(first, third);
  await until(() => typeof releaseExit === 'function');
  releaseExit();
  await Promise.all([first, second, third]);

  assert.equal(stopCalls, 1);
  assert.deepEqual(oyster.signals, []);
  assert.equal(wallet.isRunning(), false);
});

test('stop during pre-spawn lsof cleanup cancels promptly, kills lsof, does not reap late pids, and allows restart', async t => {
  packagedApp(t);
  const oysters = [];
  const terminateCalls = [];
  let lsofChild;
  let lsofCount = 0;
  const uid = process.getuid();
  const daemonCmd = `oyster-${process.platform}-${process.arch}`;
  const {wallet, spawned} = createWalletProcess({
    oyster: () => {
      const o = new FakeOyster();
      oysters.push(o);
      return o;
    },
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
    terminatePidsMock: async (...args) => {
      terminateCalls.push(args);
    },
    onLsof: lsof => {
      lsofCount++;
      if (lsofCount === 1) {
        lsofChild = lsof;
      } else {
        setImmediate(() => {
          lsof.exitCode = 1;
          lsof.emit('close', 1);
        });
      }
    },
  });

  const starting = wallet.start();
  const startRejected = assert.rejects(starting, /cancelled/);
  await until(() => Boolean(lsofChild));

  await wallet.stop();
  assert.equal(lsofChild.killed, true);

  // Even if lsof later emits matching daemon output, cancelled start must not terminate anything.
  lsofChild.stdout.emit('data', `p99999\nc${daemonCmd}\nu${uid}\nf10\n`);
  lsofChild.emit('close', 0);
  await startRejected;

  assert.equal(terminateCalls.length, 0);
  assert.equal(spawned.filter(s => s.command !== 'lsof').length, 0);
  assert.equal(wallet.isRunning(), false);
  assert.equal(wallet.getStatus().pid, undefined);

  // Immediate restart after stop() during pre-spawn must not fail with "Wallet is already running".
  const restarted = await wallet.start();
  assert.equal(restarted.success, true);
  assert.equal(oysters.length, 1);
});

test('stop during terminatePids aborts wait, awaits cleanup, and leaves start() callable', async t => {
  packagedApp(t);
  const uid = process.getuid();
  const daemonCmd = `oyster-${process.platform}-${process.arch}`;
  let terminateStarted = false;
  let terminateAborted = false;
  let terminatedPids = null;
  let lsofCount = 0;

  const {wallet} = createWalletProcess({
    oyster: () => new FakeOyster(),
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
    onLsof: lsof => {
      lsofCount++;
      setImmediate(() => {
        if (lsofCount === 1) {
          lsof.stdout.emit('data', `p77777\nc${daemonCmd}\nu${uid}\nf10\n`);
          lsof.exitCode = 0;
          lsof.emit('close', 0);
        } else {
          lsof.exitCode = 1;
          lsof.emit('close', 1);
        }
      });
    },
    terminatePidsMock: (pids, _timeoutMs, _pollMs, signal) =>
      new Promise(resolve => {
        terminateStarted = true;
        terminatedPids = pids;
        signal.addEventListener(
          'abort',
          () => {
            terminateAborted = true;
            setImmediate(resolve);
          },
          {once: true}
        );
      }),
  });

  const starting = wallet.start();
  const startRejected = assert.rejects(starting, /cancelled/);
  await until(() => terminateStarted);

  await wallet.stop();
  assert.deepEqual(terminatedPids, [77777]);
  assert.equal(terminateAborted, true);
  await startRejected;

  const restarted = await wallet.start();
  assert.equal(restarted.success, true);
});

test('stop during pre-spawn sleep cancels immediately without spawning and allows restart', async t => {
  packagedApp(t);
  let lsofDone = false;
  const {wallet, spawned} = createWalletProcess({
    oyster: () => new FakeOyster(),
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
    timings: {...FAST_TIMINGS, preSpawnDelayMs: 60_000},
    onLsof: lsof => {
      setImmediate(() => {
        lsof.exitCode = 1;
        lsof.emit('close', 1);
        lsofDone = true;
      });
    },
  });

  const starting = wallet.start();
  const startRejected = assert.rejects(starting, /cancelled/);
  await until(() => lsofDone);
  // Yield one turn so start() enters the 60s pre-spawn sleep deterministically.
  await new Promise(resolve => setImmediate(resolve));

  const stopStarted = Date.now();
  await wallet.stop();
  await startRejected;

  assert.ok(Date.now() - stopStarted < 2000);
  assert.equal(spawned.filter(s => s.command !== 'lsof').length, 0);
  assert.equal(wallet.getStatus().pid, undefined);
});

test('killExistingWalletProcesses bounds hung lsof, skips win32, and matches only owned listening daemon binaries', async t => {
  packagedApp(t);
  const uid = process.getuid();
  const daemonCmd = `oyster-${process.platform}-${process.arch}`;
  const truncatedCmd = daemonCmd.slice(0, 15);
  const shortTruncatedCmd = daemonCmd.slice(0, 9);

  // Unit-check the lsof -F pcu parser across valid and rejected candidates.
  const {parseLsofListeningDaemonPids} = createWalletProcess({
    oyster: new FakeOyster(),
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
  });
  const sampleOutput = [
    // Valid full daemon binary owned by current user
    `p1001`,
    `c${daemonCmd}`,
    `u${uid}`,
    `f12`,
    // Valid OS-truncated (15 char) and lsof-truncated (9 char) daemon binaries
    `p1002`,
    `c${truncatedCmd}`,
    `u${uid}`,
    `p1003`,
    `c${shortTruncatedCmd}`,
    `u${uid}`,
    // Rejected: standalone CLI-built `oyster`
    `p2001`,
    `coyster`,
    `u${uid}`,
    // Rejected: interactive CLI client
    `p2002`,
    `coystercli`,
    `u${uid}`,
    // Rejected: non-daemon process (e.g. Electron or node run by a user named "oyster")
    `p2003`,
    `cElectron`,
    `u${uid}`,
    `noyster.example.com:8335`,
    // Rejected: another user's daemon
    `p2004`,
    `c${daemonCmd}`,
    `u${uid + 1}`,
    // Rejected: missing or empty UID (cannot establish safe ownership)
    `p2005`,
    `c${daemonCmd}`,
    `p2006`,
    `c${daemonCmd}`,
    `u`,
    // Rejected: self process even if command matched
    `p${process.pid}`,
    `c${daemonCmd}`,
    `u${uid}`,
  ].join('\n');

  assert.deepEqual(parseLsofListeningDaemonPids(sampleOutput, daemonCmd, uid, process.pid), [1001, 1002, 1003]);

  // Verify lsof flags and that a hung lsof is killed after lsofTimeoutMs without wedging start().
  let hungLsof;
  const {wallet, spawned} = createWalletProcess({
    oyster: new FakeOyster(),
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
    timings: {...FAST_TIMINGS, lsofTimeoutMs: 25},
    onLsof: lsof => {
      hungLsof = lsof;
    },
  });
  const started = Date.now();
  const res = await wallet.start();
  assert.equal(res.success, true);
  assert.ok(Date.now() - started < 2000);
  assert.equal(hungLsof.killed, true);
  assert.deepEqual(spawned[0].args, ['-nP', '-iTCP:8335', '-sTCP:LISTEN', '-F', 'pcu']);

  // Verify win32 skips lsof completely.
  const winSpawned = [];
  const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  Object.defineProperty(process, 'platform', {...realPlatform, value: 'win32'});
  try {
    const {wallet: winWallet} = createWalletProcess({
      oyster: new FakeOyster(),
      walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
      onLsof: () => {
        winSpawned.push('lsof');
      },
    });
    await winWallet.killExistingWalletProcesses();
    assert.deepEqual(winSpawned, []);
  } finally {
    Object.defineProperty(process, 'platform', realPlatform);
  }
});

test('stop during RPC polling stops the spawned daemon and prevents start from resolving as running', async t => {
  packagedApp(t);
  const oyster = new FakeOyster({exitsOn: ['SIGTERM']});
  let resolveBalance;
  const walletService = {
    getBalance: () =>
      new Promise(resolve => {
        resolveBalance = () => resolve(0);
      }),
    stopDaemon: async () => {
      throw new Error('Cannot connect to RPC server');
    },
  };
  const {wallet, spawned} = createWalletProcess({oyster, walletService});

  const starting = wallet.start();
  const startRejected = assert.rejects(starting, /cancelled|exited before it was ready/);
  await until(() => spawned.some(s => s.command !== 'lsof') && typeof resolveBalance === 'function');
  assert.equal(wallet.isRunning(), false);
  assert.equal(wallet.getStatus().pid, oyster.pid);

  const stopping = wallet.stop();
  // Even if an in-flight getBalance resolves right after stop() begins, start() must not report running.
  resolveBalance();
  await stopping;
  await startRejected;

  assert.deepEqual(oyster.signals, ['SIGTERM']);
  assert.equal(wallet.isRunning(), false);
  assert.equal(wallet.getStatus().pid, undefined);
});

test('force-stop uses short grace and skips SIGTERM on failure', async t => {
  packagedApp(t);
  const oyster = new FakeOyster({exitsOn: ['SIGKILL']});
  const timeouts = [];
  const walletService = {
    getBalance: async () => 0,
    stopDaemon: async timeoutMs => {
      timeouts.push(timeoutMs);
      throw new Error('Cannot connect to RPC server');
    },
  };
  const {wallet} = createWalletProcess({oyster, walletService});

  await wallet.start();
  await wallet.stop({force: true});

  assert.deepEqual(timeouts, [2_000]);
  assert.deepEqual(oyster.signals, ['SIGKILL']);
});

test('daemon and setup child are spawned with windowsHide: true', async t => {
  packagedApp(t);
  const {wallet, spawned} = createWalletProcess({
    oyster: args => {
      const proc = new FakeOyster();
      if (args.some(a => a.startsWith('--createfromfile='))) {
        setImmediate(() => {
          proc.stdout.emit('data', 'one two three four five six seven eight nine ten eleven twelve\n');
          proc.exit(0);
        });
      }
      return proc;
    },
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
  });

  const created = await wallet.createWalletAndGetSeed('pass');
  assert.equal(created.success, true);
  await wallet.start();

  const daemonSpawns = spawned.filter(s => s.command !== 'lsof');
  assert.equal(daemonSpawns.length, 2);
  for (const call of daemonSpawns) {
    assert.equal(call.options?.windowsHide, true);
  }
});

test('HTTP 429, non-object 200 body, and empty stopDaemon replies are rejected and fall back in staged order', async t => {
  packagedApp(t);
  const server = http.createServer((_req, res) => {
    res.writeHead(429, {'Content-Type': 'text/plain'});
    res.end('429 Too Many Requests\n');
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => server.close(resolve)));

  const {port} = server.address();
  const load = loadSource({});
  const {RpcClient} = load('src/main/services/rpc-client.ts');
  const {WalletRpcMethods} = load('src/main/services/wallet-service/wallet-rpc-methods.ts');
  const rpc = new RpcClient({rpcHost: 'http://127.0.0.1', rpcPort: port, rpcUser: 'user', rpcPassword: 'pass'});
  const rpcMethods = new WalletRpcMethods(rpc);

  await assert.rejects(() => rpcMethods.stopDaemon(5000), /HTTP 429/);

  const oyster = new FakeOyster({exitsOn: ['SIGTERM']});
  const walletService = {
    getBalance: async () => 0,
    stopDaemon: (timeoutMs, signal) => rpcMethods.stopDaemon(timeoutMs, signal),
  };
  const {wallet} = createWalletProcess({oyster, walletService});

  await wallet.start();
  const started = Date.now();
  await wallet.stop();
  assert.ok(Date.now() - started < 2000);
  assert.deepEqual(oyster.signals, ['SIGTERM']);

  // Non-object 200 response and empty/null/non-string stopDaemon results must all reject.
  for (const data of [
    'plain text',
    null,
    {result: '', error: null},
    {result: null, error: null},
    {result: 123, error: null},
  ]) {
    const loadMocked = loadSource({
      axios: {
        post: async () => ({status: 200, data}),
        isAxiosError: () => false,
      },
    });
    const {RpcClient: MockedRpc} = loadMocked('src/main/services/rpc-client.ts');
    const {WalletRpcMethods: MockedMethods} = loadMocked('src/main/services/wallet-service/wallet-rpc-methods.ts');
    const mockedMethods = new MockedMethods(
      new MockedRpc({rpcHost: 'http://127.0.0.1', rpcPort: 8335, rpcUser: 'u', rpcPassword: 'p'})
    );
    await assert.rejects(() => mockedMethods.stopDaemon(5000), /invalid response|did not acknowledge stop/);
  }
});

test('startup getBalance polling runs sequentially so slow startup cannot trip HTTP 429', async t => {
  packagedApp(t);
  const oyster = new FakeOyster();
  let inFlight = 0;
  let maxInFlight = 0;
  let calls = 0;
  const walletService = {
    getBalance: async () => {
      calls++;
      inFlight++;
      maxInFlight = Math.max(maxInFlight, inFlight);
      try {
        if (calls === 1) {
          // Hold 4x longer than the 10ms poll interval so setInterval would overlap calls.
          await new Promise(resolve => setTimeout(resolve, 40));
          throw new Error('still loading');
        }
        return 0;
      } finally {
        inFlight--;
      }
    },
    stopDaemon: async () => 'oyster stopping',
  };
  const {wallet} = createWalletProcess({
    oyster,
    walletService,
    timings: {...FAST_TIMINGS, pollIntervalMs: 10},
  });

  await wallet.start();
  assert.equal(maxInFlight, 1);
  assert.equal(calls, 2);
});

test('spawn error clears dead process ref and allows subsequent start, while live child error keeps ref', async t => {
  packagedApp(t);
  let spawnNum = 0;
  let resolveFirstSpawn;
  const firstSpawned = new Promise(resolve => {
    resolveFirstSpawn = resolve;
  });
  const failing = new FakeOyster();
  const live = new FakeOyster({exitsOn: ['SIGTERM']});

  const {wallet} = createWalletProcess({
    oyster: () => {
      spawnNum++;
      if (spawnNum === 1) {
        resolveFirstSpawn();
        return failing;
      }
      return live;
    },
    walletService: {
      getBalance: async () => {
        if (spawnNum === 1) {
          throw new Error('Cannot connect to RPC server');
        }
        return 0;
      },
      stopDaemon: async () => {
        throw new Error('Cannot connect to RPC server');
      },
    },
  });

  // Case 1: real ENOENT spawn failure leaves pid undefined and exitCode -2.
  const firstStart = wallet.start();
  const firstRejected = assert.rejects(firstStart, /Failed to start wallet: ENOENT/);
  await firstSpawned;
  failing.pid = undefined;
  failing.exitCode = -2;
  failing.emit('error', Object.assign(new Error('ENOENT'), {code: 'ENOENT'}));
  await firstRejected;

  assert.equal(wallet.getStatus().pid, undefined);
  assert.equal(wallet.isRunning(), false);

  // Subsequent start must succeed cleanly.
  const secondStart = await wallet.start();
  assert.equal(secondStart.success, true);
  assert.equal(wallet.getStatus().pid, live.pid);
  assert.equal(wallet.isRunning(), true);

  // Case 2: failed kill() emits 'error' on a still-live child (pid set, exitCode null); reference must stay intact.
  live.emit('error', Object.assign(new Error('kill EPERM'), {code: 'EPERM'}));
  assert.equal(wallet.getStatus().pid, live.pid);
  assert.equal(wallet.isRunning(), true);
  assert.deepEqual(await wallet.start(), {success: false, message: 'Wallet is already running'});

  await wallet.stop();
  assert.deepEqual(live.signals, ['SIGTERM']);
  assert.equal(wallet.getStatus().pid, undefined);
});

test('ManagerService stop paths coalesce concurrent stops and stop starting daemons', async () => {
  let stopSetupCalls = 0;
  let stopCalls = 0;
  const stopOptions = [];
  let lockRpcCalls = 0;
  const lockRpcTimeouts = [];
  let lockShouldFail = false;
  let releaseStop;

  class FakeWalletService {
    async lockWallet(timeoutMs) {
      lockRpcCalls++;
      lockRpcTimeouts.push(timeoutMs);
      if (lockShouldFail) {
        throw new Error('walletlock failed');
      }
    }
  }

  class FakeWalletProcess {
    getStatus() {
      // Simulate a daemon still starting up (isRunning: false).
      return {isRunning: false, pid: 4242};
    }
    async stopSetupChild() {
      stopSetupCalls++;
    }
    stop(options) {
      stopCalls++;
      stopOptions.push(options);
      return new Promise(resolve => {
        releaseStop = resolve;
      });
    }
  }

  const load = loadSource({
    './wallet-service/wallet-service.ts': {WalletService: FakeWalletService},
    './wallet-process.ts': {WalletProcess: FakeWalletProcess},
    './setup-file.ts': {ensureDataDir() {}, removeStaleSetupFiles() {}},
    '../../utils/filename-utils.ts': {displayToFs: s => s, fsToDisplay: s => s},
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({name: 'mainnet', rpcPort: 8335, dataSubdir: 'mainnet'}),
      getCurrentNetwork: () => 'mainnet',
      setCurrentNetwork() {},
      getAllNetworks: () => ['mainnet', 'testnet'],
    },
    '../config/peer-settings': {
      getCustomPeer: () => null,
      getPeerSettings: () => ({}),
      setCustomPeer() {},
      resetToDefaultPeer() {},
    },
  });
  const {ManagerService} = load('src/main/services/manager-service.ts');
  const ms = new ManagerService();
  ms.walletService = new FakeWalletService();
  ms.walletProcess = new FakeWalletProcess();
  ms.currentWallet = {name: 'Primary'};

  assert.equal(ms.stopWalletProcess, undefined);

  // forceLockWallet skips walletlock RPC and forwards {force: true} even when isRunning === false.
  releaseStop = null;
  const forceLock = ms.forceLockWallet();
  await until(() => typeof releaseStop === 'function');
  releaseStop();
  await forceLock;
  assert.equal(lockRpcCalls, 0);
  assert.deepEqual(stopOptions[0], {force: true});
  assert.equal(ms.getWalletsStats().name, undefined);

  // Concurrent lockWallet shares one promise, bounds walletlock timeout, and still stops the daemon if walletlock fails.
  ms.currentWallet = {name: 'Primary'};
  lockShouldFail = true;
  releaseStop = null;
  const l1 = ms.lockWallet();
  const l2 = ms.lockWallet();
  assert.strictEqual(l1, l2);
  const l1Rejected = assert.rejects(l1, /walletlock failed/);
  await until(() => typeof releaseStop === 'function');
  releaseStop();
  await l1Rejected;
  assert.equal(lockRpcCalls, 1);
  assert.equal(lockRpcTimeouts[0], 5_000);
  assert.equal(stopCalls, 2);
  assert.equal(ms.getWalletsStats().name, undefined);

  // Concurrent shutdown calls must share one promise even when isRunning === false.
  ms.currentWallet = {name: 'Primary'};
  releaseStop = null;
  const s1 = ms.shutdown();
  const s2 = ms.shutdown();
  assert.strictEqual(s1, s2);
  await until(() => typeof releaseStop === 'function');
  releaseStop();
  await Promise.all([s1, s2]);
  assert.equal(stopSetupCalls, 3);
  assert.equal(stopCalls, 3);
  assert.equal(ms.getWalletsStats().name, undefined);
});

function createIntegratedManager({
  customPeer = null,
  existingWallets = ['W1', 'W2'],
  exitsOn = ['SIGTERM', 'SIGKILL'],
  timings = FAST_TIMINGS,
  onSpawnDaemon,
  onLockWallet,
  onStopDaemon,
  onGetBalance,
  onUntrackSetupFile,
} = {}) {
  let currentNetwork = 'mainnet';
  const spawnedDaemons = [];
  const lockCalls = [];
  const stopDaemonCalls = [];
  const untrackedSetupFiles = [];

  const spawn = (command, args) => {
    if (command === 'lsof') {
      const lsof = new EventEmitter();
      lsof.stdout = new EventEmitter();
      lsof.exitCode = null;
      lsof.signalCode = null;
      lsof.kill = () => true;
      setImmediate(() => {
        lsof.exitCode = 1;
        lsof.emit('close', 1);
      });
      return lsof;
    }
    const isSetup = args.some(a => a.startsWith('--createfromfile='));
    const proc = new FakeOyster({exitsOn, pid: 5000 + spawnedDaemons.length});
    const entry = {proc, args, isSetup, network: currentNetwork};
    spawnedDaemons.push(entry);
    onSpawnDaemon?.(entry);
    return proc;
  };

  const wpLoad = loadSource({
    child_process: {spawn},
    electron: {app: {isPackaged: true}},
    fs: {
      existsSync: () => true,
      accessSync() {},
      rmSync() {},
      unlinkSync() {},
      constants: {F_OK: 0, X_OK: 1},
    },
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({
        name: currentNetwork,
        rpcPort: 8335,
        walletFlag: currentNetwork === 'testnet' ? '--testnet2' : '',
        dataSubdir: currentNetwork === 'testnet' ? 'testnet2' : 'mainnet',
      }),
    },
    './setup-file': {
      removeSetupFile() {},
      setupFileGeneration: () => 1,
      untrackSetupFile(file) {
        untrackedSetupFiles.push(file);
        onUntrackSetupFile?.(file);
      },
      writeSetupFile: () => '/tmp/wallet-setup.json',
    },
  });
  const {WalletProcess: RealWalletProcess} = wpLoad('src/main/services/wallet-process.ts');

  class FastWalletProcess extends RealWalletProcess {
    constructor(config, walletService) {
      super(config, walletService, timings);
    }
  }

  class StubWalletService {
    constructor(config) {
      this.config = config;
    }
    async getBalance() {
      if (onGetBalance) {
        return await onGetBalance(this.config);
      }
      return 0;
    }
    async stopDaemon(timeoutMs, signal) {
      stopDaemonCalls.push({dataDir: this.config.dataDir, timeoutMs, signal});
      if (onStopDaemon) {
        return await onStopDaemon(this.config, timeoutMs, signal);
      }
      const live = spawnedDaemons.findLast(d => !d.isSetup && d.proc.exitCode === null && d.proc.signalCode === null);
      if (live) {
        setImmediate(() => live.proc.exit(0));
      }
      return 'oyster stopping';
    }
    async lockWallet(timeoutMs, signal) {
      lockCalls.push({dataDir: this.config.dataDir, timeoutMs, signal});
      if (onLockWallet) {
        return await onLockWallet(this.config, timeoutMs, signal);
      }
    }
  }

  const msLoad = loadSource({
    './wallet-service/wallet-service.ts': {WalletService: StubWalletService},
    './wallet-process.ts': {WalletProcess: FastWalletProcess},
    './setup-file.ts': {ensureDataDir() {}, removeStaleSetupFiles() {}},
    '../../utils/filename-utils.ts': {displayToFs: s => s, fsToDisplay: s => s},
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({
        name: currentNetwork,
        rpcPort: 8335,
        walletFlag: currentNetwork === 'testnet' ? '--testnet2' : '',
        dataSubdir: currentNetwork === 'testnet' ? 'testnet2' : 'mainnet',
      }),
      getCurrentNetwork: () => currentNetwork,
      setCurrentNetwork: n => {
        currentNetwork = n;
      },
      getAllNetworks: () => ['mainnet', 'testnet'],
    },
    '../config/peer-settings': {
      getCustomPeer: () => customPeer,
      getPeerSettings: () => ({}),
      setCustomPeer() {},
      resetToDefaultPeer() {},
    },
  });
  const {ManagerService} = msLoad('src/main/services/manager-service.ts');
  const ms = new ManagerService();
  ms.getExistingWallets = async () => ({walletNames: existingWallets, defaultWallet: existingWallets[0]});
  return {ms, spawnedDaemons, lockCalls, stopDaemonCalls, untrackedSetupFiles, getNetwork: () => currentNetwork};
}

test('shutdown queued behind an unkillable daemon or setupChild runs stop once and honors give-up bound', async t => {
  packagedApp(t);

  // Case 1: unkillable starting daemon must be stopped once, not twice.
  {
    let resolveSpawned;
    const daemonSpawned = new Promise(resolve => {
      resolveSpawned = resolve;
    });
    const {ms, spawnedDaemons, stopDaemonCalls} = createIntegratedManager({
      exitsOn: [],
      onSpawnDaemon: entry => {
        if (!entry.isSetup) {
          resolveSpawned();
        }
      },
      onGetBalance: async () => {
        throw new Error('still starting');
      },
      onStopDaemon: async () => {
        throw new Error('Cannot connect to RPC server');
      },
    });

    const selecting = ms.selectWallet('W1');
    const selectRejected = assert.rejects(selecting, /shutting down|cancelled/);
    await daemonSpawned;

    await ms.shutdown();
    await selectRejected;

    assert.equal(stopDaemonCalls.length, 1);
    assert.deepEqual(spawnedDaemons[0].proc.signals, ['SIGTERM', 'SIGKILL']);
    assert.equal(ms.getWalletsStats().name, undefined);
  }

  // Case 2: uncloseable setupChild during create() and import() must unblock shutdown at setupGiveUpTimeoutMs.
  for (const mode of ['create', 'import']) {
    let resolveSetupSpawned;
    const setupSpawned = new Promise(resolve => {
      resolveSetupSpawned = resolve;
    });
    const {ms, spawnedDaemons, untrackedSetupFiles} = createIntegratedManager({
      existingWallets: [],
      exitsOn: [],
      timings: {
        ...FAST_TIMINGS,
        setupTimeoutMs: 1_500,
        setupKillTimeoutMs: 15,
        setupGiveUpTimeoutMs: 40,
      },
      onSpawnDaemon: entry => {
        if (entry.isSetup) {
          resolveSetupSpawned();
        }
      },
    });

    const pending =
      mode === 'create'
        ? ms.create({name: 'FreshWallet', password: 'pass'})
        : ms.import({
            name: 'ImportedWallet',
            seed: 'one two three four five six seven eight nine ten eleven twelve',
            password: 'pass',
          });
    const pendingRejected = assert.rejects(pending, /shutting down|cancelled/);
    await setupSpawned;

    const started = Date.now();
    await ms.shutdown();
    await pendingRejected;
    const elapsed = Date.now() - started;

    assert.ok(elapsed < 500, `${mode} shutdown took ${elapsed}ms instead of honoring setupGiveUpTimeoutMs`);
    assert.deepEqual(spawnedDaemons[0].proc.signals, ['SIGTERM', 'SIGKILL']);
    assert.deepEqual(untrackedSetupFiles, ['/tmp/wallet-setup.json']);
    assert.equal(spawnedDaemons.filter(d => !d.isSetup).length, 0);
  }
});

test('forceLockWallet upgrades queued and running lockWallet to the short force-stop path', async t => {
  packagedApp(t);

  // Case 1: forceLockWallet called on the same turn while lockWallet is still queued in lifecycleQueue.
  {
    const {ms, spawnedDaemons, lockCalls, stopDaemonCalls} = createIntegratedManager({
      onStopDaemon: async () => {
        throw new Error('Cannot connect to RPC server');
      },
    });
    await ms.selectWallet('W1');

    const normalLock = ms.lockWallet();
    const forceLock = ms.forceLockWallet();
    await Promise.all([normalLock, forceLock]);

    assert.equal(lockCalls.length, 0);
    assert.deepEqual(
      stopDaemonCalls.map(c => c.timeoutMs),
      [2_000]
    );
    assert.deepEqual(spawnedDaemons[0].proc.signals, ['SIGKILL']);
    assert.equal(ms.getWalletsStats().name, undefined);
  }

  // Case 2: forceLockWallet called while lockWallet is queued behind an in-flight lifecycle operation.
  {
    let validationStarted;
    const validationReady = new Promise(resolve => {
      validationStarted = resolve;
    });
    const {ms, spawnedDaemons, lockCalls, stopDaemonCalls} = createIntegratedManager({
      customPeer: {address: '10.0.0.1', port: 44108},
      onStopDaemon: async () => {
        throw new Error('Cannot connect to RPC server');
      },
    });
    ms.validatePeerAddress = async () => ({valid: true});
    await ms.selectWallet('W1');

    ms.validatePeerAddress = (_addr, _port, signal) =>
      new Promise(resolve => {
        validationStarted();
        signal?.addEventListener('abort', () => resolve({valid: false, error: 'cancelled'}), {once: true});
      });

    const selectingW2 = ms.selectWallet('W2');
    const selectW2Rejected = assert.rejects(selectingW2, /cancelled/);
    await validationReady;

    const queuedLock = ms.lockWallet();
    const forceLock = ms.forceLockWallet();
    await Promise.all([selectW2Rejected, queuedLock, forceLock]);

    assert.equal(lockCalls.length, 0);
    assert.deepEqual(
      stopDaemonCalls.map(c => c.timeoutMs),
      [2_000]
    );
    assert.deepEqual(spawnedDaemons[0].proc.signals, ['SIGKILL']);
    assert.equal(ms.getWalletsStats().name, undefined);
  }

  // Case 3: forceLockWallet called while lockWallet is awaiting walletlock RPC aborts it and force-stops.
  {
    let resolveLockStarted;
    const lockStarted = new Promise(resolve => {
      resolveLockStarted = resolve;
    });
    let lockAborted = false;
    const {ms, spawnedDaemons, stopDaemonCalls} = createIntegratedManager({
      onLockWallet: (_config, _timeoutMs, signal) =>
        new Promise((_resolve, reject) => {
          resolveLockStarted();
          signal?.addEventListener(
            'abort',
            () => {
              lockAborted = true;
              reject(new Error('aborted'));
            },
            {once: true}
          );
        }),
      onStopDaemon: async () => {
        throw new Error('Cannot connect to RPC server');
      },
    });
    await ms.selectWallet('W1');

    const locking = ms.lockWallet();
    const lockRejected = assert.rejects(locking, /aborted/);
    await lockStarted;

    await ms.forceLockWallet();
    await lockRejected;

    assert.equal(lockAborted, true);
    assert.deepEqual(
      stopDaemonCalls.map(c => c.timeoutMs),
      [2_000]
    );
    assert.deepEqual(spawnedDaemons[0].proc.signals, ['SIGKILL']);
    assert.equal(ms.getWalletsStats().name, undefined);
  }
});

test('ManagerService serializes selectWallet against setNetwork, concurrent selectWallet, create/import, lock, and shutdown', async t => {
  packagedApp(t);

  // 1. selectWallet awaiting validatePeerAddress + concurrent setNetwork must cancel selectWallet and spawn nothing.
  {
    let validationAborted = false;
    let validationStarted = false;
    const {ms, spawnedDaemons, getNetwork} = createIntegratedManager({
      customPeer: {address: '10.0.0.1', port: 44108},
    });
    ms.validatePeerAddress = (_addr, _port, signal) =>
      new Promise(resolve => {
        validationStarted = true;
        signal?.addEventListener('abort', () => {
          validationAborted = true;
          resolve({valid: false, error: 'cancelled'});
        });
      });

    const selecting = ms.selectWallet('W1');
    const selectRejected = assert.rejects(selecting, /cancelled/);
    await until(() => validationStarted);

    const switched = await ms.setNetwork('testnet');
    await selectRejected;

    assert.equal(validationAborted, true);
    assert.deepEqual(switched, {success: true, network: 'testnet'});
    assert.equal(getNetwork(), 'testnet');
    assert.equal(spawnedDaemons.length, 0);
  }

  // 2. create() post-setupChild race with setNetwork must never spawn the daemon after stop completes.
  {
    let finishSetup;
    const {ms, spawnedDaemons} = createIntegratedManager({
      existingWallets: [],
      onSpawnDaemon: entry => {
        if (entry.isSetup) {
          finishSetup = () => {
            entry.proc.stdout.emit('data', 'one two three four five six seven eight nine ten eleven twelve\n');
            entry.proc.exit(0);
          };
        }
      },
    });

    const creating = ms.create({name: 'FreshWallet', password: 'pass'});
    const createRejected = assert.rejects(creating, /cancelled/);
    await until(() => typeof finishSetup === 'function');

    // Race setupChild exiting 0 against setNetwork on the same tick.
    finishSetup();
    const switched = ms.setNetwork('testnet');
    await Promise.all([switched, createRejected]);

    assert.equal(spawnedDaemons.filter(d => !d.isSetup).length, 0);
  }

  // 2b. import() post-setupChild race with shutdown must never spawn the daemon after stop completes.
  {
    let finishSetup;
    const {ms, spawnedDaemons} = createIntegratedManager({
      existingWallets: [],
      onSpawnDaemon: entry => {
        if (entry.isSetup) {
          finishSetup = () => entry.proc.exit(0);
        }
      },
    });

    const importing = ms.import({
      name: 'ImportedWallet',
      seed: 'one two three four five six seven eight nine ten eleven twelve',
      password: 'pass',
    });
    const importRejected = assert.rejects(importing, /shutting down|cancelled/);
    await until(() => typeof finishSetup === 'function');

    finishSetup();
    const shuttingDown = ms.shutdown();
    await Promise.all([shuttingDown, importRejected]);

    assert.equal(spawnedDaemons.filter(d => !d.isSetup).length, 0);
  }

  // 3. Concurrent selectWallet("W1") + selectWallet("W2") must stop W1 before spawning W2 (no double-spawn/orphan).
  {
    let resolveW1Spawned;
    const w1Spawned = new Promise(resolve => {
      resolveW1Spawned = resolve;
    });
    const {ms, spawnedDaemons} = createIntegratedManager({
      onSpawnDaemon: entry => {
        if (!entry.isSetup && spawnedDaemons.length === 1) {
          resolveW1Spawned();
        }
      },
      onGetBalance: async config => {
        if (/[\\/]W1$/.test(config.dataDir)) {
          throw new Error('still starting');
        }
        return 0;
      },
    });
    const s1 = ms.selectWallet('W1');
    const s1Rejected = assert.rejects(s1, /cancelled/);
    await w1Spawned;

    const s2 = ms.selectWallet('W2');
    await Promise.all([s1Rejected, s2]);

    const daemons = spawnedDaemons.filter(d => !d.isSetup);
    assert.equal(daemons.length, 2);
    assert.equal(daemons[0].proc.exitCode !== null || daemons[0].proc.signalCode !== null, true);
    assert.equal(daemons[1].proc.exitCode, null);
    assert.equal(ms.getWalletsStats().name, 'W2');
  }

  // 4. lockWallet + forceLockWallet aborts hung walletlock RPC; lockWallet + selectWallet never stops the new wallet.
  {
    let lockAborted = false;
    let lockStarted = false;
    const {ms, spawnedDaemons, lockCalls} = createIntegratedManager({
      onLockWallet: (_config, _timeoutMs, signal) =>
        new Promise((_resolve, reject) => {
          lockStarted = true;
          signal?.addEventListener('abort', () => {
            lockAborted = true;
            reject(new Error('aborted'));
          });
        }),
    });

    await ms.selectWallet('W1');
    const locking = ms.lockWallet();
    const lockRejected = assert.rejects(locking, /aborted/);
    await until(() => lockStarted);

    // Calling selectWallet("W2") while walletlock is in flight aborts lockWallet, finishes stopping W1, then opens W2 cleanly.
    const opening = ms.selectWallet('W2');
    await Promise.all([lockRejected, opening]);

    assert.equal(lockAborted, true);
    assert.equal(lockCalls[0].timeoutMs, 5_000);
    const daemons = spawnedDaemons.filter(d => !d.isSetup);
    assert.equal(daemons.length, 2);
    assert.equal(daemons[0].proc.exitCode !== null || daemons[0].proc.signalCode !== null, true);
    assert.equal(daemons[1].proc.exitCode, null);
    assert.equal(ms.getWalletsStats().name, 'W2');

    // forceLockWallet aborts an in-flight lockWallet and clears currentWallet cleanly.
    lockStarted = false;
    lockAborted = false;
    const locking2 = ms.lockWallet();
    const lock2Rejected = assert.rejects(locking2, /aborted/);
    await until(() => lockStarted);
    await ms.forceLockWallet();
    await lock2Rejected;
    assert.equal(lockAborted, true);
    assert.equal(daemons[1].proc.exitCode !== null || daemons[1].proc.signalCode !== null, true);
    assert.equal(ms.getWalletsStats().name, undefined);
  }

  // 5. shutdown() cancels in-flight selectWallet and rejects any subsequent lifecycle calls.
  {
    let validationStarted = false;
    const {ms, spawnedDaemons} = createIntegratedManager({
      customPeer: {address: '10.0.0.1', port: 44108},
    });
    ms.validatePeerAddress = (_addr, _port, signal) =>
      new Promise(resolve => {
        validationStarted = true;
        signal?.addEventListener('abort', () => resolve({valid: false, error: 'cancelled'}));
      });

    const selecting = ms.selectWallet('W1');
    const selectRejected = assert.rejects(selecting, /shutting down|cancelled/);
    await until(() => validationStarted);

    await ms.shutdown();
    await selectRejected;
    assert.equal(spawnedDaemons.length, 0);
    await assert.rejects(() => ms.selectWallet('W1'), /shutting down/);
  }
});

test('WalletDashboard Lock button blocks double-clicks, routes block recovery to forceLockWallet, and defers clearWalletData', async () => {
  const events = [];
  let stateValues;
  let stateIdx;
  let refValues;
  let refIdx;
  let syncPhase = 'synced';
  let resolveLock;
  let rejectLock;

  const reactMock = {
    useState: init => {
      const idx = stateIdx++;
      if (!(idx in stateValues)) stateValues[idx] = init;
      return [
        stateValues[idx],
        val => {
          stateValues[idx] = typeof val === 'function' ? val(stateValues[idx]) : val;
        },
      ];
    },
    useRef: init => {
      const idx = refIdx++;
      if (!(idx in refValues)) refValues[idx] = {current: init};
      return refValues[idx];
    },
  };

  const jsxRuntime = {
    jsx: (type, props) => ({type, props}),
    jsxs: (type, props) => ({type, props}),
    Fragment: Symbol('Fragment'),
  };

  const findElements = (node, pred, out = []) => {
    if (!node || typeof node !== 'object') return out;
    if (Array.isArray(node)) {
      for (const child of node) findElements(child, pred, out);
      return out;
    }
    if (pred(node)) out.push(node);
    if (node.props?.children) findElements(node.props.children, pred, out);
    return out;
  };

  const prevWindow = globalThis.window;
  globalThis.window = {
    appBridge: {
      wallet: {
        lockWallet: () => {
          events.push('lockWallet');
          return new Promise((resolve, reject) => {
            resolveLock = resolve;
            rejectLock = reject;
          });
        },
        forceLockWallet: () => {
          events.push('forceLockWallet');
          return new Promise((resolve, reject) => {
            resolveLock = resolve;
            rejectLock = reject;
          });
        },
      },
    },
  };

  try {
    const load = loadSource({
      react: reactMock,
      'react/jsx-runtime': jsxRuntime,
      'react-router-dom': {
        useNavigate: () => path => events.push(`navigate:${path}`),
      },
      'lucide-react': new Proxy({}, {get: () => () => null}),
      '../store/walletStore': {
        useWalletStore: () => ({
          walletName: 'Primary',
          balance: 100,
          activitiesPreview: [],
          headerHeight: 10,
          filterHeaderHeight: 10,
          blockHeight: 10,
          bestPeerHeight: 10,
          syncPhase,
          isBlockchainSynced: syncPhase === 'synced',
          clearWalletData: () => events.push('clearWalletData'),
        }),
      },
      '../lib/crypto': {formatPearlAmount: v => String(v)},
      '../components/ui/tooltip': {
        Tooltip: () => null,
        TooltipContent: () => null,
        TooltipProvider: () => null,
        TooltipTrigger: () => null,
      },
    });
    const {default: WalletDashboard} = load('src/renderer/src/pages/WalletDashboard.tsx');

    const render = () => {
      stateIdx = 0;
      refIdx = 0;
      return WalletDashboard();
    };

    // Case 1: synced phase calls lockWallet, blocks synchronous double-click, disables tiles, defers clearWalletData.
    stateValues = [];
    refValues = [];
    let tree = render();
    const lockTile = findElements(tree, el => el.props?.label === 'Lock')[0];
    assert.ok(lockTile);

    const p1 = lockTile.props.onClick();
    const p2 = lockTile.props.onClick();
    assert.deepEqual(events, ['lockWallet']);

    // Re-render while locking: Lock label switches to "Locking...", all tiles and View All are disabled.
    tree = render();
    const lockingTile = findElements(tree, el => el.props?.label === 'Locking...')[0];
    assert.equal(lockingTile.props.disabled, true);
    const sendTile = findElements(tree, el => el.props?.label === 'Send')[0];
    assert.equal(sendTile.props.disabled, true);
    const viewAllBtn = findElements(tree, el => el.type === 'button' && el.props?.children === 'View All')[0];
    assert.equal(viewAllBtn.props.disabled, true);

    resolveLock();
    await Promise.all([p1, p2]);
    assert.deepEqual(events, ['lockWallet', 'clearWalletData', 'navigate:/unlock']);

    // Case 2: block recovery calls forceLockWallet and still clears/navigates in finally even if IPC rejects.
    events.length = 0;
    syncPhase = 'blocks';
    stateValues = [];
    refValues = [];
    tree = render();
    const forceTile = findElements(tree, el => el.props?.label === 'Lock')[0];
    const pForce = forceTile.props.onClick();
    assert.deepEqual(events, ['forceLockWallet']);
    rejectLock(new Error('ipc failed'));
    await pForce;
    assert.deepEqual(events, ['forceLockWallet', 'clearWalletData', 'navigate:/unlock']);
  } finally {
    if (prevWindow === undefined) {
      delete globalThis.window;
    } else {
      globalThis.window = prevWindow;
    }
  }
});

test('WalletUnlock disables NetworkSelector and SettingsButton and closes wallet dropdown while unlocking', async () => {
  let stateValues = [];
  let stateIdx = 0;
  let effectRan = false;
  let resolveSelect;
  const NetworkSelector = () => null;
  const SettingsButton = () => null;

  const reactMock = {
    useState: init => {
      const idx = stateIdx++;
      if (!(idx in stateValues)) stateValues[idx] = init;
      return [
        stateValues[idx],
        val => {
          stateValues[idx] = typeof val === 'function' ? val(stateValues[idx]) : val;
        },
      ];
    },
    useEffect: fn => {
      if (!effectRan) {
        effectRan = true;
        fn();
      }
    },
  };
  const jsxRuntime = {
    jsx: (type, props) => ({type, props}),
    jsxs: (type, props) => ({type, props}),
    Fragment: Symbol('Fragment'),
  };
  const findElements = (node, pred, out = []) => {
    if (!node || typeof node !== 'object') return out;
    if (Array.isArray(node)) {
      for (const child of node) findElements(child, pred, out);
      return out;
    }
    if (pred(node)) out.push(node);
    if (node.props?.children) findElements(node.props.children, pred, out);
    return out;
  };

  const prevWindow = globalThis.window;
  globalThis.window = {
    appBridge: {
      manager: {
        getExistingWallets: async () => ({walletNames: ['W1', 'W2'], defaultWallet: 'W1'}),
        selectWallet: () =>
          new Promise(resolve => {
            resolveSelect = resolve;
          }),
      },
      wallet: {unlockWallet: async () => {}},
    },
  };

  try {
    const load = loadSource({
      react: reactMock,
      'react/jsx-runtime': jsxRuntime,
      'react-router-dom': {useNavigate: () => () => {}, useLocation: () => ({state: null})},
      'lucide-react': new Proxy({}, {get: () => () => null}),
      '@pearl/ui': {Button: () => null},
      '../store/walletStore': {useWalletStore: () => ({clearWalletData() {}})},
      '../lib/utils': {getErrorMessage: e => String(e)},
      '../components/NetworkSelector': {NetworkSelector},
      '../components/SettingsButton': {SettingsButton},
      '../components/UpgradeCta': {UpgradeCta: () => null},
    });
    const {default: WalletUnlock} = load('src/renderer/src/pages/WalletUnlock.tsx');

    const render = () => {
      stateIdx = 0;
      return WalletUnlock();
    };

    let tree = render();
    await new Promise(resolve => setImmediate(resolve));
    tree = render();
    assert.equal(findElements(tree, el => el.type === NetworkSelector)[0].props.disabled, false);
    assert.equal(findElements(tree, el => el.type === SettingsButton)[0].props.disabled, false);

    // Open the wallet picker dropdown before submitting unlock.
    const pickerToggle = findElements(tree, el => el.type === 'button' && el.props?.disabled === false).find(btn =>
      findElements(btn, child => child.type === 'span' && Array.isArray(child.props?.children)).some(span =>
        span.props.children.join('').includes('Unlock W1')
      )
    );
    assert.ok(pickerToggle);
    pickerToggle.props.onClick();
    tree = render();
    assert.equal(findElements(tree, el => el.type === 'span' && el.props?.children === 'W2').length, 1);

    // Fill password and submit unlock form.
    const pwdInput = findElements(tree, el => el.type === 'input')[0];
    pwdInput.props.onChange({target: {value: 'secret'}});
    tree = render();
    const form = findElements(tree, el => el.type === 'form')[0];
    const unlocking = form.props.onSubmit({preventDefault() {}});

    tree = render();
    assert.equal(findElements(tree, el => el.type === NetworkSelector)[0].props.disabled, true);
    assert.equal(findElements(tree, el => el.type === SettingsButton)[0].props.disabled, true);
    assert.equal(findElements(tree, el => el.type === 'span' && el.props?.children === 'W2').length, 0);

    resolveSelect();
    await unlocking;
    tree = render();
    assert.equal(findElements(tree, el => el.type === 'span' && el.props?.children === 'W2').length, 0);
  } finally {
    if (prevWindow === undefined) {
      delete globalThis.window;
    } else {
      globalThis.window = prevWindow;
    }
  }
});

test('before-quit prevents repeat quit events until in-flight shutdown finishes without leaking exit listeners', async () => {
  const appEvents = new EventEmitter();
  let quitCalls = 0;
  let stopWalletCalls = 0;
  let releaseStop;

  class StubManagerService {
    shutdown() {
      stopWalletCalls++;
      return new Promise(resolve => {
        releaseStop = resolve;
      });
    }
  }

  const exitListenersBefore = process.listenerCount('exit');
  const realSetInterval = globalThis.setInterval;
  const realConsole = {
    log: console.log,
    error: console.error,
    warn: console.warn,
    info: console.info,
    debug: console.debug,
  };
  const timers = [];
  const removeActiveSetupFiles = () => {};
  globalThis.setInterval = (...args) => {
    const id = realSetInterval(...args);
    timers.push(id);
    return id;
  };

  try {
    const appMock = Object.assign(appEvents, {
      getVersion: () => '3.0.0',
      requestSingleInstanceLock: () => true,
      whenReady: () => Promise.resolve(),
      quit: () => {
        quitCalls++;
      },
      exit: () => {},
    });
    const silentLog = {
      transports: {file: {level: 'info', getFile: () => ({path: '/tmp/test.log'})}, console: {level: 'info'}},
      log() {},
      error() {},
      warn() {},
      info() {},
      debug() {},
    };

    const load = loadSource({
      electron: {app: appMock, BrowserWindow: {getAllWindows: () => []}},
      '@electron-toolkit/utils': {electronApp: {setAppUserModelId() {}}, optimizer: {watchWindowShortcuts() {}}},
      'electron-log': silentLog,
      './ipc/register-wallet-ipc': {registerWalletIpc() {}},
      './ipc/register-window-ipc': {registerWindowIpc() {}},
      './ipc/register-manager-ipc': {registerManagerIpc() {}},
      './ipc/register-sync-ipc': {registerSyncIpc() {}},
      './ipc/register-update-ipc': {registerUpdateIpc() {}},
      './services/window-service/window-service': {WindowService: class {}},
      './services/window-service/create-window': {createMainWindow: () => ({})},
      './services/manager-service': {ManagerService: StubManagerService},
      './services/setup-file': {removeActiveSetupFiles},
      './services/sync-service': {SyncService: class {}},
      './services/update-service/update-service': {
        UpdateService: class {
          start() {}
          stop() {}
          notifyWindowFocus() {}
        },
      },
      './config/consts': {UPDATE_RELEASE_TAG_PREFIX: '', UPDATE_REPO_NAME: '', UPDATE_REPO_OWNER: ''},
    });

    load('src/main/index.ts');
    await new Promise(resolve => setImmediate(resolve));

    const makeEvent = () => ({
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
    });

    const first = makeEvent();
    appEvents.emit('before-quit', first);
    assert.equal(first.defaultPrevented, true);
    assert.equal(stopWalletCalls, 1);
    assert.equal(quitCalls, 0);

    // A second before-quit while shutdown is still running must still be prevented and must not re-run shutdown.
    const second = makeEvent();
    appEvents.emit('before-quit', second);
    assert.equal(second.defaultPrevented, true);
    assert.equal(stopWalletCalls, 1);
    assert.equal(quitCalls, 0);

    releaseStop();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(quitCalls, 1);

    // Once cleanup finishes, the resumed quit proceeds without preventDefault.
    const finalEvent = makeEvent();
    appEvents.emit('before-quit', finalEvent);
    assert.equal(finalEvent.defaultPrevented, false);
  } finally {
    process.off('exit', removeActiveSetupFiles);
    for (const id of timers) clearInterval(id);
    globalThis.setInterval = realSetInterval;
    Object.assign(console, realConsole);
  }

  assert.equal(process.listenerCount('exit'), exitListenersBefore);
});
