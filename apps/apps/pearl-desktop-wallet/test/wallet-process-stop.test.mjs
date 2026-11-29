import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import http from 'node:http';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

class FakeOyster extends EventEmitter {
  constructor({exitsOn = [], exitDelayMs = 0} = {}) {
    super();
    this.pid = 4242;
    this.exitCode = null;
    this.signalCode = null;
    this.signals = [];
    this.exitsOn = new Set(exitsOn);
    this.exitDelayMs = exitDelayMs;
    this.stdout = new EventEmitter();
    this.stderr = new EventEmitter();
  }

  kill(signal) {
    this.signals.push(signal);
    if (this.exitsOn.has(signal)) {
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

function packagedApp(t) {
  process.resourcesPath = '/opt/wallet/resources';
  t.after(() => {
    delete process.resourcesPath;
  });
}

async function until(condition, timeoutMs = 5000) {
  for (let waited = 0; !condition(); waited += 10) {
    assert.ok(waited < timeoutMs, 'timed out waiting for condition');
    await new Promise(resolve => setTimeout(resolve, 10));
  }
}

function createWalletProcess({oyster, walletService, onLsof, onTaskkill}) {
  const spawned = [];
  const spawn = (command, args) => {
    spawned.push({command, args});
    if (command === 'lsof') {
      const lsof = new EventEmitter();
      lsof.stdout = new EventEmitter();
      if (onLsof) {
        onLsof(lsof);
      } else {
        setImmediate(() => lsof.emit('close', 1));
      }
      return lsof;
    }
    if (command === 'taskkill') {
      const tk = new EventEmitter();
      tk.exitCode = null;
      tk.signalCode = null;
      tk.kill = () => true;
      if (onTaskkill) {
        onTaskkill(tk);
      } else {
        setImmediate(() => {
          tk.exitCode = 1;
          tk.emit('exit', 1, null);
        });
      }
      return tk;
    }
    return typeof oyster === 'function' ? oyster() : oyster;
  };
  const load = loadSource({
    child_process: {spawn},
    electron: {app: {isPackaged: true}},
    fs: {existsSync: () => true, accessSync() {}, constants: {F_OK: 0, X_OK: 1}},
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({rpcPort: 8335, walletFlag: '', dataSubdir: 'mainnet'}),
    },
    './setup-file': {
      removeSetupFile() {},
      setupFileGeneration: () => 1,
      untrackSetupFile() {},
      writeSetupFile: () => '/tmp/wallet-setup.json',
    },
  });
  const {WalletProcess} = load('src/main/services/wallet-process.ts');
  const config = {dataDir: '/tmp/wallet', rpcUser: 'user', rpcPassword: 'pass'};
  return {wallet: new WalletProcess(config, walletService), spawned};
}

test('stop asks oyster to exit over RPC and leaves it unsignalled', async t => {
  packagedApp(t);
  const oyster = new FakeOyster();
  const stopRequests = [];
  const walletService = {
    getBalance: async () => 0,
    stopDaemon: async timeoutMs => {
      stopRequests.push(timeoutMs);
      setTimeout(() => oyster.exit(0), 10);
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
  const walletService = {
    getBalance: async () => 0,
    stopDaemon: async () => {
      stopCalls++;
      if (!rpcOpen) {
        throw new Error('Cannot connect to RPC server: http://127.0.0.1:8335');
      }
      // Mirror oyster closing its RPC listener immediately while flushing databases before exiting.
      rpcOpen = false;
      setTimeout(() => oyster.exit(0), 40);
      return 'oyster stopping';
    },
  };
  const {wallet} = createWalletProcess({oyster, walletService});

  await wallet.start();

  // Pin win32 after start() so getBinaryPath() uses the host arch while stop() exercises the Windows taskkill path.
  const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform');
  Object.defineProperty(process, 'platform', {...realPlatform, value: 'win32'});
  t.after(() => Object.defineProperty(process, 'platform', realPlatform));

  const first = wallet.stop();
  const second = wallet.stop();
  const third = wallet.stop({force: true});

  assert.strictEqual(first, second);
  assert.strictEqual(first, third);
  await Promise.all([first, second, third]);

  assert.equal(stopCalls, 1);
  assert.deepEqual(oyster.signals, []);
  assert.equal(wallet.isRunning(), false);
});

test('stop during pre-spawn cleanup prevents spawning an orphaned daemon', async t => {
  packagedApp(t);
  const oyster = new FakeOyster();
  let releaseLsof;
  const {wallet, spawned} = createWalletProcess({
    oyster,
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
    onLsof: lsof => {
      releaseLsof = () => lsof.emit('close', 1);
    },
  });

  const starting = wallet.start();
  const startRejected = assert.rejects(starting, /cancelled/);
  await until(() => typeof releaseLsof === 'function');

  await wallet.stop();
  releaseLsof();
  await startRejected;

  assert.equal(spawned.filter(s => s.command !== 'lsof').length, 0);
  assert.equal(wallet.isRunning(), false);
  assert.equal(wallet.getStatus().pid, undefined);
});

test('stop during pre-spawn 500ms sleep cancels start promptly without spawning a daemon', async t => {
  packagedApp(t);
  const oyster = new FakeOyster();
  const {wallet, spawned} = createWalletProcess({
    oyster,
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
  });

  const starting = wallet.start();
  const startRejected = assert.rejects(starting, /cancelled/);
  await new Promise(resolve => setTimeout(resolve, 30));

  const stopStarted = Date.now();
  await wallet.stop();
  await startRejected;

  assert.ok(Date.now() - stopStarted < 250);
  assert.equal(spawned.filter(s => s.command !== 'lsof').length, 0);
  assert.equal(wallet.getStatus().pid, undefined);
});

test('stop during RPC polling stops the spawned daemon and prevents start from resolving as running', async t => {
  packagedApp(t);
  const oyster = new FakeOyster({exitsOn: ['SIGTERM'], exitDelayMs: 25});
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

test('force-stop grace exceeds the 4.9s recovery pollCFilter window and skips SIGTERM on failure', async t => {
  packagedApp(t);
  const oyster = new FakeOyster({exitsOn: ['SIGKILL'], exitDelayMs: 5});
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

  assert.equal(timeouts.length, 1);
  assert.ok(timeouts[0] >= 5_000, `expected force-stop grace >= 5000ms, got ${timeouts[0]}`);
  assert.deepEqual(oyster.signals, ['SIGKILL']);
});

test('HTTP 429 from daemon RPC throttle is treated as not delivered and falls back in staged order', async t => {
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

  // Verify the RPC error surfaces the HTTP 429 status directly.
  await assert.rejects(() => rpcMethods.stopDaemon(5000), /HTTP 429/);

  // Verify WalletProcess.stop treats HTTP 429 as undelivered and falls back to SIGTERM without waiting 10s.
  const oyster = new FakeOyster({exitsOn: ['SIGTERM'], exitDelayMs: 10});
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

  // Also verify a resolved non-2xx / plain-text 429 response is rejected rather than treated as delivered.
  const loadMocked = loadSource({
    axios: {
      post: async () => ({status: 429, data: '429 Too Many Requests'}),
      isAxiosError: () => false,
    },
  });
  const {RpcClient: MockedRpcClient} = loadMocked('src/main/services/rpc-client.ts');
  const {WalletRpcMethods: MockedMethods} = loadMocked('src/main/services/wallet-service/wallet-rpc-methods.ts');
  const mockedMethods = new MockedMethods(
    new MockedRpcClient({rpcHost: 'http://127.0.0.1', rpcPort: 8335, rpcUser: 'u', rpcPassword: 'p'})
  );
  await assert.rejects(() => mockedMethods.stopDaemon(5000), /HTTP 429/);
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
          // Hold longer than the 1000ms poll interval so setInterval would overlap calls.
          await new Promise(resolve => setTimeout(resolve, 2200));
          throw new Error('still loading');
        }
        return 0;
      } finally {
        inFlight--;
      }
    },
    stopDaemon: async () => 'oyster stopping',
  };
  const {wallet} = createWalletProcess({oyster, walletService});

  await wallet.start();
  assert.equal(maxInFlight, 1);
  assert.equal(calls, 2);
});

test('spawn error clears process reference so subsequent start is not blocked', async t => {
  packagedApp(t);
  const failing = new FakeOyster();
  const {wallet, spawned} = createWalletProcess({
    oyster: failing,
    walletService: {getBalance: async () => 0, stopDaemon: async () => 'oyster stopping'},
  });

  const starting = wallet.start();
  const startRejected = assert.rejects(starting, /Failed to start wallet: ENOENT/);
  await until(() => spawned.some(s => s.command !== 'lsof'));
  failing.emit('error', new Error('ENOENT'));
  await startRejected;

  assert.equal(wallet.getStatus().pid, undefined);
  assert.equal(wallet.isRunning(), false);
});

test('ManagerService stop paths coalesce concurrent stops and stop starting daemons', async () => {
  let stopSetupCalls = 0;
  let stopCalls = 0;
  const stopOptions = [];
  let lockRpcCalls = 0;
  let lockShouldFail = false;
  let releaseStop;

  class FakeWalletService {
    async lockWallet() {
      lockRpcCalls++;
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

  // Concurrent stopWalletProcess calls must share one promise even when isRunning === false.
  const s1 = ms.stopWalletProcess();
  const s2 = ms.stopWalletProcess({force: true});
  assert.strictEqual(s1, s2);
  await until(() => typeof releaseStop === 'function');
  releaseStop();
  await Promise.all([s1, s2]);
  assert.equal(stopSetupCalls, 1);
  assert.equal(stopCalls, 1);

  // forceLockWallet skips walletlock RPC and forwards {force: true}.
  releaseStop = null;
  const forceLock = ms.forceLockWallet();
  await until(() => typeof releaseStop === 'function');
  releaseStop();
  await forceLock;
  assert.equal(lockRpcCalls, 0);
  assert.deepEqual(stopOptions[1], {force: true});
  assert.equal(ms.getWalletsStats().name, undefined);

  // Concurrent lockWallet shares one promise and still stops the daemon if walletlock fails.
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
  assert.equal(stopCalls, 3);
  assert.equal(ms.getWalletsStats().name, undefined);
});

test('before-quit prevents repeat quit events until in-flight shutdown finishes', async () => {
  const appEvents = new EventEmitter();
  let quitCalls = 0;
  let stopWalletCalls = 0;
  let releaseStop;

  class StubManagerService {
    stopWalletProcess() {
      stopWalletCalls++;
      return new Promise(resolve => {
        releaseStop = resolve;
      });
    }
  }

  const realSetInterval = globalThis.setInterval;
  const realConsole = {
    log: console.log,
    error: console.error,
    warn: console.warn,
    info: console.info,
    debug: console.debug,
  };
  const timers = [];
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
      './services/setup-file': {removeActiveSetupFiles() {}},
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
    for (const id of timers) clearInterval(id);
    globalThis.setInterval = realSetInterval;
    Object.assign(console, realConsole);
  }
});
