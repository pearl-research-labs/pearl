import assert from 'node:assert/strict';
import {test} from 'node:test';
import {join} from 'node:path';

import {loadSource} from './load-source.mjs';

function createManager(overrides = {}) {
  const {ManagerService} = loadSource({
    './setup-file.ts': {
      ensureDataDir: () => {},
      removeStaleSetupFiles: () => {},
    },
    './wallet-service/wallet-service.ts': {WalletService: class {}},
    './wallet-process.ts': {WalletProcess: class {}},
    '../../utils/filename-utils.ts': {displayToFs: s => s, fsToDisplay: s => s, isValidFilename: () => true},
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({name: 'mainnet', rpcPort: 8335, dataSubdir: 'mainnet'}),
      getCurrentNetwork: () => 'mainnet',
      setCurrentNetwork: () => {},
      getAllNetworks: () => ['mainnet', 'testnet'],
    },
    '../config/peer-settings': {
      getCustomPeer: () => null,
      getPeerSettings: () => ({}),
    },
    ...overrides,
  })('src/main/services/manager-service.ts');

  return new ManagerService();
}

test('invalid exclusive peers leave the running wallet and network policy untouched', async () => {
  const events = [];
  let profiles = {mainnet: {}, testnet: {}};
  const settings = loadSource({
    fs: {readFileSync: () => JSON.stringify(profiles)},
    './network-settings': {
      NETWORK_SETTINGS_FILE: 'network-settings.json',
      saveSettings: (_path, next) => {
        events.push('save');
        profiles = next;
      },
    },
  })('src/main/config/peer-settings.ts');
  settings.applyPeerPolicy();
  const signal = settings.externalSignal();
  const manager = createManager({'../config/peer-settings': settings});
  const wallet = {name: 'primary'};
  manager.currentWallet = wallet;
  manager.stopWalletProcess = async () => {
    assert.ok(signal.aborted);
    events.push('stop');
  };
  for (const address of ['bad host', '224.0.0.1', 'ff02::1', '::ffff:e000:1', '0:0:0:0:0:0:0:0', '::ffff:0.0.0.0']) {
    await assert.rejects(manager.setCustomPeerAddress(address, 44108), /valid IP/);
  }
  await assert.rejects(manager.setCustomPeerAddress('localhost', 0), /valid IP/);
  assert.deepEqual(events, []);
  assert.equal(manager.currentWallet, wallet);
  assert.equal(signal.aborted, false);

  const stop = manager.stopWalletProcess;
  manager.stopWalletProcess = async () => { throw new Error('still running'); };
  await assert.rejects(manager.setCustomPeerAddress('my-node.example', 44108), /still running/);
  assert.equal(manager.currentWallet, wallet);
  assert.deepEqual(events, []);
  assert.equal(settings.getCustomPeer(), null);
  manager.stopWalletProcess = stop;
  await manager.setCustomPeerAddress('my-node.example', 44108);
  assert.deepEqual(events, ['stop', 'save']);
  assert.deepEqual(settings.getCustomPeer(), {address: 'my-node.example', port: 44108});
  assert.equal(settings.externalSignal(), undefined);
});

test('lockWallet coalesces concurrent callers, bounds walletlock timeout, and clears currentWallet', async () => {
  const manager = createManager();
  const lockTimeouts = [];
  let stopCalls = 0;
  let resolveLock;

  manager.currentWallet = {name: 'primary'};
  manager.walletService = {
    lockWallet: timeoutMs => {
      lockTimeouts.push(timeoutMs);
      return new Promise(resolve => {
        resolveLock = resolve;
      });
    },
  };
  manager.walletProcess = {
    isRunning: () => true,
    isStopping: () => false,
    stop: async () => {
      stopCalls++;
    },
  };

  const first = manager.lockWallet();
  const second = manager.lockWallet();
  assert.equal(first, second);

  resolveLock();
  await Promise.all([first, second]);

  assert.equal(lockTimeouts.length, 1);
  assert.ok(lockTimeouts[0] > 0 && lockTimeouts[0] <= 10_000);
  assert.equal(stopCalls, 1);
  assert.equal(manager.getWalletsStats().name, undefined);
});

test('lockWallet skips walletlock RPC when shutdown is already in flight or daemon is not running', async () => {
  for (const [isRunning, isStopping] of [
    [true, true],
    [false, false],
  ]) {
    const manager = createManager();
    let lockCalls = 0;
    let stopCalls = 0;

    manager.currentWallet = {name: 'primary'};
    manager.walletService = {
      lockWallet: async () => {
        lockCalls++;
      },
    };
    manager.walletProcess = {
      isRunning: () => isRunning,
      isStopping: () => isStopping,
      stop: async () => {
        stopCalls++;
      },
    };

    await manager.lockWallet();
    assert.equal(lockCalls, 0);
    assert.equal(stopCalls, 1);
    assert.equal(manager.getWalletsStats().name, undefined);
  }
});

test('lockWallet still stops the daemon and clears currentWallet when walletlock rejects', async () => {
  const manager = createManager();
  let stopCalls = 0;

  manager.currentWallet = {name: 'primary'};
  manager.walletService = {
    lockWallet: async () => {
      throw new Error('RPC timeout');
    },
  };
  manager.walletProcess = {
    isRunning: () => true,
    isStopping: () => false,
    stop: async () => {
      stopCalls++;
    },
  };

  await manager.lockWallet();
  assert.equal(stopCalls, 1);
  assert.equal(manager.getWalletsStats().name, undefined);
});

test('lockWallet retains the active wallet until shutdown succeeds', async () => {
  const manager = createManager();
  manager.currentWallet = {name: 'primary'};
  manager.walletService = {
    lockWallet: async () => {
      throw new Error('RPC timeout');
    },
  };
  manager.walletProcess = {
    isRunning: () => true,
    isStopping: () => false,
    stop: async () => {
      throw new Error('stop boom');
    },
  };

  await assert.rejects(manager.lockWallet(), /stop boom/);
  assert.equal(manager.getWalletsStats().name, 'primary');

  manager.walletService = {lockWallet: async () => {}};
  await assert.rejects(manager.lockWallet(), /stop boom/);
  assert.equal(manager.getWalletsStats().name, 'primary');
  manager.walletProcess.stop = async () => {};
  await manager.lockWallet();
  assert.equal(manager.getWalletsStats().name, undefined);
});

test('forceLockWallet retains the wallet on a failed stop', async () => {
  const manager = createManager();
  const stopOptions = [];

  manager.currentWallet = {name: 'primary'};
  manager.walletProcess = {
    stop: async options => {
      stopOptions.push(options);
      throw new Error('stop error');
    },
  };

  await assert.rejects(manager.forceLockWallet(), /stop error/);
  assert.deepEqual(stopOptions, [{force: true}]);
  assert.equal(manager.getWalletsStats().name, 'primary');
});

test('setup returns the backup before startup and a failed launch never selects a wallet', async () => {
  const saved = new Set();
  let starts = 0;
  const manager = createManager({
    fs: {
      lstatSync: () => ({isSymbolicLink: () => false}),
      existsSync: name => saved.has(name),
    },
    './wallet-process.ts': {
      WalletProcess: class {
        constructor({dataDir}) { this.db = join(dataDir, 'mainnet', 'wallet.db'); }
        async stop() {}
        async createWalletAndGetSeed() {
          saved.add(this.db);
          return {success: true, seed: 'backup'};
        }
        async start() {
          starts++;
          return {success: false, message: 'startup failed'};
        }
      },
    },
  });
  assert.deepEqual(await manager.create({name: 'new', password: 'pass'}), {seed: 'backup'});
  assert.equal(starts, 0);
  await assert.rejects(manager.selectWallet('new'), /startup failed/);
  assert.equal(manager.getWalletsStats().name, undefined);
  await assert.rejects(manager.selectWallet('missing'), /does not exist/);
  assert.equal(starts, 1);
});

test('external requests stay suspended until the selected wallet has started', async () => {
  let enabled = false;
  const manager = createManager({
    '../config/peer-settings': {applyPeerPolicy: () => { enabled = true; }},
  });
  const wallet = {
    async start() {
      assert.equal(enabled, false);
      return {success: true};
    },
  };
  manager.loadWallet = async () => (manager.walletProcess = wallet);
  await manager.selectWallet('primary');
  assert.equal(enabled, true);
});
