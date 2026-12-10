import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { loadSource } from './load-source.mjs';

const load = loadSource();
const { isValidFilename, displayToFs, fsToDisplay } = load('src/utils/filename-utils.ts');
const { assertPathContained, resolveWalletDataDir } = load('src/main/services/wallet-paths.ts');

test('isValidFilename accepts safe cross-platform names and rejects traversal, colons, separators, controls, and reserved names', () => {
  const valid = [
    'My Wallet',
    'wallet-1',
    'savings_2026',
    'wallet.v2',
    '.hidden-wallet',
    '日本語ウォレット',
    'a'.repeat(255),
  ];
  for (const name of valid) {
    assert.equal(isValidFilename(name), true, `expected valid: ${JSON.stringify(name)}`);
  }

  const invalid = [
    '',
    ' ',
    '   ',
    '.',
    '..',
    ' .. ',
    ' leading',
    'trailing ',
    'trailing.',
    '...',
    '..:..:target',
    'a:b',
    'C:foo',
    'a/b',
    '/etc/passwd',
    '../escape',
    'a\\b',
    '..\\escape',
    '\\\\server\\share',
    'bad<name',
    'bad>name',
    'bad"name',
    'bad|name',
    'bad?name',
    'bad*name',
    'nul\0byte',
    'line\nbreak',
    'carriage\rreturn',
    'tab\tchar',
    'ctrl\x1fchar',
    'del\x7fchar',
    'CON',
    'con',
    'CON.txt',
    'PRN',
    'AUX',
    'NUL',
    'nul.db',
    'COM1',
    'com9.wallet',
    'LPT1',
    'lpt9.backup',
    'a'.repeat(256),
  ];
  for (const name of invalid) {
    assert.equal(isValidFilename(name), false, `expected invalid: ${JSON.stringify(name)}`);
  }
});

test('displayToFs and fsToDisplay forbid colons and separators with no POSIX translation', () => {
  assert.equal(displayToFs('My Wallet'), 'My Wallet');
  assert.equal(displayToFs('  My Wallet  '), 'My Wallet');
  assert.equal(fsToDisplay('My Wallet'), 'My Wallet');

  for (const bad of ['..', '.', ' .. ', '..:..:target', 'foo:bar', 'foo/bar', 'foo\\bar', 'CON', 'a\0b']) {
    assert.throws(() => displayToFs(bad), /filename/i, `displayToFs should throw for ${JSON.stringify(bad)}`);
  }
  for (const bad of ['', '.', '..', '..:..:target', 'foo:bar', 'foo/bar', 'foo\\bar']) {
    assert.throws(() => fsToDisplay(bad), /filename/i, `fsToDisplay should throw for ${JSON.stringify(bad)}`);
  }
});

test('assertPathContained and resolveWalletDataDir enforce strict containment inside baseDir', () => {
  const baseDir = path.join(os.tmpdir(), 'pearl-base-wallets');

  assert.equal(
    assertPathContained(baseDir, path.join(baseDir, 'wallet1')),
    path.resolve(baseDir, 'wallet1')
  );
  assert.equal(
    resolveWalletDataDir(baseDir, 'wallet1'),
    path.resolve(baseDir, 'wallet1')
  );

  assert.throws(() => assertPathContained(baseDir, baseDir), /escapes/i);
  assert.throws(() => assertPathContained(baseDir, path.join(baseDir, '..')), /escapes/i);
  assert.throws(() => assertPathContained(baseDir, `${baseDir}-sibling`), /escapes/i);
  assert.throws(() => assertPathContained(baseDir, path.join(baseDir, '..', 'outside')), /escapes/i);

  for (const badName of ['.', '..', ' .. ', '..:..:target', '../outside', 'a/b', 'a\\b', 'CON', 'x\0y']) {
    assert.throws(() => resolveWalletDataDir(baseDir, badName), /Invalid wallet name/i);
  }
});

test('ManagerService rejects path traversal and symlinked wallet directories before touching disk', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'pearl-mgr-sec-'));
  const baseDir = path.join(root, 'wallet-data');
  const outsideTarget = path.join(root, 'outside-target');
  const sentinelFile = path.join(outsideTarget, 'sentinel.txt');
  fs.mkdirSync(outsideTarget, { recursive: true });
  fs.writeFileSync(sentinelFile, 'keep-me');

  let walletProcessConstructed = 0;
  const { ManagerService } = loadSource({
    './wallet-service/wallet-service.ts': { WalletService: class {} },
    './wallet-process.ts': {
      WalletProcess: class {
        constructor() {
          walletProcessConstructed++;
        }
      },
    },
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({ name: 'mainnet', rpcPort: 8335, dataSubdir: 'mainnet' }),
      getCurrentNetwork: () => 'mainnet',
      setCurrentNetwork: () => {},
      getAllNetworks: () => ['mainnet', 'testnet'],
    },
    '../config/network-settings': {
      saveSelectedNetwork: () => {},
    },
    '../config/peer-settings': {
      getCustomPeer: () => null,
      getPeerSettings: () => ({}),
      setCustomPeer: () => {},
      resetToDefaultPeer: () => {},
    },
  })('src/main/services/manager-service.ts');

  try {
    const manager = new ManagerService(baseDir);

    const attacks = ['..', '.', ' .. ', '..:..:outside-target', '../outside-target', '..\\outside-target', 'CON'];
    for (const attack of attacks) {
      await assert.rejects(() => manager.create({ name: attack, password: 'secret' }), /Invalid wallet name/i);
      await assert.rejects(
        () => manager.import({ name: attack, seed: 'a '.repeat(12).trim(), password: 'secret' }),
        /Invalid wallet name/i
      );
      await assert.rejects(() => manager.selectWallet(attack), /Invalid wallet name/i);
    }

    // Pre-planted symlink inside baseDir pointing outside must be rejected and ignored.
    const symlinkPath = path.join(baseDir, 'linked-wallet');
    fs.symlinkSync(outsideTarget, symlinkPath);
    fs.mkdirSync(path.join(outsideTarget, 'mainnet'), { recursive: true });
    fs.writeFileSync(path.join(outsideTarget, 'mainnet', 'wallet.db'), 'fake');

    await assert.rejects(() => manager.create({ name: 'linked-wallet', password: 'secret' }), /symbolic link/i);
    await assert.rejects(() => manager.selectWallet('linked-wallet'), /symbolic link/i);

    // Valid wallet is discovered via disk entry.name; symlinked directory is excluded.
    const validWalletDb = path.join(baseDir, 'My Wallet', 'mainnet', 'wallet.db');
    fs.mkdirSync(path.dirname(validWalletDb), { recursive: true });
    fs.writeFileSync(validWalletDb, 'db-bytes');

    const { walletNames, defaultWallet } = await manager.getExistingWallets();
    assert.deepEqual(walletNames, ['My Wallet']);
    assert.equal(defaultWallet, 'My Wallet');

    assert.equal(walletProcessConstructed, 0);
    assert.equal(fs.readFileSync(sentinelFile, 'utf8'), 'keep-me');
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('WalletProcess refuses rmSync/unlinkSync/write outside baseWalletDir', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'pearl-wp-sec-'));
  const baseDir = path.join(root, 'wallet-data');
  const outsideDir = path.join(root, 'outside');
  const outsideNetworkDir = path.join(outsideDir, 'mainnet');
  const outsideDb = path.join(outsideDir, 'wallet.db');
  fs.mkdirSync(baseDir, { recursive: true });
  fs.mkdirSync(outsideNetworkDir, { recursive: true });
  fs.writeFileSync(path.join(outsideNetworkDir, 'keep.txt'), 'intact');
  fs.writeFileSync(outsideDb, 'intact-db');

  let spawnCalls = 0;
  const { WalletProcess } = loadSource({
    child_process: {
      spawn: () => {
        spawnCalls++;
        throw new Error('should not spawn');
      },
    },
    electron: { app: { isPackaged: false } },
    '../config/network-config': {
      getCurrentNetworkConfig: () => ({ rpcPort: 8335, walletFlag: '', dataSubdir: 'mainnet' }),
    },
    './wallet-service/wallet-service': {},
  })('src/main/services/wallet-process.ts');

  try {
    const wp = new WalletProcess(
      {
        baseWalletDir: baseDir,
        dataDir: outsideDir,
        rpcUser: 'abcd',
        rpcPassword: 'ef01',
      },
      { getBalance: async () => 0, stopDaemon: async () => {} }
    );
    wp.getBinaryPath = () => '/fake/oyster';
    wp.killExistingWalletProcesses = async () => {};

    const createRes = await wp.createWalletAndGetSeed('pass');
    assert.equal(createRes.success, false);
    assert.match(createRes.error, /escapes/i);

    await assert.rejects(() => wp.start(), /escapes/i);

    assert.equal(spawnCalls, 0);
    assert.equal(fs.readFileSync(path.join(outsideNetworkDir, 'keep.txt'), 'utf8'), 'intact');
    assert.equal(fs.readFileSync(outsideDb, 'utf8'), 'intact-db');
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
