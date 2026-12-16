import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { loadSource } from './load-source.mjs';

const {
  formatRpcConfig,
  writeRpcConfigFile,
  rpcConfigFileGeneration,
  removeRpcConfigFile,
  removeActiveSetupFiles,
  removeStaleSetupFiles,
  writeSetupFile,
} = loadSource()('src/main/services/setup-file.ts');

class FakeChild extends EventEmitter {
  constructor() {
    super();
    this.pid = 5150;
    this.exitCode = null;
    this.signalCode = null;
    this.stdout = new EventEmitter();
    this.stderr = new EventEmitter();
  }
  kill() {
    return true;
  }
  finish(code = 0) {
    this.exitCode = code;
    this.emit('exit', code, null);
    this.emit('close', code, null);
  }
}

test('formatRpcConfig emits INI key=value lines and rejects newlines or NUL', () => {
  assert.equal(formatRpcConfig('user123', 'pass456'), 'username=user123\npassword=pass456\n');
  assert.throws(() => formatRpcConfig('user\nadmin=1', 'pass'), /control/i);
  assert.throws(() => formatRpcConfig('user', 'pass\r\nfoo=bar'), /control/i);
  assert.throws(() => formatRpcConfig('user\0', 'pass'), /control/i);
});

test('writeRpcConfigFile creates 0o600 file, refuses symlinks, tracks generations, and zero-wipes before unlink', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'pearl-rpc-conf-'));
  try {
    const file = writeRpcConfigFile(dir, 'deadbeef', 'cafebabe');
    assert.equal(fs.readFileSync(file, 'utf8'), 'username=deadbeef\npassword=cafebabe\n');
    if (process.platform !== 'win32') {
      assert.equal(fs.statSync(file).mode & 0o777, 0o600);
    }

    // Hardlink lets us inspect the inode bytes after removeRpcConfigFile wipes and unlinks `file`.
    const hardlink = path.join(dir, 'inode-probe');
    fs.linkSync(file, hardlink);
    const gen1 = rpcConfigFileGeneration(file);

    // Rewrite bumps generation so stale gen1 removal cannot wipe the newer config.
    writeRpcConfigFile(dir, 'newuser', 'newpass');
    removeRpcConfigFile(file, gen1);
    assert.equal(fs.readFileSync(file, 'utf8'), 'username=newuser\npassword=newpass\n');

    // First inode was wiped during rewrite before unlink.
    const wipedFirst = fs.readFileSync(hardlink);
    assert.equal(wipedFirst.every(b => b === 0), true);
    fs.unlinkSync(hardlink);

    // Current active file is wiped and unlinked by quit cleanup.
    const hardlink2 = path.join(dir, 'inode-probe-2');
    fs.linkSync(file, hardlink2);
    removeActiveSetupFiles();
    assert.equal(fs.existsSync(file), false);
    assert.equal(fs.readFileSync(hardlink2).every(b => b === 0), true);
    fs.unlinkSync(hardlink2);

    // Symlink at target path must be unlinked (not followed) on write.
    const outside = path.join(dir, 'outside.txt');
    fs.writeFileSync(outside, 'untouched');
    fs.symlinkSync(outside, file);
    writeRpcConfigFile(dir, 'u1', 'p1');
    assert.equal(fs.readFileSync(outside, 'utf8'), 'untouched');
    assert.equal(fs.lstatSync(file).isSymbolicLink(), false);
    removeActiveSetupFiles();
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('removeStaleSetupFiles cleans stale oyster-rpc.conf and wallet-setup.json in valid subdirs only', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'pearl-stale-'));
  const baseDir = path.join(root, 'wallet-data');
  const walletDir = path.join(baseDir, 'Main');
  const outsideDir = path.join(root, 'outside');
  fs.mkdirSync(walletDir, { recursive: true });
  fs.mkdirSync(outsideDir, { recursive: true });

  const staleSetup = writeSetupFile(walletDir, '{"privatepassphrase":"x"}');
  const staleRpc = writeRpcConfigFile(walletDir, 'u', 'p');
  const outsideRpc = path.join(outsideDir, 'oyster-rpc.conf');
  fs.writeFileSync(outsideRpc, 'keep-outside');
  fs.symlinkSync(outsideDir, path.join(baseDir, 'linked'));

  try {
    removeStaleSetupFiles(baseDir);
    assert.equal(fs.existsSync(staleSetup), false);
    assert.equal(fs.existsSync(staleRpc), false);
    assert.equal(fs.readFileSync(outsideRpc, 'utf8'), 'keep-outside');
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('WalletProcess passes --configfile instead of --username/--password and wipes config on exit', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'pearl-wp-conf-'));
  const baseDir = path.join(root, 'wallet-data');
  const dataDir = path.join(baseDir, 'Primary');
  fs.mkdirSync(dataDir, { recursive: true });

  const rpcUser = 'u'.repeat(32);
  const rpcPassword = 'p'.repeat(64);
  const spawned = [];

  const { WalletProcess } = loadSource({
    child_process: {
      spawn: (bin, args) => {
        const child = new FakeChild();
        spawned.push({ bin, args, child });
        return child;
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
      { baseWalletDir: baseDir, dataDir, rpcUser, rpcPassword },
      {
        getBalance: async () => 0,
        stopDaemon: async () => {
          spawned[spawned.length - 1].child.finish(0);
        },
      }
    );
    wp.getBinaryPath = () => '/fake/oyster';
    wp.killExistingWalletProcesses = async () => {};

    // Retrying an import with the same name cannot replace a database.
    const networkDir = path.join(dataDir, 'mainnet');
    fs.mkdirSync(networkDir);
    const db = path.join(networkDir, 'wallet.db');
    fs.writeFileSync(db, 'existing wallet');
    const duplicate = await wp.importWalletFromSeed('test seed', 'pass');
    assert.equal(duplicate.success, false);
    assert.equal(fs.readFileSync(db, 'utf8'), 'existing wallet');
    fs.unlinkSync(db);
    assert.equal((await wp.importWalletFromSeed('  ', 'pass')).success, false);
    assert.equal((await wp.importWalletFromSeed('test seed', 'pass', 0)).success, false);
    assert.equal(spawned.length, 0);

    // 1. Setup child (createWalletAndGetSeed)
    const createPromise = wp.createWalletAndGetSeed('secret-pass');
    while (spawned.length < 1) {
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    const setupArgs = spawned[0].args;
    assert.equal(setupArgs.some(a => a.includes('--username') || a.includes('--password')), false);
    assert.equal(setupArgs.some(a => a.includes(rpcUser) || a.includes(rpcPassword)), false);
    const setupConfArg = setupArgs.find(a => a.startsWith('--configfile='));
    assert.ok(setupConfArg, 'setup args must include --configfile');
    const setupConfPath = setupConfArg.slice('--configfile='.length);
    assert.equal(fs.readFileSync(setupConfPath, 'utf8'), `username=${rpcUser}\npassword=${rpcPassword}\n`);

    spawned[0].child.stdout.emit('data', 'alpha beta gamma del');
    spawned[0].child.stdout.emit('data', 'ta epsilon zeta eta theta iota kappa lambda mu\n');
    spawned[0].child.finish(0);
    const createResult = await createPromise;
    assert.equal(createResult.success, true);
    assert.equal(createResult.seed, 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu');
    assert.equal(fs.existsSync(networkDir), true);
    assert.equal(fs.existsSync(setupConfPath), false);
    assert.equal(fs.existsSync(path.join(dataDir, 'wallet-setup.json')), false);

    // 2. Daemon start() and stop()
    const startPromise = wp.start();
    while (spawned.length < 2) {
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    const daemonArgs = spawned[1].args;
    assert.equal(daemonArgs.some(a => a.includes('--username') || a.includes('--password')), false);
    assert.equal(daemonArgs.some(a => a.includes(rpcUser) || a.includes(rpcPassword)), false);
    const daemonConfArg = daemonArgs.find(a => a.startsWith('--configfile='));
    assert.ok(daemonConfArg, 'daemon args must include --configfile');
    const daemonConfPath = daemonConfArg.slice('--configfile='.length);
    assert.equal(fs.readFileSync(daemonConfPath, 'utf8'), `username=${rpcUser}\npassword=${rpcPassword}\n`);

    const startRes = await startPromise;
    assert.equal(startRes.success, true);

    await wp.stop();
    assert.equal(fs.existsSync(daemonConfPath), false);

    const restore = wp.importWalletFromSeed('test seed', 'pass', 3);
    while (spawned.length < 3) {
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    const file = spawned[2].args.find(a => a.startsWith('--createfromfile=')).split('=')[1];
    const input = JSON.parse(fs.readFileSync(file, 'utf8'));
    assert.equal(input.AccountCount, 3);
    assert.equal(input.bday, '0');
    spawned[2].child.finish(0);
    assert.equal((await restore).success, true);
    assert.equal(fs.existsSync(file), false);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
