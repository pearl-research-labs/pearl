import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {after, test} from 'node:test';

import {loadSource} from './load-source.mjs';

// Point HOME at a temp dir before the module computes its default path, so nothing here can touch ~/.pearl-wallet.
const home = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'network-settings-')));
process.env.HOME = home;
after(() => fs.rmSync(home, {recursive: true, force: true}));

const errors = [];
console.error = (...args) => errors.push(args.join(' '));

const {NETWORK_SETTINGS_FILE, loadSavedNetwork, saveSelectedNetwork} = loadSource()(
  'src/main/config/network-settings.ts',
);

function tempFile() {
  return path.join(fs.mkdtempSync(path.join(home, 'case-')), 'settings', 'network-settings.json');
}

function writeRaw(file, data) {
  fs.mkdirSync(path.dirname(file), {recursive: true});
  fs.writeFileSync(file, data);
}

test('default path lives under HOME/.pearl-wallet/settings', () => {
  assert.equal(NETWORK_SETTINGS_FILE, path.join(home, '.pearl-wallet', 'settings', 'network-settings.json'));
});

test('missing file loads mainnet without logging', () => {
  errors.length = 0;
  assert.equal(loadSavedNetwork(tempFile()), 'mainnet');
  assert.deepEqual(errors, []);
});

test('valid value loads that network', () => {
  const file = tempFile();
  writeRaw(file, JSON.stringify({network: 'testnet'}));
  assert.equal(loadSavedNetwork(file), 'testnet');
  writeRaw(file, JSON.stringify({network: 'mainnet'}));
  assert.equal(loadSavedNetwork(file), 'mainnet');
});

test('damaged or unknown network cannot silently switch to mainnet', () => {
  for (const data of ['{', 'null', '{}', '{"network":"testnet2"}', '{"network":true}']) {
    const file = tempFile();
    writeRaw(file, data);
    assert.throws(() => loadSavedNetwork(file));
  }
});

test('save then load round-trips and creates the directory', () => {
  const file = tempFile();
  saveSelectedNetwork('testnet', file);
  assert.equal(loadSavedNetwork(file), 'testnet');

  saveSelectedNetwork('mainnet', file);
  assert.equal(loadSavedNetwork(file), 'mainnet');
});

test('private and legacy settings prevent all external calls, changing policy aborts active requests', async () => {
  const load = loadSource({
    electron: {app: {getVersion: () => '3.0.0'}},
    'electron-log': {warn() {}, info() {}},
  });
  const settings = load('src/main/config/peer-settings.ts');
  const {setCurrentNetwork} = load('src/main/config/network-config.ts');
  const {BlockbookClient} = load('src/main/clients/blockbook-client.ts');
  const {UpdateService} = load('src/main/services/update-service/update-service.ts');
  const updater = new UpdateService({owner: 'org', repo: 'project', tagPrefix: 'test-v'});
  const file = path.join(path.dirname(NETWORK_SETTINGS_FILE), 'peer-settings.json');
  let requests = 0;
  const oldFetch = globalThis.fetch;
  globalThis.fetch = async () => { requests++; throw new Error('unexpected fetch'); };
  try {
    // Startup and early window focus run before the user can select a peer.
    updater.start();
    updater.notifyWindowFocus();
    await updater.checkForUpdates({force: true});
    await assert.rejects(BlockbookClient.estimateFee(1));
    assert.equal(requests, 0);

    settings.applyPeerPolicy();
    const signal = settings.externalSignal();
    assert.ok(signal);
    assert.equal(settings.getPeerSettings().defaultPeerPort, 44108);
    const savePeer = settings.preparePeerChange({address: '::1', port: 44108});
    assert.equal(settings.getCustomPeer(), null);
    savePeer();
    settings.applyPeerPolicy();
    assert.ok(signal.aborted);
    assert.deepEqual(settings.getCustomPeer(), {address: '::1', port: 44108});
    updater.notifyWindowFocus();
    await updater.checkForUpdates({force: true});
    await assert.rejects(BlockbookClient.estimateFee(1));
    assert.equal(requests, 0);
    setCurrentNetwork('testnet');
    assert.equal(settings.getPeerSettings().defaultPeerPort, 44112);
    settings.applyPeerPolicy();
    assert.equal(settings.getCustomPeer(), null);
    assert.ok(settings.externalSignal());
    for (const testnet of [
      {customPeerAddress: 'old.node', customPeerPort: 44112},
      {mode: 'exclusive'},
      {mode: 'other'},
      {mode: 'exclusive', customPeerAddress: 'ff02::1', customPeerPort: 44112},
    ]) {
      writeRaw(file, JSON.stringify({mainnet: {}, testnet}));
      settings.applyPeerPolicy();
      assert.equal(settings.externalSignal(), undefined);
      assert.throws(() => settings.getCustomPeer());
    }
    const reset = settings.preparePeerChange(null);
    reset();
    settings.applyPeerPolicy();
    assert.ok(settings.externalSignal());
    writeRaw(file, '{');
    assert.throws(() => settings.applyPeerPolicy());
    assert.equal(settings.externalSignal(), undefined);
  } finally {
    globalThis.fetch = oldFetch;
  }
});
