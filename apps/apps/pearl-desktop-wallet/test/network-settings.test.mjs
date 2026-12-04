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

test('malformed JSON falls back to mainnet and logs', () => {
  for (const data of ['{"network": "testnet"', '', 'null', '"testnet"', '[]']) {
    const file = tempFile();
    writeRaw(file, data);
    errors.length = 0;
    assert.equal(loadSavedNetwork(file), 'mainnet', `data ${JSON.stringify(data)}`);
    assert.equal(errors.length, 1, `data ${JSON.stringify(data)}`);
  }
});

test('unknown value falls back to mainnet', () => {
  for (const network of ['testnet2', 'Testnet', 'regtest', '', 1, null, ['testnet'], {}]) {
    const file = tempFile();
    writeRaw(file, JSON.stringify({network}));
    assert.equal(loadSavedNetwork(file), 'mainnet', `network ${JSON.stringify(network)}`);
  }
});

test('unreadable file falls back to mainnet', () => {
  const file = tempFile();
  fs.mkdirSync(file, {recursive: true}); // A directory where the file should be: read fails with EISDIR.
  errors.length = 0;
  assert.equal(loadSavedNetwork(file), 'mainnet');
  assert.equal(errors.length, 1);
});

test('save then load round-trips, creates the directory, and leaves no temp file', () => {
  const file = tempFile();
  saveSelectedNetwork('testnet', file);
  assert.equal(loadSavedNetwork(file), 'testnet');
  assert.equal(fs.statSync(file).mode & 0o777, 0o600);
  assert.deepEqual(fs.readdirSync(path.dirname(file)), ['network-settings.json']);

  saveSelectedNetwork('mainnet', file);
  assert.equal(loadSavedNetwork(file), 'mainnet');
});

test('save with default path writes under the temp HOME', () => {
  saveSelectedNetwork('testnet');
  assert.equal(loadSavedNetwork(), 'testnet');
  assert.ok(fs.existsSync(path.join(home, '.pearl-wallet', 'settings', 'network-settings.json')));
});

test('failed save logs and does not throw', () => {
  const parent = path.join(fs.mkdtempSync(path.join(home, 'case-')), 'not-a-dir');
  fs.writeFileSync(parent, '');
  errors.length = 0;
  assert.doesNotThrow(() => saveSelectedNetwork('testnet', path.join(parent, 'network-settings.json')));
  assert.equal(errors.length, 1);
});
