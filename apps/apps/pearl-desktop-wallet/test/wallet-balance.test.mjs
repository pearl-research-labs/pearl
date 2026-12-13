import assert from 'node:assert/strict';
import {test} from 'node:test';
import {loadSource} from './load-source.mjs';

test('a failed refresh clears balances and a late reply cannot replace the next wallet', async t => {
  const load = loadSource();
  const {useWalletStore: store} = load('src/renderer/src/store/walletStore.ts');
  const {formatGrains} = load('src/renderer/src/lib/send-result.ts');
  const {syncWalletData, clearWalletData} = store.getState();
  let reply = {available: 1000, confirmed: 1000};
  globalThis.window = {
    appBridge: {
      manager: {getWalletsStats: () => ({name: 'wallet'})},
      wallet: {getBalanceSnapshot: () => reply, listRecentTransactions: () => []},
    },
  };
  t.after(() => {
    delete globalThis.window;
  });
  t.mock.method(console, 'error', () => {});
  await syncWalletData();
  assert.equal(store.getState().snapshot.available, 1000);
  reply = Promise.reject(new Error('disconnected'));
  await syncWalletData();
  assert.equal(store.getState().snapshot, undefined);
  assert.equal(formatGrains(store.getState().snapshot?.available), 'Unavailable');

  const late = Promise.withResolvers();
  reply = late.promise;
  const oldRefresh = syncWalletData();
  clearWalletData();
  reply = {available: 0, confirmed: 0};
  await syncWalletData();
  late.resolve({available: 1234});
  await oldRefresh;
  assert.equal(formatGrains(store.getState().snapshot.available), '0 PRL');
});
