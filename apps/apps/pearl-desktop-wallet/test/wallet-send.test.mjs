import assert from 'node:assert/strict';
import {test} from 'node:test';

import {loadSource} from './load-source.mjs';

function walletBridge(reply) {
  const handlers = new Map();
  const requests = [];
  const timeouts = [];
  let bridge;
  const load = loadSource({
    axios: {
      post: async (_url, request, config) => {
        timeouts.push(config.timeout);
        requests.push(request);
        const response = typeof reply === 'function' ? reply(request) : reply;
        if (response instanceof Error) throw response;
        return {data: response};
      },
      isAxiosError: () => false,
    },
    electron: {
      ipcMain: {handle: (channel, handler) => handlers.set(channel, handler)},
      ipcRenderer: {
        invoke: async (channel, ...args) => {
          try {
            return structuredClone(await handlers.get(channel)({}, ...structuredClone(args)));
          } catch (error) {
            // Electron drops custom properties on errors thrown by an IPC handler.
            throw new Error(error.message);
          }
        },
      },
      contextBridge: {
        exposeInMainWorld: (_name, value) => {
          bridge = value;
        },
      },
    },
    '../clients/blockbook-client': {BlockbookClient: {}},
  });
  const {RpcClient} = load('src/main/services/rpc-client.ts');
  const {WalletRpcMethods} = load('src/main/services/wallet-service/wallet-rpc-methods.ts');
  const {registerWalletIpc} = load('src/main/ipc/register-wallet-ipc.ts');
  const rpc = new RpcClient({rpcHost: 'http://127.0.0.1', rpcPort: 0, rpcUser: 'test', rpcPassword: 'test'});
  registerWalletIpc({ensureWalletService: () => new WalletRpcMethods(rpc)});
  load('src/preload/index.ts');
  return {bridge, requests, timeouts};
}

const review = {
  address: 'recipient',
  rate: 1000,
  max: true,
  quote: {
    amount: 298221,
    fee: 1779,
    ancestors: ['ab'.repeat(32)],
    inputs: [
      {txid: 'cd'.repeat(32), vout: 1},
      {txid: 'ab'.repeat(32), vout: 0},
    ],
  },
};

test('lost or incomplete replies leave the payment uncertain without a retry', async () => {
  for (const reply of [new Error('connection lost'), {result: {}}, {error: {message: 'invalid reply'}}]) {
    const {bridge, requests} = walletBridge(reply);
    await assert.rejects(bridge.wallet.sendPayment(review));
    assert.equal(requests.length, 1);
  }
});

test('wallet rejections allow editing, including insufficient funds and offline preflight', async () => {
  for (const code of [-32603, -6, -8, -9, -13]) {
    const message = code === -9 ? 'no connected peers' : 'payment rejected';
    const {bridge, requests} = walletBridge({error: {code, message}});
    const result = await bridge.wallet.sendPayment(review);
    assert.equal(result.ok, false);
    if (code === -9) assert.match(result.error, /Nothing was signed or broadcast. Your funds are untouched/);
    else if (code === -13) {
      assert.equal(result.locked, true);
      assert.match(result.error, /review this payment again/);
    } else assert.equal(result.error, message);
    assert.equal(requests.length, 1);
  }
});

test('review preserves exact grains, approved ancestors and quoted inputs through IPC', async () => {
  const txid = 'aa'.repeat(32);
  const {bridge, requests} = walletBridge({result: {txid, warning: 'Pending'}, error: null});
  assert.deepEqual(await bridge.wallet.sendPayment(review), {ok: true, txid, warning: 'Pending'});
  assert.equal(requests[0].method, 'sendpayment');
  assert.deepEqual(requests[0].params, [
    'recipient',
    298221,
    1000,
    0,
    {fee_limit: 1779, max: true, ancestors: review.quote.ancestors, inputs: review.quote.inputs},
  ]);
});

test('a quote without valid inputs is refused before review', async () => {
  const quote = {...review.quote, change: 0, total_debit: 300000};
  const txid = 'cd'.repeat(32);
  for (const inputs of [
    undefined,
    null,
    [],
    {txid, vout: 0},
    [{txid: txid.slice(1), vout: 0}],
    [{txid: 'zz'.repeat(32), vout: 0}],
    [{txid, vout: -1}],
    [{txid, vout: 0.5}],
    [{txid, vout: '0'}],
    [{txid, vout: 2 ** 53}],
    [null],
  ]) {
    const {bridge, requests} = walletBridge({result: {...quote, inputs}, error: null});
    await assert.rejects(bridge.wallet.quotePayment('recipient', 0, 1000, true), /does not list the inputs/);
    assert.equal(requests.length, 1);
  }
  const {bridge} = walletBridge({result: quote, error: null});
  assert.deepEqual((await bridge.wallet.quotePayment('recipient', 0, 1000, true)).inputs, quote.inputs);
});

test('send large safe integer amounts without a PRL round trip', async () => {
  const {bridge, requests} = walletBridge({result: {txid: 'aa'.repeat(32)}});
  const amount = 2 ** 52 + 1;
  const result = await bridge.wallet.sendPayment({...review, quote: {...review.quote, amount}});
  assert.equal(result.ok, true);
  assert.equal(requests[0].params[1], amount);
});

test('reject inexact rates and amounts before submitting the reviewed payment', async () => {
  const {bridge, requests} = walletBridge(null);
  for (const value of [1.5, Number.MAX_SAFE_INTEGER + 1]) {
    await assert.rejects(bridge.wallet.quotePayment('recipient', 0, value, true), /fee rate/);
    const badRate = await bridge.wallet.sendPayment({...review, rate: value});
    const badAmount = await bridge.wallet.sendPayment({...review, quote: {...review.quote, amount: value}});
    assert.equal(badRate.ok, false);
    assert.equal(badAmount.ok, false);
  }
  assert.equal(requests.length, 0);
});

test('Max requests a read-only wallet quote at zero depth', async () => {
  const {bridge, requests} = walletBridge({result: {...review.quote, change: 0, total_debit: 300000}, error: null});
  await bridge.wallet.quotePayment('recipient', 0, 1000, true);
  assert.equal(requests[0].method, 'getpaymentquote');
  assert.deepEqual(requests[0].params, ['recipient', 0, 1000, 0, true]);
});

test('balance and payments take no account while new addresses come from account zero', async () => {
  const base = {confirmed: 0, verified_change: 0, pending: 0, immature: 0, reserved: 0, locked: 0, available: 0};
  const replies = {
    getbalancesnapshot: base,
    getpaymentquote: {...review.quote, change: 0, total_debit: 300000},
    sendpayment: {txid: 'aa'.repeat(32)},
    getnewaddress: 'address',
  };
  const {bridge, requests} = walletBridge(req => ({result: replies[req.method]}));
  await bridge.wallet.getBalanceSnapshot();
  await bridge.wallet.quotePayment('recipient', 298221, 1000, false);
  await bridge.wallet.sendPayment(review);
  await bridge.wallet.getNewAddress();
  assert.deepEqual(
    requests.map(r => [r.method, r.params.slice(0, 2)]),
    [
      ['getbalancesnapshot', [0]],
      ['getpaymentquote', ['recipient', 298221]],
      ['sendpayment', ['recipient', 298221]],
      ['getnewaddress', ['']],
    ]
  );
});

test('a wallet error on the quote reaches the send form', async () => {
  const {bridge} = walletBridge({error: {code: -4, message: "account name '*' not found"}});
  await assert.rejects(bridge.wallet.quotePayment('recipient', 0, 1000, true), /account name '\*' not found/);
});

test('desktop converts exact decimals without rounding a grain', () => {
  const {parseGrains, formatGrains} = loadSource()('src/renderer/src/lib/send-result.ts');
  assert.equal(parseGrains('0.00000001'), 1);
  assert.equal(parseGrains('0.00001'), 1000);
  assert.equal(formatGrains(298221), '0.00298221 PRL');
  for (const value of ['0', '0.000000001', '1e3', '1.2.3', '-1', '999999999']) assert.throws(() => parseGrains(value));
});

test('manual relay allows a full chain and a lost reply stays uncertain', async () => {
  const {bridge, requests, timeouts} = walletBridge(new Error('timeout'));
  const parents = Array.from({length: 24}, (_, i) => String(i).padStart(64, '0'));
  const result = await bridge.wallet.rebroadcastTransaction('ab'.repeat(32), parents);
  assert.equal(requests.length, 1);
  assert.ok(timeouts[0] > 25 * 5000);
  assert.match(result.warning, /may already have been announced/);
});

test('rebroadcast failure stays generic even when its message contains not relayed', async () => {
  const {bridge} = walletBridge({error: {code: -32603, message: 'not relayed'}});
  await assert.rejects(bridge.wallet.rebroadcastTransaction('ab'.repeat(32)), error => {
    assert.equal(error.message, 'not relayed');
    assert.equal(error.code, undefined);
    return true;
  });
});

test('activity keeps zero-fee sends and excludes immature mining rewards', () => {
  const {activityRows} = loadSource()('src/main/services/wallet-service/transaction-formatter.ts');
  const rows = activityRows([
    {category: 'send', txid: 'payment', amount_grains: -100000000, fee_grains: 0, time: 1},
    {category: 'send', txid: 'internal', amount_grains: 0, fee_grains: -100, time: 2},
    {category: 'immature', txid: 'reward', amount_grains: 200000000, time: 2},
  ]);
  assert.deepEqual(
    rows.map(row => [row.txid, row.type, row.amountGrains]),
    [['payment', 'sent', 100000000], ['internal', 'internal', 0]]
  );
});

test('a balance or total outside the exact range is unavailable', async () => {
  const base = {confirmed: 0, verified_change: 0, pending: 0, immature: 0, reserved: 0, locked: 0, available: 0};
  for (const extra of [{reserved: 2 ** 53}, {confirmed: Number.MAX_SAFE_INTEGER, pending: 1}]) {
    const {bridge} = walletBridge({result: {...base, ...extra}});
    await assert.rejects(bridge.wallet.getBalanceSnapshot(), /exact amount range/);
  }
});

test('history displays the exact large payment reviewed before sending', () => {
  const load = loadSource();
  const {activityRows} = load('src/main/services/wallet-service/transaction-formatter.ts');
  const {formatGrains} = load('src/renderer/src/lib/send-result.ts');
  const [payment] = activityRows([
    {category: 'send', amount: -70100000.00000004, amount_grains: -7010000000000005, fee_grains: -111},
  ]);
  assert.equal(formatGrains(payment.amountGrains), '70100000.00000005 PRL');
  assert.equal(formatGrains(payment.feeGrains), '0.00000111 PRL');
  assert.equal(formatGrains(Number.MAX_SAFE_INTEGER + 1), 'Unavailable');
});

test('older Oyster history preserves unique amounts and flags ambiguous grain values', () => {
  const {activityRows} = loadSource()('src/main/services/wallet-service/transaction-formatter.ts');
  const [payment, large] = activityRows([
    {category: 'send', amount: -1.00000001, fee: -0.00000111},
    {category: 'receive', amount: 70100000.00000004},
  ]);
  assert.equal(payment.amountGrains, 100000001);
  assert.equal(payment.feeGrains, 111);
  assert.equal(large.amountGrains, undefined);
});

test('a lost removal reply triggers one read and no second removal', async () => {
  const id = 'ab'.repeat(32);
  for (const [history, status] of [
    [{error: {code: -5, message: 'missing'}}, /absent locally/],
    [{result: {txid: id, confirmations: 0}}, /still pending/],
    [{result: {txid: id, confirmations: 1}}, /has confirmed/],
    [{result: {txid: id, confirmations: 0, blockhash: 'cd'.repeat(32)}}, /Wait for synchronization/],
    [{result: {txid: 'other', confirmations: 0}}, /outcome unknown/],
    [new Error('offline'), /outcome unknown/],
  ]) {
    const {bridge, requests} = walletBridge(req =>
      req.method === 'gettransaction' ? history : new Error('lost reply')
    );
    await assert.rejects(bridge.wallet.removeTransaction(id, []), status);
    assert.deepEqual(requests.map(r => r.method), ['removetransaction', 'gettransaction']);
  }
});
