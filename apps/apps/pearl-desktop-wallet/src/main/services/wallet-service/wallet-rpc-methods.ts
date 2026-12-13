import {RpcClient, RpcError} from '../rpc-client';
import type {RawTransaction} from './transaction-formatter';
import type {
  BalanceSnapshot,
  PaymentQuote,
  PaymentReview,
  SyncProgress,
  WalletSendResult,
} from '../../../types/app-bridge';

class WalletRpcMethods {
  constructor(private readonly rpc: RpcClient) {}

  getInfo() {
    return this.rpc.call<any>('getinfo', []);
  }

  getSyncProgress(): Promise<SyncProgress> {
    return this.rpc
      .call<{
        header_height: number;
        filter_header_height: number;
        block_height: number;
        best_peer_height: number;
        synced: boolean;
      }>('getsyncprogress', [])
      .then(r => ({
        headerHeight: r.header_height,
        filterHeaderHeight: r.filter_header_height,
        blockHeight: r.block_height,
        bestPeerHeight: r.best_peer_height,
        synced: r.synced,
      }));
  }

  chainSynced() {
    return this.rpc.call<boolean>('chainsynced', []);
  }

  getAddressesByAccount(account: string = 'default') {
    return this.rpc.call<string[]>('getaddressesbyaccount', [account]);
  }

  getNewAddress(account: string = 'default') {
    return this.rpc.call<string>('getnewaddress', [account]);
  }

  getBalance(account: string = 'default', minconf: number = 1) {
    return this.rpc.call<number>('getbalance', [account, minconf]);
  }

  getReceivedByAddress(address: string) {
    return this.rpc.call<number>('getreceivedbyaddress', [address]);
  }

  protected allTransactionRows() {
    return this.rpc.call<RawTransaction[]>('listalltransactions', []);
  }

  protected transactionRows(count: number, from: number) {
    // Passing account gives an error: Transactions are not yet grouped by account
    return this.rpc.call<RawTransaction[]>('listtransactions', [undefined, count, from]);
  }

  unlockWallet(passphrase: string, timeout: number = 3600) {
    return this.rpc.call<void>('walletpassphrase', [passphrase, timeout]);
  }

  lockWallet(timeoutMs?: number) {
    return this.rpc.call<void>('walletlock', [], timeoutMs);
  }

  stopDaemon(timeoutMs: number) {
    return this.rpc.call<string>('stop', [], timeoutMs);
  }

  changeWalletPassphrase(oldPassphrase: string, newPassphrase: string) {
    return this.rpc.call<void>('walletpassphrasechange', [oldPassphrase, newPassphrase]);
  }

  getBalanceSnapshot() {
    return this.rpc.call<BalanceSnapshot>('getbalancesnapshot', ['default', 0]);
  }

  async quotePayment(address: string, amount: number, rate: number, max: boolean) {
    const quote = await this.rpc.call<PaymentQuote>('getpaymentquote', ['default', address, amount, rate, 0, max]);
    if (![quote.amount, quote.fee, quote.change, quote.total_debit].every(Number.isSafeInteger)) {
      throw new Error('This payment exceeds the desktop wallet’s exact amount range.');
    }
    return quote;
  }

  async sendFromDefaultAccount({address, quote, rate, max}: PaymentReview): Promise<WalletSendResult> {
    const outputs = {[address]: quote.amount / 1e8};
    if (!Number.isSafeInteger(quote.amount) || Math.round(outputs[address] * 1e8) !== quote.amount) {
      return {ok: false, error: 'The payment amount cannot be represented exactly.'};
    }
    try {
      const payment = await this.rpc.call<{txid: string; warning?: string}>('sendmany', [
        'default',
        outputs,
        rate / 1e8,
        0,
        '',
        {fee_limit: quote.fee, max, ancestors: quote.ancestors},
      ]);
      if (typeof payment?.txid !== 'string' || !payment.txid)
        throw new Error('Missing payment ID in the wallet reply.');
      return {ok: true, ...payment};
    } catch (err) {
      // Oyster returns a txid and any relay warning after recording.
      // Only a structured RPC rejection confirms that the send failed.
      if (!(err instanceof RpcError)) throw err;
      const error =
        err.code === -9 ? err.message + '. Nothing was signed or broadcast. Your funds are untouched.' : err.message;
      return {ok: false, error};
    }
  }

  paymentDependencies(txid: string) {
    return this.rpc.call<{ancestors?: string[]; descendants?: string[]; confirmations: number}>('gettransaction', [
      txid,
      false,
      true,
    ]);
  }

  removeTransaction(txid: string, descendants: string[]) {
    return this.rpc.call<{removed: string[]}>('removetransaction', [txid, descendants]).then(r => r.removed);
  }

  rebroadcastTransaction(txid: string, ancestors: string[]) {
    return this.rpc.call<{announced: string[]; warning?: string}>('rebroadcasttransaction', [txid, ancestors]);
  }

  async validateAddress(address: string) {
    const validationResult = await this.rpc.call<{isvalid: boolean}>('validateaddress', [address]);
    return {isValid: validationResult.isvalid};
  }
}

export {WalletRpcMethods};
