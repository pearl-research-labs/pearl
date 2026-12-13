import {RpcClient, RpcError} from '../rpc-client';
import type {RawTransaction} from './transaction-formatter';
import type {
  BalanceSnapshot,
  PaymentQuote,
  PaymentReview,
  SyncProgress,
  WalletSendResult,
} from '../../../types/app-bridge';

// Account zero remains stable if another account takes the name 'default'.
const PRIMARY_ACCOUNT = '';

// sendmany accepts PRL. Match btcutil.NewAmount's positive rounding,
// including the loss of precision when adding 0.5 to a large integer.
function exactInPRL(grains: number) {
  return Number.isSafeInteger(grains) && grains > 0 && Math.trunc((grains / 1e8) * 1e8 + 0.5) === grains;
}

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

  getAddressesByAccount(account: string = PRIMARY_ACCOUNT) {
    return this.rpc.call<string[]>('getaddressesbyaccount', [account]);
  }

  getNewAddress(account: string = PRIMARY_ACCOUNT) {
    return this.rpc.call<string>('getnewaddress', [account]);
  }

  getBalance(account: string = PRIMARY_ACCOUNT, minconf: number = 1) {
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

  async getBalanceSnapshot() {
    const snapshot = await this.rpc.call<BalanceSnapshot>('getbalancesnapshot', [PRIMARY_ACCOUNT, 0]);
    const {confirmed, verified_change, pending, immature, reserved, locked, available} = snapshot;
    const amounts = [confirmed, verified_change, pending, immature, reserved, locked, available];
    if (!amounts.every(Number.isSafeInteger) || !Number.isSafeInteger(confirmed + verified_change + pending)) {
      throw new Error('This balance exceeds the desktop wallet’s exact amount range.');
    }
    return snapshot;
  }

  async quotePayment(address: string, amount: number, rate: number, max: boolean) {
    if (!exactInPRL(rate)) throw new Error('The fee rate cannot be represented exactly.');
    const quote = await this.rpc.call<PaymentQuote>('getpaymentquote', [PRIMARY_ACCOUNT, address, amount, rate, 0, max]);
    if (!exactInPRL(quote.amount) || ![quote.fee, quote.change, quote.total_debit].every(Number.isSafeInteger)) {
      throw new Error('This payment exceeds the desktop wallet’s exact amount range.');
    }
    return quote;
  }

  async sendFromDefaultAccount({address, quote, rate, max}: PaymentReview): Promise<WalletSendResult> {
    if (!exactInPRL(quote.amount) || !exactInPRL(rate)) {
      return {ok: false, error: 'The amount or fee rate cannot be represented exactly.'};
    }
    try {
      const payment = await this.rpc.call<{txid: string; warning?: string}>('sendmany', [
        PRIMARY_ACCOUNT,
        {[address]: quote.amount / 1e8},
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

  async rebroadcastTransaction(txid: string, ancestors: string[] = []) {
    // Announcements are sequential. An already-known transaction can
    // leave a peer silent for five seconds before Oyster tries the next.
    try {
      const result = await this.rpc.call<{announced: string[]; warning?: string}>(
        'rebroadcasttransaction',
        [txid, ancestors],
        180_000
      );
      if (Array.isArray(result?.announced)) return result;
    } catch (err) {
      if (err instanceof RpcError) throw err;
    }
    return {
      announced: [],
      warning: 'Missing rebroadcast reply. Some or all transactions may already have been announced.',
    };
  }

  async validateAddress(address: string) {
    const validationResult = await this.rpc.call<{isvalid: boolean}>('validateaddress', [address]);
    return {isValid: validationResult.isvalid};
  }
}

export {WalletRpcMethods};
