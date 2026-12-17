import {RpcClient, RpcError} from '../rpc-client';
import type {RawTransaction} from './transaction-formatter';
import type {
  BalanceSnapshot,
  PaymentDependencies,
  PaymentInput,
  PaymentQuote,
  PaymentReview,
  WalletSendResult,
} from '../../../types/app-bridge';

// getbalance reads every account with '*'. The balance snapshot, quotes and payments always cover the whole wallet;
// a payment prefers the coins of one account.
const WHOLE_WALLET = '*';
// New addresses come from account zero, which stays stable if another account takes the name 'default'.
const RECEIVE_ACCOUNT = '';

function positiveGrains(value: number) {
  return Number.isSafeInteger(value) && value > 0;
}

// An older Oyster quotes without inputs and could not match a review that repeats them.
function validInputs(inputs: unknown): inputs is PaymentInput[] {
  return (
    Array.isArray(inputs) &&
    inputs.length > 0 &&
    inputs.every(
      input =>
        typeof input?.txid === 'string' &&
        /^[0-9a-f]{64}$/i.test(input.txid) &&
        Number.isSafeInteger(input.vout) &&
        input.vout >= 0
    )
  );
}

class WalletRpcMethods {
  constructor(private readonly rpc: RpcClient) {}

  getNewAddress(account: string = RECEIVE_ACCOUNT) {
    return this.rpc.call<string>('getnewaddress', [account]);
  }

  getBalance(account: string = WHOLE_WALLET, minconf: number = 1) {
    return this.rpc.call<number>('getbalance', [account, minconf]);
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
    const snapshot = await this.rpc.call<BalanceSnapshot>('getbalancesnapshot', [0]);
    const {confirmed, verified_change, pending, immature, reserved, locked, available} = snapshot;
    const amounts = [confirmed, verified_change, pending, immature, reserved, locked, available];
    if (!amounts.every(Number.isSafeInteger) || !Number.isSafeInteger(confirmed + verified_change + pending)) {
      throw new Error('This balance exceeds the desktop wallet’s exact amount range.');
    }
    return snapshot;
  }

  async quotePayment(address: string, amount: number, rate: number, max: boolean) {
    if (!positiveGrains(rate)) throw new Error('The fee rate cannot be represented exactly.');
    if (max ? amount !== 0 : !positiveGrains(amount)) throw new Error('Invalid payment amount.');
    const quote = await this.rpc.call<PaymentQuote>('getpaymentquote', [address, amount, rate, 0, max]);
    if (!positiveGrains(quote.amount) || ![quote.fee, quote.change, quote.total_debit].every(Number.isSafeInteger)) {
      throw new Error('This payment exceeds the desktop wallet’s exact amount range.');
    }
    if (!max && quote.amount !== amount) throw new Error('Wallet returned an unexpected payment amount.');
    if (!validInputs(quote.inputs)) {
      throw new Error('This Oyster version does not list the inputs of a quote. Update Oyster before sending.');
    }
    return quote;
  }

  async sendPayment({address, quote, rate, max}: PaymentReview): Promise<WalletSendResult> {
    if (!positiveGrains(quote.amount) || !positiveGrains(rate) || !positiveGrains(quote.fee)) {
      return {ok: false, error: 'The amount or fee rate cannot be represented exactly.'};
    }
    try {
      const payment = await this.rpc.call<{txid: string; warning?: string}>('sendpayment', [
        address,
        quote.amount,
        rate,
        0,
        {fee_limit: quote.fee, max, ancestors: quote.ancestors, inputs: quote.inputs},
      ]);
      if (typeof payment?.txid !== 'string' || !payment.txid)
        throw new Error('Missing payment ID in the wallet reply.');
      return {ok: true, ...payment};
    } catch (err) {
      // Oyster returns a txid and any relay warning after recording.
      // Only a structured RPC rejection confirms that the send failed.
      if (!(err instanceof RpcError)) throw err;
      if (err.code === -13) {
        return {ok: false, locked: true, error: 'The wallet locked before sending. Unlock it to review this payment again.'};
      }
      const error =
        err.code === -9 ? err.message + '. Nothing was signed or broadcast. Your funds are untouched.' : err.message;
      return {ok: false, error};
    }
  }

  paymentDependencies(txid: string) {
    return this.rpc.call<PaymentDependencies>('gettransaction', [txid, false, true]);
  }

  async removeTransaction(txid: string, descendants: string[]) {
    try {
      const reply = await this.rpc.call<{removed: string[]}>('removetransaction', [txid, descendants]);
      if (Array.isArray(reply?.removed) && reply.removed.includes(txid)) return reply.removed;
    } catch (err) {
      if (err instanceof RpcError) throw err;
    }

    // A lost reply may follow a committed removal. Read history once and
    // report what we can verify without repeating the removal.
    let current;
    try {
      current = await this.paymentDependencies(txid);
    } catch (err) {
      if (err instanceof RpcError && err.code === -5) {
        throw new Error('The payment is absent locally but may still confirm on the network.');
      }
    }
    if (current?.txid !== txid || !Number.isSafeInteger(current.confirmations)) {
      throw new Error('Removal outcome unknown. Check Activity before reusing the funds.');
    }
    if (current.confirmations > 0) throw new Error('The payment has confirmed.');
    if (current.blockhash) throw new Error('The wallet lists a block for this payment. Wait for synchronization.');
    throw new Error('The payment is still pending in this wallet.');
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
