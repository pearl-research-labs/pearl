import {Transaction} from '../../../types/transaction';

export type RawTransaction = {
  txid: string;
  category: string;
  amount?: number;
  fee?: number;
  amount_grains?: number;
  fee_grains?: number;
  confirmations?: number;
  time: number;
  address?: string;
  account?: string;
  blockhash?: string;
  trusted?: boolean;
  generated?: boolean;
};

// Older Oyster replies contain only PRL. Use the legacy value only if
// exactly one integer grain amount maps to it.
function historyGrains(grains?: number, prl = 0): number | undefined {
  if (grains !== undefined) return Number.isSafeInteger(grains) ? Math.abs(grains) : undefined;
  const value = Math.abs(prl);
  const candidate = Math.round(value * 1e8);
  if (!Number.isSafeInteger(candidate) || candidate / 1e8 !== value) return undefined;
  if ((candidate - 1) / 1e8 === value || (candidate + 1) / 1e8 === value) return undefined;
  return candidate;
}

function formatTransaction(tx: RawTransaction): Transaction {
  const amount = historyGrains(tx.amount_grains, tx.amount);
  const isReceived = tx.category === 'receive' || tx.category === 'generate';

  return {
    txid: tx.txid,
    type: isReceived ? 'received' : amount === 0 && !tx.address ? 'internal' : 'sent',
    amountGrains: amount,
    feeGrains: historyGrains(tx.fee_grains, tx.fee),
    confirmations: tx.confirmations || 0,
    time: tx.time * 1000,
    address: tx.address || '',
    account: tx.account || '',
    blockhash: tx.blockhash || '',
    trusted: tx.trusted || false,
    generated: tx.generated || false,
  };
}

export function sortNewestFirst(transactions: Transaction[]): Transaction[] {
  return transactions.sort((a: Transaction, b: Transaction) => b.time - a.time);
}

// Oyster omits change. Fee is zero for both free payments and transactions
// with unknown input values. Only the category identifies a payment.
export function activityRows(transactions: RawTransaction[]): Transaction[] {
  return transactions
    .filter(tx => tx.category === 'send' || tx.category === 'receive' || tx.category === 'generate')
    .map(formatTransaction);
}
