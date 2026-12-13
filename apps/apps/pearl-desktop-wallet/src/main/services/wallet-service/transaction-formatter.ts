import {Transaction} from '../../../types/transaction';

export type RawTransaction = {
  txid: string;
  category: string;
  amount: number;
  fee?: number;
  confirmations?: number;
  time: number;
  address?: string;
  account?: string;
  blockhash?: string;
  trusted?: boolean;
  generated?: boolean;
};

function formatTransaction(tx: RawTransaction): Transaction {
  const isReceived = tx.category === 'receive' || tx.category === 'generate';

  return {
    txid: tx.txid,
    type: isReceived ? 'received' : tx.amount === 0 && !tx.address ? 'internal' : 'sent',
    amount: Math.abs(tx.amount),
    fee: tx.fee ? Math.abs(tx.fee) : 0,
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
