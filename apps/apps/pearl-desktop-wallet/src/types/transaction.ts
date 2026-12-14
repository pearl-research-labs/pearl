export interface Transaction {
  txid: string;
  type: 'received' | 'sent' | 'internal';
  amountGrains?: number;
  feeGrains?: number;
  confirmations: number;
  time: number;
  address: string;
  account: string;
  blockhash: string;
  trusted: boolean;
  generated: boolean;
}
