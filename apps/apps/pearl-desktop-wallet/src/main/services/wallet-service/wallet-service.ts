import { RpcClient, RpcConfig } from '../rpc-client.ts';
import { activityRows, sortNewestFirst } from './transaction-formatter.ts';
import { WalletRpcMethods } from './wallet-rpc-methods.ts';
import { WalletApi } from '../../../types/app-bridge.ts';
import { Transaction } from '../../../types/transaction.ts';

const RECENT_PAGE_SIZE = 20;

class WalletService extends WalletRpcMethods implements WalletApi {
  constructor(config: RpcConfig) {
    super(
      new RpcClient({
        rpcHost: config.rpcHost,
        rpcPort: config.rpcPort,
        rpcUser: config.rpcUser,
        rpcPassword: config.rpcPassword,
      })
    );
  }

  async listAllTransactions() {
    return sortNewestFirst(activityRows(await this.allTransactionRows()));
  }

  async listTransactions(count: number = 10, from: number = 0) {
    // Activity pages by displayed rows. Oyster pages by transaction,
    // which can contribute several rows.
    const allTransactions = await this.listAllTransactions();
    return allTransactions.slice(from, from + count);
  }

  // The dashboard polls recent activity. Read past unordered pending
  // transactions and any pages containing only immature rewards.
  async listRecentTransactions(count: number) {
    const shown: Transaction[] = [];
    let shownMined = 0;
    for (let from = 0; shownMined < count; from += RECENT_PAGE_SIZE) {
      const page = await this.transactionRows(RECENT_PAGE_SIZE, from);
      if (page.length === 0) break;
      const rows = activityRows(page);
      shown.push(...rows);
      shownMined += rows.filter(tx => tx.blockhash).length;
    }
    return sortNewestFirst(shown).slice(0, count);
  }
}

export { WalletService };
