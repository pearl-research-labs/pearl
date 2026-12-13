import {ipcMain} from 'electron';
import {ManagerService} from '../services/manager-service';
import {BlockbookClient} from '../clients/blockbook-client';
import {RpcError} from '../services/rpc-client';
import type {PaymentReview, WalletSendResult} from '../../types/app-bridge';

function registerWalletIpc(ms: ManagerService) {
  ipcMain.handle('wallet-unlock', (_event, passphrase: string, timeout: number = 60) =>
    ms.ensureWalletService().unlockWallet(passphrase, timeout)
  );
  ipcMain.handle('wallet-lock', _event => ms.lockWallet());
  ipcMain.handle('wallet-force-lock', _event => ms.forceLockWallet());
  ipcMain.handle('wallet-change-password', (_event, currentPassword: string, newPassword: string) =>
    ms.ensureWalletService().changeWalletPassphrase(currentPassword, newPassword)
  );
  ipcMain.handle('wallet-quote-payment', (_event, address: string, amount: number, rate: number, max: boolean) =>
    ms.ensureWalletService().quotePayment(address, amount, rate, max)
  );
  ipcMain.handle('wallet-balance-snapshot', () => ms.ensureWalletService().getBalanceSnapshot());
  ipcMain.handle('wallet-payment-dependencies', (_event, txid: string) =>
    ms.ensureWalletService().paymentDependencies(txid)
  );
  ipcMain.handle(
    'wallet-send-from-default-account',
    async (_event, review: PaymentReview): Promise<WalletSendResult> => {
      try {
        const payment = await ms.ensureWalletService().sendFromDefaultAccount(review);
        return {ok: true, ...payment};
      } catch (error) {
        // Electron serializes thrown errors as message text, so send the RPC code as plain data.
        return {
          ok: false,
          error: {
            code: error instanceof RpcError ? error.code : undefined,
            message: error instanceof Error ? error.message : 'Failed to send transaction',
          },
        };
      }
    }
  );
  ipcMain.handle('wallet-remove-transaction', (_event, txid: string, expected: string[]) =>
    ms.ensureWalletService().removeTransaction(txid, expected)
  );
  ipcMain.handle('wallet-rebroadcast-transaction', (_event, txid: string, expected: string[]) =>
    ms.ensureWalletService().rebroadcastTransaction(txid, expected)
  );
  ipcMain.handle('wallet-list-all-transactions', _event => ms.ensureWalletService().listAllTransactions());
  ipcMain.handle('wallet-list-transactions', (_event, count: number = 10, from: number = 0) =>
    ms.ensureWalletService().listTransactions(count, from)
  );
  ipcMain.handle('wallet-list-recent-transactions', (_event, count: number) =>
    ms.ensureWalletService().listRecentTransactions(count)
  );
  ipcMain.handle('wallet-get-balance', (_event, account: string, minconf: number = 1) =>
    ms.ensureWalletService().getBalance(account, minconf)
  );
  ipcMain.handle('wallet-validate-address', (_event, address: string) =>
    ms.ensureWalletService().validateAddress(address)
  );
  ipcMain.handle('wallet-get-new-address', _event => ms.ensureWalletService().getNewAddress());
  ipcMain.handle('wallet-estimate-fee', (_event, numBlocks: number) => BlockbookClient.estimateFee(numBlocks));
}

export {registerWalletIpc};
