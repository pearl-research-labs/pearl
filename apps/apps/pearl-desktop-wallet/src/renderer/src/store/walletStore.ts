import type {Transaction} from '../../../types/transaction';
import type {BalanceSnapshot, SyncPhase} from '../../../types/app-bridge';
import {create} from 'zustand';

interface WalletState {
  walletName: string;
  snapshot?: BalanceSnapshot;
  activitiesPreview: Transaction[];
  refresh?: symbol;
  syncWalletData: () => Promise<void>;
  clearWalletData: () => void;
}

export function derivePhase(status?: BalanceSnapshot['status']): SyncPhase {
  if (!status) return 'idle';
  if (status.synced) return 'synced';
  if (status.best_peer_height <= 0) return 'idle';
  if (status.header_height < status.best_peer_height) return 'headers';
  if (status.filter_header_height < status.header_height) return 'filters';
  return 'blocks';
}

export const useWalletStore = create<WalletState>()((set, get) => ({
  walletName: 'Pearl Wallet',
  snapshot: undefined,
  activitiesPreview: [],
  refresh: undefined,

  async syncWalletData() {
    if (get().refresh) return;
    // Clearing or switching wallets invalidates replies still in flight.
    const refresh = Symbol();
    set({refresh});
    try {
      const [stats, snapshot, activitiesPreview] = await Promise.all([
        window.appBridge.manager.getWalletsStats(),
        window.appBridge.wallet.getBalanceSnapshot(),
        window.appBridge.wallet.listRecentTransactions(3),
      ]);
      if (get().refresh !== refresh) return;
      set({walletName: stats.name || get().walletName, snapshot, activitiesPreview, refresh: undefined});
    } catch (err) {
      if (get().refresh !== refresh) return;
      set({snapshot: undefined, refresh: undefined});
      console.error('Failed to refresh wallet data', err);
    }
  },

  clearWalletData() {
    set(useWalletStore.getInitialState());
  },
}));
