import type {Transaction} from '../../../types/transaction';
import type {BalanceSnapshot, SyncPhase} from '../../../types/app-bridge';
import {create} from 'zustand';

interface WalletState {
  walletName: string;
  snapshot?: BalanceSnapshot;
  activitiesPreview?: Transaction[];
  refresh?: symbol;
  previewRefresh?: symbol;
  syncWalletData: (force?: boolean) => Promise<void>;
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
  activitiesPreview: undefined,
  refresh: undefined,
  previewRefresh: undefined,

  async syncWalletData(force = false) {
    // Payments and removals supersede any pre-action requests. A slow
    // activity lookup must not block balance or readiness updates.
    const refresh = Symbol();
    async function balances() {
      if (get().refresh && !force) return;
      set(force ? {refresh, snapshot: undefined} : {refresh});
      try {
        const snapshot = await window.appBridge.wallet.getBalanceSnapshot();
        if (get().refresh === refresh) set({snapshot, refresh: undefined});
      } catch (err) {
        if (get().refresh !== refresh) return;
        set({snapshot: undefined, refresh: undefined});
        console.error('Failed to refresh balances', err);
      }
    }
    async function preview() {
      if (get().previewRefresh && !force) return;
      set({previewRefresh: refresh});
      try {
        const [stats, activitiesPreview] = await Promise.all([
          window.appBridge.manager.getWalletsStats(),
          window.appBridge.wallet.listRecentTransactions(3),
        ]);
        if (get().previewRefresh !== refresh) return;
        set({walletName: stats.name || get().walletName, activitiesPreview, previewRefresh: undefined});
      } catch (err) {
        if (get().previewRefresh !== refresh) return;
        set({activitiesPreview: undefined, previewRefresh: undefined});
        console.error('Failed to refresh activity', err);
      }
    }
    await Promise.all([balances(), preview()]);
  },

  clearWalletData() {
    set(useWalletStore.getInitialState());
  },
}));
