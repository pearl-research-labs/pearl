import {Transaction} from '../../../types/transaction';
import type {BalanceSnapshot, SyncPhase, SyncProgress} from '../../../types/app-bridge';
import {create} from 'zustand';

interface WalletState {
  walletName: string;
  balance?: number;
  availableBalance?: number;
  unconfirmedBalance?: number;
  activitiesPreview: Transaction[];
  isSyncing: boolean;
  headerHeight: number;
  filterHeaderHeight: number;
  blockHeight: number;
  bestPeerHeight: number;
  syncPhase: SyncPhase;
  isBlockchainSynced: boolean;
  syncWalletData: () => Promise<void>;
  snapshot?: BalanceSnapshot;
  clearWalletData: () => void;
  validateAddress: (address: string) => Promise<{isValid: boolean}>;
}

// Derive the current phase from a raw progress response. The ordering mirrors how the
// node's SPV sync actually advances: headers first, then filter headers, then full blocks
// during birthday recovery. We trust the node's authoritative `synced` flag for the
// terminal state rather than re-deriving it from heights (headers can briefly equal the
// peer tip while block recovery is still outstanding).
export function derivePhase(p: SyncProgress): SyncPhase {
  if (p.synced) return 'synced';
  if (p.bestPeerHeight <= 0) return 'idle';
  if (p.headerHeight < p.bestPeerHeight) return 'headers';
  if (p.filterHeaderHeight < p.headerHeight) return 'filters';
  return 'blocks';
}

export const useWalletStore = create<WalletState>()((set, get) => ({
  isSyncing: false,
  snapshot: undefined,
  walletName: 'Pearl Wallet',
  balance: undefined,
  availableBalance: undefined,
  unconfirmedBalance: undefined,
  activitiesPreview: [],
  headerHeight: 0,
  filterHeaderHeight: 0,
  blockHeight: 0,
  bestPeerHeight: 0,
  syncPhase: 'idle',
  isBlockchainSynced: false,

  async syncWalletData() {
    const {isSyncing} = get();
    if (isSyncing) {
      return;
    }

    try {
      set({isSyncing: true});
      const [walletsStats, snapshot, transactions] = await Promise.all([
        window.appBridge.manager.getWalletsStats(),
        window.appBridge.wallet.getBalanceSnapshot(),
        window.appBridge.wallet.listRecentTransactions(3),
      ]);
      const s = snapshot.status;
      const progress = {
        headerHeight: s.header_height,
        filterHeaderHeight: s.filter_header_height,
        blockHeight: s.block_height,
        bestPeerHeight: s.best_peer_height,
        synced: s.synced,
      };
      set({
        walletName: walletsStats.name || get().walletName,
        activitiesPreview: transactions,
        snapshot,
        balance: (snapshot.confirmed + snapshot.verified_change + snapshot.pending) / 1e8,
        availableBalance: snapshot.available / 1e8,
        unconfirmedBalance: (snapshot.verified_change + snapshot.pending) / 1e8,
        ...progress,
        syncPhase: derivePhase(progress),
        isBlockchainSynced: s.synced,
      });
    } catch (err) {
      set({isBlockchainSynced: false, syncPhase: 'idle', snapshot: undefined, availableBalance: undefined});
      console.error('Failed to refresh wallet data', err);
    } finally {
      set({isSyncing: false});
    }
  },

  clearWalletData: () => {
    set(useWalletStore.getInitialState());
  },

  validateAddress: async (address: string) => {
    const validationResult = await window.appBridge.wallet.validateAddress(address);
    return validationResult;
  },
}));
