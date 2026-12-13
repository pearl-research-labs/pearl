import {
  MessageBoxOptions,
  MessageBoxReturnValue,
  OpenDialogOptions,
  OpenDialogReturnValue,
  SaveDialogOptions,
  SaveDialogReturnValue,
} from 'electron';
import type {Transaction} from './transaction';

type PromisifyInterface<T> = {
  [K in keyof T]: T[K] extends (...args: infer A) => infer R ? (...args: A) => Promise<Awaited<R>> : never;
};

type Ipc<T> = PromisifyInterface<T>;

interface WindowApi {
  getVersion: () => string;
  minimizeWindow: () => void;
  maximizeWindow: () => void;
  closeWindow: () => void;
  isMaximized: () => boolean;
  showMessageBox: (options: MessageBoxOptions) => Promise<MessageBoxReturnValue>;
  showOpenDialog: (options: OpenDialogOptions) => Promise<OpenDialogReturnValue>;
  showSaveDialog: (options: SaveDialogOptions) => Promise<SaveDialogReturnValue>;
}

export interface PaymentQuote {
  amount: number;
  fee: number;
  total_debit: number;
  change: number;
  vsize: number;
  input_count: number;
  ancestors: string[];
  block_height: number;
  block_hash: string;
}
export interface BalanceSnapshot {
  confirmed: number;
  verified_change: number;
  pending: number;
  immature: number;
  reserved: number;
  locked: number;
  available: number;
  block_hash: string;
  status: {
    header_height: number;
    filter_header_height: number;
    block_height: number;
    best_peer_height: number;
    connections: number;
    relay_peers: number;
    exclusive?: boolean;
    send_unavailable?: string;
    synced: boolean;
  };
}
export interface PaymentReview {
  address: string;
  rate: number;
  max: boolean;
  quote: PaymentQuote;
}
interface WalletApi {
  getNewAddress: () => Promise<string>;

  unlockWallet: (passphrase: string, timeout?: number) => Promise<void>;

  lockWallet: () => Promise<void>;

  changeWalletPassphrase: (currentPassword: string, newPassword: string) => Promise<void>;

  getBalanceSnapshot: () => Promise<BalanceSnapshot>;
  quotePayment: (address: string, amount: number, rate: number, max: boolean) => Promise<PaymentQuote>;
  sendFromDefaultAccount: (review: PaymentReview) => Promise<{txid: string; warning?: string}>;
  paymentDependencies: (txid: string) => Promise<{ancestors?: string[]; descendants?: string[]; confirmations: number}>;
  removeTransaction: (txid: string, descendants: string[]) => Promise<string[]>;
  rebroadcastTransaction: (txid: string, ancestors: string[]) => Promise<{announced: string[]; warning?: string}>;

  listAllTransactions: () => Promise<Transaction[]>;

  listTransactions: (count?: number, from?: number) => Promise<Transaction[]>;

  listRecentTransactions: (count: number) => Promise<Transaction[]>;

  getBalance: (account?: string, minconf?: number) => Promise<number>;

  validateAddress: (address: string) => Promise<{isValid: boolean}>;
}

interface WalletSendError {
  code?: number;
  message: string;
}

type WalletSendResult = {ok: true; txid: string; warning?: string} | {ok: false; error: WalletSendError};

type WalletBridgeApi = Omit<WalletApi, 'sendFromDefaultAccount'> & {
  // The manager and the fee provider handle these outside Oyster.
  forceLockWallet: () => Promise<void>;
  estimateFee: (numBlocks: number) => Promise<number>;
  sendFromDefaultAccount: (...args: Parameters<WalletApi['sendFromDefaultAccount']>) => Promise<WalletSendResult>;
};

interface ManagerApi {
  getWalletsStats: () => {name?: string};

  selectWallet: (walletName: string) => Promise<void>;

  create: (options: {name: string; password: string}) => Promise<{seed: string}>;

  import: (options: {name: string; seed: string; password?: string; accountCount?: number}) => Promise<{name: string}>;

  getExistingWallets: () => Promise<{
    walletNames: string[];
    defaultWallet: string | undefined;
  }>;

  // Network management
  getNetworkInfo: () => Promise<{
    currentNetwork: string;
    availableNetworks: string[];
    networkConfig: {
      name: string;
      displayName: string;
      addressPrefix: string;
    };
  }>;

  setNetwork: (network: string) => Promise<{success: boolean; network: string}>;

  getPeerSettings: () => Promise<{
    network: string;
    customPeerAddress: string;
    customPeerPort?: number;
    isCustom: boolean;
    needsReview: boolean;
  }>;

  setCustomPeerAddress: (address: string, port: number) => Promise<{success: boolean}>;

  resetPeerToDefault: () => Promise<{success: boolean}>;
}

type UpdateSeverity = 'none' | 'patch' | 'minor' | 'major';

interface UpdateStatus {
  severity: UpdateSeverity;
  localVersion: string;
  latestVersion: string | null;
  releaseUrl: string | null;
  releaseName: string | null;
  publishedAt: string | null;
  checkedAt: number | null;
  error: string | null;
}

interface UpdateApi {
  getStatus: () => Promise<UpdateStatus>;
  checkForUpdates: () => Promise<UpdateStatus>;
  openReleasePage: () => Promise<void>;
  onStatusChanged: (listener: (status: UpdateStatus) => void) => () => void;
}

type SyncPhase = 'idle' | 'headers' | 'filters' | 'blocks' | 'synced';

interface SyncProgress {
  headerHeight: number;
  filterHeaderHeight: number;
  blockHeight: number;
  bestPeerHeight: number;
  synced: boolean;
}

interface SyncApi {
  getSyncProgress: () => Promise<SyncProgress>;

  isSyncing: () => Promise<{
    syncing: boolean;
    walletHeight?: number;
    networkHeight?: number;
    error?: string;
  }>;

  waitForSync: () => Promise<
    | {
        success: true;
        synced: boolean;
        error?: undefined;
      }
    | {
        success: true;
        synced: boolean;
        error: string;
      }
  >;
}

interface AppBridge {
  window: Ipc<WindowApi>;
  wallet: Ipc<WalletBridgeApi>;
  manager: Ipc<ManagerApi>;
  sync: Ipc<SyncApi>;
  update: UpdateApi;
}

export type {
  AppBridge,
  WindowApi,
  WalletApi,
  WalletBridgeApi,
  WalletSendError,
  WalletSendResult,
  ManagerApi,
  SyncApi,
  SyncProgress,
  SyncPhase,
  UpdateApi,
  UpdateStatus,
  UpdateSeverity,
  Ipc,
};
