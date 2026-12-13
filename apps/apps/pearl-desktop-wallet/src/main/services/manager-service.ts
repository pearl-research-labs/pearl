import * as os from 'os';
import * as fs from 'fs';
import * as path from 'path';
import { ManagerApi } from '../../types/app-bridge.ts';
import { WalletService } from './wallet-service/wallet-service.ts';
import { WalletProcess } from './wallet-process.ts';
import { ensureDataDir, removeStaleSetupFiles } from './setup-file.ts';
import { fsToDisplay, isValidFilename } from '../../utils/filename-utils.ts';
import { assertPathContained, resolveWalletDataDir } from './wallet-paths.ts';
import { getCurrentNetworkConfig, getCurrentNetwork, setCurrentNetwork, getAllNetworks, type Network } from '../config/network-config';
import { saveSelectedNetwork } from '../config/network-settings';
import { applyPeerPolicy, suspendExternalRequests, getCustomPeer, getPeerSettings as getConfigPeerSettings, setCustomPeer, resetToDefaultPeer } from '../config/peer-settings';
import { randomBytes } from 'crypto';


let sessionRpcCreds: { rpcUser: string; rpcPassword: string } | null = null;
function getSessionRpcCreds() {
  if (!sessionRpcCreds) {
    sessionRpcCreds = {
      rpcUser: randomBytes(16).toString('hex'),
      rpcPassword: randomBytes(32).toString('hex'),
    };
  }
  return sessionRpcCreds;
}


interface WalletData {
  name: string;
}

const baseWalletDir = path.join(os.homedir(), '.pearl-wallet', 'wallet-data');

function getBaseConfig() {
  const networkConfig = getCurrentNetworkConfig();
  const customPeer = getCustomPeer();
  return {
    rpcHost: 'http://127.0.0.1',
    ...getSessionRpcCreds(),
    rpcPort: networkConfig.rpcPort,
    network: networkConfig.name,
    peerAddress: customPeer?.address,
    peerPort: customPeer?.port,
  };
}

// Keep walletlock short so a stale syncPhase entering block recovery cannot freeze the Lock UI for the 60s RPC default.
const LOCK_RPC_TIMEOUT_MS = 5_000;

class ManagerService implements ManagerApi {
  private walletService: WalletService | null = null;
  private currentWallet: WalletData | null = null;
  private walletProcess: WalletProcess | null = null;
  private lockingPromise: Promise<void> | null = null;

  constructor(private readonly walletBaseDir: string = baseWalletDir) {
    try {
      ensureDataDir(path.dirname(this.walletBaseDir));
      ensureDataDir(this.walletBaseDir);
    } catch (error) {
      console.log('Failed to prepare wallet data directory:', error);
    }
    removeStaleSetupFiles(this.walletBaseDir);
  }

  private resolveWalletDir(walletName: string): string {
    const walletDataDir = resolveWalletDataDir(this.walletBaseDir, walletName);
    try {
      if (fs.lstatSync(walletDataDir).isSymbolicLink()) {
        throw new Error('Wallet data directory must not be a symbolic link');
      }
    } catch (error) {
      if (!(error instanceof Error && (error as NodeJS.ErrnoException).code === 'ENOENT')) {
        throw error;
      }
    }
    return walletDataDir;
  }

  private async loadWallet(walletName: string, mode: 'create' | 'open') {
    const walletDataDir = this.resolveWalletDir(walletName);
    const dbPath = path.join(walletDataDir, getCurrentNetworkConfig().dataSubdir, 'wallet.db');
    const exists = fs.existsSync(dbPath);
    if (mode === 'open' && !exists) throw new Error('Wallet does not exist on this network');
    if (mode === 'create' && exists) throw new Error('Wallet already exists');

    await this.stopWalletProcess();
    if (this.changingProfile) throw new Error('Switching wallet settings');
    this.currentWallet = null;
    this.walletProcess = null;
    this.walletService = null;
    assertPathContained(this.walletBaseDir, walletDataDir);
    ensureDataDir(walletDataDir);

    const config = {
      ...getBaseConfig(),
      baseWalletDir: this.walletBaseDir,
      dataDir: walletDataDir,
    };

    this.walletService = new WalletService(config);
    this.walletProcess = new WalletProcess(config, this.walletService);
    return this.walletProcess;
  }

  stopWalletProcess(options: { force?: boolean } = {}): Promise<void> {
    return this.walletProcess?.stop(options) ?? Promise.resolve();
  }

  lockWallet(): Promise<void> {
    if (this.lockingPromise) {
      return this.lockingPromise;
    }

    const promise = (async () => {
      let lockError: unknown;
      try {
        // Skip walletlock when the daemon is not running or is already stopping so a concurrent quit is not poked on a
        // closing RPC port.
        if (this.walletService && this.walletProcess?.isRunning() && !this.walletProcess.isStopping()) {
          await this.walletService.lockWallet(LOCK_RPC_TIMEOUT_MS);
        }
      } catch (error) {
        lockError = error;
      }

      try {
        await this.stopWalletProcess();
      } catch (stopError) {
        // Preserve an earlier walletlock error rather than masking it with a teardown failure.
        if (lockError === undefined) {
          throw stopError;
        }
      } finally {
        this.currentWallet = null;
      }

      if (lockError !== undefined) {
        throw lockError;
      }
    })().finally(() => {
      if (this.lockingPromise === promise) {
        this.lockingPromise = null;
      }
    });

    this.lockingPromise = promise;
    return promise;
  }

  // During recovery, stop the daemon directly so a busy RPC connection
  // cannot hold up the Lock button.
  async forceLockWallet() {
    try {
      await this.stopWalletProcess({ force: true });
    } finally {
      this.currentWallet = null;
    }
  }

  ensureWalletService() {
    const ws = this.walletService;
    if (!ws) {
      throw new Error('Wallet service not initialized');
    }
    return ws;
  }

  getWalletsStats() {
    return {
      name: this.currentWallet?.name,
    };
  }

  async selectWallet(walletName: string) {
    this.resolveWalletDir(walletName);

    const wallet = await this.loadWallet(walletName, 'open');
    const result = await wallet.start();
    if (!result.success) {
      throw new Error(result.message);
    }
    this.currentWallet = { name: walletName };
  }

  // Setup ends once the database is saved. The renderer can show the backup
  // phrase even if starting Oyster later fails, and can retry opening by name.
  async create({ name, password }: { name: string; password: string }) {
    const wallet = await this.loadWallet(name, 'create');
    const result = await wallet.createWalletAndGetSeed(password);
    if (!result.success) {
      throw new Error(result.error);
    }
    if (!result.seed) {
      throw new Error('Created wallet without receiving a backup phrase');
    }
    return { seed: result.seed };
  }

  async import({ name, seed, password, accountCount = 1 }: Parameters<ManagerApi['import']>[0]) {
    if (!seed?.trim()) {
      throw new Error('Seed phrase is required');
    }
    const wallet = await this.loadWallet(name, 'create');
    const result = await wallet.importWalletFromSeed(seed, password, accountCount);
    if (!result.success) {
      throw new Error(result.error);
    }
    return { name };
  }

  async getExistingWallets() {
    let walletNames: string[] = [];
    const networkConfig = getCurrentNetworkConfig();

    if (fs.existsSync(this.walletBaseDir)) {
      const entries = await fs.promises.readdir(this.walletBaseDir, { withFileTypes: true });
      walletNames = entries
        .filter(entry => entry.isDirectory() && isValidFilename(entry.name))
        .filter(entry => {
          try {
            const walletDir = resolveWalletDataDir(this.walletBaseDir, entry.name);
            const walletDbPath = path.join(walletDir, networkConfig.dataSubdir, 'wallet.db');
            return fs.existsSync(walletDbPath);
          } catch {
            return false;
          }
        })
        .map(entry => fsToDisplay(entry.name));
    }

    return { walletNames, defaultWallet: walletNames.length > 0 ? walletNames[0] : undefined };
  }

  // Network management methods
  async getNetworkInfo() {
    const current = getCurrentNetwork();
    const networks = getAllNetworks();
    const config = getCurrentNetworkConfig();

    return {
      currentNetwork: current,
      availableNetworks: networks,
      networkConfig: config,
    };
  }

  async setNetwork(network: string) {
    // Validate network
    if (network !== 'mainnet' && network !== 'testnet') {
      throw new Error(`Invalid network: ${network}`);
    }

    await this.changeProfile(() => {
      saveSelectedNetwork(network as Network);
      setCurrentNetwork(network as Network);
    });
    return { success: true, network };
  }

  private changingProfile = false;

  private async changeProfile(save: () => void) {
    if (this.changingProfile) throw new Error('Already switching wallet settings');
    this.changingProfile = true;
    suspendExternalRequests();
    try {
      await this.stopWalletProcess();
      this.currentWallet = null;
      this.walletService = null;
      this.walletProcess = null;
      save();
    } finally {
      this.changingProfile = false;
      applyPeerPolicy();
    }
  }

  async getPeerSettings() {
    return getConfigPeerSettings();
  }

  async setCustomPeerAddress(address: string, port: number) {
    await this.changeProfile(() => setCustomPeer(address, port));
    return { success: true };
  }

  async resetPeerToDefault() {
    await this.changeProfile(resetToDefaultPeer);
    return { success: true };
  }
}

export { ManagerService };
