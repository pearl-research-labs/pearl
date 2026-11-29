import * as os from 'os';
import * as fs from 'fs';
import * as path from 'path';
import { Socket } from 'net';
import { promisify } from 'util';
import dns from 'dns';
import { ManagerApi } from '../../types/app-bridge.ts';
import { WalletService } from './wallet-service/wallet-service.ts';
import { WalletProcess } from './wallet-process.ts';
import { ensureDataDir, removeStaleSetupFiles } from './setup-file.ts';
import { displayToFs, fsToDisplay } from '../../utils/filename-utils.ts';
import { getCurrentNetworkConfig, getCurrentNetwork, setCurrentNetwork, getAllNetworks, type Network } from '../config/network-config';
import { getCustomPeer, getPeerSettings as getConfigPeerSettings, setCustomPeer, resetToDefaultPeer } from '../config/peer-settings';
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


const dnsLookup = promisify(dns.lookup);
interface WalletData {
  name: string;
}

const baseWalletDir = path.join(os.homedir(), '.pearl-wallet', 'wallet-data');
// Bound walletlock RPC so locking during a stale syncPhase window cannot stall on Go's endRecovery() for 60s.
const LOCK_RPC_TIMEOUT_MS = 5_000;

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

class ManagerService implements ManagerApi {
  private walletService: WalletService | null = null;
  private currentWallet: WalletData | null = null;
  private walletProcess: WalletProcess | null = null;
  private stoppingProcess: { walletProcess: WalletProcess; promise: Promise<void> } | null = null;
  private lockingPromise: Promise<void> | null = null;
  private shutdownPromise: Promise<void> | null = null;
  // Serializes lifecycle transitions so concurrent IPC/quit calls cannot interleave, double-spawn, or orphan a daemon.
  private lifecycleQueue: Promise<void> = Promise.resolve();
  private lifecycleGeneration = 0;
  private shuttingDown = false;
  private activeCancel: ((options?: { force?: boolean }) => void) | null = null;
  private forceLockRequested = false;

  constructor() {
    try {
      ensureDataDir(path.dirname(baseWalletDir));
      ensureDataDir(baseWalletDir);
    } catch (error) {
      console.log('Failed to prepare wallet data directory:', error);
    }
    removeStaleSetupFiles(baseWalletDir);
  }

  private async loadWallet(walletName: string, mode: 'create' | 'open', gen: number) {
    const walletDataDir = path.join(baseWalletDir, displayToFs(walletName));
    const existingWallets = await this.getExistingWallets();
    this.assertActive(gen);
    const isValidWalletExist = existingWallets.walletNames.includes(walletName);
    const isInvalidSeedWalletCreated = fs.existsSync(walletDataDir) && !isValidWalletExist;

    if (isValidWalletExist && mode === 'create') {
      throw new Error('Wallet data directory already exist, please use a different wallet name');
    } else if (!isValidWalletExist && mode === 'open') {
      throw new Error('Wallet data directory does not exist, please use a different wallet name');
    }

    try {
      ensureDataDir(walletDataDir);
    } catch (error) {
      if (isInvalidSeedWalletCreated) {
        console.log(
          'A wallet with invalid seed was created previously - hence only the wallet name dir was created - we should not throw'
        );
      } else {
        throw new Error(
          `Failed to create wallet data directory: ${error instanceof Error ? error.message : 'Unknown error'}`
        );
      }
    }

    const config = {
      ...getBaseConfig(),
      dataDir: walletDataDir,
    };

    this.walletService = new WalletService(config);
    this.walletProcess = new WalletProcess(config, this.walletService);
  }

  private cancelActiveOperation(options?: { force?: boolean }) {
    const cancel = this.activeCancel;
    this.activeCancel = null;
    cancel?.(options);
  }

  private assertActive(gen: number) {
    if (this.shuttingDown) {
      throw new Error('Wallet is shutting down');
    }
    if (this.lifecycleGeneration !== gen) {
      throw new Error('Wallet operation cancelled');
    }
  }

  private runLifecycle<T>(
    operation: (gen: number) => Promise<T>,
    options: { allowDuringShutdown?: boolean; force?: boolean } = {}
  ): Promise<T> {
    if (this.shuttingDown && !options.allowDuringShutdown) {
      return Promise.reject(new Error('Wallet is shutting down'));
    }
    const gen = ++this.lifecycleGeneration;
    this.cancelActiveOperation({ force: options.force });

    const run = this.lifecycleQueue.then(() => operation(gen));
    this.lifecycleQueue = run.then(
      () => {},
      () => {}
    );
    return run;
  }

  private stopTargetWalletProcess(
    walletProcess: WalletProcess | null,
    options: { force?: boolean } = {}
  ): Promise<void> {
    if (!walletProcess) {
      return Promise.resolve();
    }
    // Share one shutdown across concurrent callers (e.g. Lock racing before-quit) so the second caller cannot re-enter
    // stopSetupChild/stop while the first is already stopping the daemon.
    if (this.stoppingProcess?.walletProcess === walletProcess) {
      return this.stoppingProcess.promise;
    }

    const promise = (async () => {
      // Create and import spawn a child that is not the long-running daemon.
      // Stop it before will-quit wipes wallet-setup.json.
      await walletProcess.stopSetupChild();
      await walletProcess.stop(options);
    })().finally(() => {
      if (this.stoppingProcess?.walletProcess === walletProcess) {
        this.stoppingProcess = null;
      }
    });

    this.stoppingProcess = { walletProcess, promise };
    return promise;
  }

  stopWalletProcess(options: { force?: boolean } = {}): Promise<void> {
    const walletProcess = this.walletProcess;
    if (walletProcess && this.stoppingProcess?.walletProcess === walletProcess) {
      return this.stoppingProcess.promise;
    }
    this.lifecycleGeneration++;
    this.cancelActiveOperation(options);
    if (!walletProcess) {
      return Promise.resolve();
    }
    return this.stopTargetWalletProcess(walletProcess, options);
  }

  shutdown(): Promise<void> {
    if (this.shutdownPromise) {
      return this.shutdownPromise;
    }
    this.shuttingDown = true;
    const promise = this.runLifecycle(
      async () => {
        const targetProcess = this.walletProcess;
        await this.stopTargetWalletProcess(targetProcess);
        if (this.walletProcess === targetProcess) {
          this.currentWallet = null;
        }
      },
      { allowDuringShutdown: true }
    );
    this.shutdownPromise = promise;
    return promise;
  }

  async startWalletProcess() {
    if (!this.walletProcess) {
      throw new Error('Wallet process not initialized');
    }

    if (this.walletProcess.getStatus().isRunning === false) {
      const startResult = await this.walletProcess.start();
      if (!startResult.success) {
        throw new Error(`Failed to start wallet service: ${startResult.message}`);
      }
    }
  }

  lockWallet(): Promise<void> {
    if (this.lockingPromise) {
      return this.lockingPromise;
    }
    if (this.shuttingDown) {
      return this.shutdownPromise ?? Promise.resolve();
    }

    // Reset before queuing so a forceLockWallet() arriving while lockWallet() is queued is not wiped when it starts.
    this.forceLockRequested = false;
    const promise = this.runLifecycle(async gen => {
      // Pin the daemon/service pair before awaiting RPC so finally can never stop or clear a newer wallet.
      const targetProcess = this.walletProcess;
      const targetService = this.walletService;
      const lockAbort = new AbortController();
      this.activeCancel = opts => {
        if (opts?.force) {
          this.forceLockRequested = true;
        }
        lockAbort.abort();
      };
      try {
        // Skip walletlock if shutdown is in flight or forceLockWallet() already upgraded this queued lock.
        if (
          targetService &&
          !this.stoppingProcess &&
          !this.shuttingDown &&
          !this.forceLockRequested &&
          this.lifecycleGeneration === gen
        ) {
          await targetService.lockWallet(LOCK_RPC_TIMEOUT_MS, lockAbort.signal);
        }
      } finally {
        this.activeCancel = null;
        const force = this.forceLockRequested;
        this.forceLockRequested = false;
        await this.stopTargetWalletProcess(targetProcess, force ? { force: true } : {});
        if (this.walletProcess === targetProcess) {
          this.currentWallet = null;
        }
      }
    }).finally(() => {
      if (this.lockingPromise === promise) {
        this.lockingPromise = null;
        this.forceLockRequested = false;
      }
    });

    this.lockingPromise = promise;
    return promise;
  }

  // Fast path for the Lock button while the wallet is mid-block-recovery. The `walletlock` RPC would sit on
  // Wallet.walletLocker -> `<-endRecovery()` for up to a minute, so we skip it and rely on force-stop's bounded
  // grace period before killing the child. Safe because bbolt write txns are atomic at commit; a mid-batch kill
  // just replays that batch on the next open.
  forceLockWallet(): Promise<void> {
    if (this.lockingPromise) {
      this.forceLockRequested = true;
      this.cancelActiveOperation({ force: true });
      return this.lockingPromise.catch(() => {});
    }
    return this.runLifecycle(
      async () => {
        const targetProcess = this.walletProcess;
        await this.stopTargetWalletProcess(targetProcess, { force: true });
        if (this.walletProcess === targetProcess) {
          this.currentWallet = null;
        }
      },
      { force: true }
    );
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

  selectWallet(walletName: string) {
    return this.runLifecycle(async gen => {
      this.assertActive(gen);
      // Validate custom peer before starting wallet (if one is configured).
      // When no custom peer is set the daemon falls back to DNS seeding, so
      // there is nothing to pre-validate here. If a custom peer is set but
      // unreachable, we warn and continue — the daemon still discovers peers
      // via DNS seeding.
      const customPeer = getCustomPeer();

      if (customPeer) {
        console.log(
          `[ManagerService] Validating custom peer before starting wallet: ${customPeer.address}:${customPeer.port}`
        );
        const peerAbort = new AbortController();
        this.activeCancel = () => peerAbort.abort();
        let validation: { valid: boolean; error?: string };
        try {
          validation = await this.validatePeerAddress(customPeer.address, customPeer.port, peerAbort.signal);
        } finally {
          this.activeCancel = null;
        }
        this.assertActive(gen);

        if (!validation.valid) {
          console.warn(
            `[ManagerService] ⚠️ Custom peer unreachable: ${validation.error}. Falling back to DNS seeders.`
          );
        } else {
          console.log(`[ManagerService] ✅ Peer validation passed, starting wallet...`);
        }
      } else {
        console.log(`[ManagerService] No custom peer configured — relying on DNS seeders for peer discovery`);
      }

      try {
        await this.stopTargetWalletProcess(this.walletProcess);
      } catch (error) {
        console.log('Failed to stop wallet process:', error);
      }
      this.assertActive(gen);

      try {
        await this.loadWallet(walletName, 'open', gen);
      } catch (error) {
        console.log('Failed to load wallet:', error);
      }
      this.assertActive(gen);

      const wp = this.walletProcess;
      this.activeCancel = opts => {
        void wp?.stop(opts);
      };
      try {
        await this.startWalletProcess();
      } catch (error) {
        console.log('Failed to start wallet process:', error);
      } finally {
        this.activeCancel = null;
      }
      this.assertActive(gen);

      this.currentWallet = { name: walletName };
    });
  }

  create(options: { name: string; password: string }) {
    const { name, password } = options;

    return this.runLifecycle(async gen => {
      this.assertActive(gen);
      await this.stopTargetWalletProcess(this.walletProcess);
      this.assertActive(gen);

      await this.loadWallet(name, 'create', gen);
      this.assertActive(gen);

      const wp = this.walletProcess;
      this.activeCancel = () => {
        void wp?.stopSetupChild();
      };
      let createResult: Awaited<ReturnType<WalletProcess['createWalletAndGetSeed']>> | undefined;
      try {
        createResult = await wp?.createWalletAndGetSeed(password || 'walletpass');
      } finally {
        this.activeCancel = null;
      }
      this.assertActive(gen);

      if (!createResult || !createResult.success || !createResult.seed) {
        throw new Error(
          `Failed to create wallet${createResult && 'error' in createResult ? `: ${createResult.error}` : ''}`
        );
      }

      const generatedSeed = createResult.seed;

      this.activeCancel = opts => {
        void wp?.stop(opts);
      };
      try {
        await this.startWalletProcess();
      } finally {
        this.activeCancel = null;
      }
      this.assertActive(gen);

      this.currentWallet = { name };

      return { seed: generatedSeed };
    });
  }

  import(options: { name: string; seed: string; password?: string }) {
    const { name, seed, password = 'walletpass' } = options;
    const finalPassword = password && password.trim() ? password.trim() : 'walletpass';

    if (!name) {
      return Promise.reject(new Error('Wallet name is required'));
    }
    if (!seed) {
      return Promise.reject(new Error('Seed phrase is required'));
    }

    return this.runLifecycle(async gen => {
      this.assertActive(gen);
      await this.stopTargetWalletProcess(this.walletProcess);
      this.assertActive(gen);

      await this.loadWallet(name, 'create', gen);
      this.assertActive(gen);

      const wp = this.walletProcess;
      this.activeCancel = () => {
        void wp?.stopSetupChild();
      };
      let importResult: Awaited<ReturnType<WalletProcess['importWalletFromSeed']>> | undefined;
      try {
        importResult = await wp?.importWalletFromSeed(seed, finalPassword);
      } finally {
        this.activeCancel = null;
      }
      this.assertActive(gen);

      if (!importResult || !importResult.success) {
        throw new Error(
          `Failed to import wallet: ${importResult && 'error' in importResult ? importResult.error : 'Unknown error'}`
        );
      }

      this.activeCancel = opts => {
        void wp?.stop(opts);
      };
      try {
        await this.startWalletProcess();
      } catch (error) {
        console.log('Failed to start wallet process:', error);
      } finally {
        this.activeCancel = null;
      }
      this.assertActive(gen);

      this.currentWallet = { name };
      return { name, seed };
    });
  }

  async getExistingWallets() {
    let walletNames: string[] = [];
    const networkConfig = getCurrentNetworkConfig();

    if (fs.existsSync(baseWalletDir)) {
      const entries = await fs.promises.readdir(baseWalletDir, { withFileTypes: true });
      walletNames = entries
        .filter(entry => entry.isDirectory())
        .map(entry => fsToDisplay(entry.name))
        .filter(name => {
          const walletDbPath = path.join(baseWalletDir, name, networkConfig.dataSubdir, 'wallet.db');
          return fs.existsSync(walletDbPath);
        });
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

  setNetwork(network: string) {
    // Validate network
    if (network !== 'mainnet' && network !== 'testnet') {
      return Promise.reject(new Error(`Invalid network: ${network}`));
    }

    return this.runLifecycle(async gen => {
      this.assertActive(gen);
      await this.stopTargetWalletProcess(this.walletProcess);
      this.assertActive(gen);

      this.currentWallet = null;
      setCurrentNetwork(network as Network);

      return { success: true, network };
    });
  }

  // Peer settings management
  async getPeerSettings() {
    return getConfigPeerSettings();
  }

  async validatePeerAddress(
    address: string,
    port: number,
    signal?: AbortSignal
  ): Promise<{ valid: boolean; error?: string }> {
    try {
      if (signal?.aborted) {
        return { valid: false, error: 'Peer validation cancelled' };
      }
      // Step 1: Check if host resolves via DNS
      console.log(`[ManagerService] Validating peer: ${address}:${port}`);

      try {
        await new Promise<void>((resolve, reject) => {
          const onAbort = () => reject(new Error('Peer validation cancelled'));
          signal?.addEventListener('abort', onAbort, { once: true });
          dnsLookup(address).then(
            () => {
              signal?.removeEventListener('abort', onAbort);
              resolve();
            },
            err => {
              signal?.removeEventListener('abort', onAbort);
              reject(err);
            }
          );
        });
        console.log(`[ManagerService] ✅ DNS lookup successful for ${address}`);
      } catch (dnsError) {
        if (signal?.aborted) {
          return { valid: false, error: 'Peer validation cancelled' };
        }
        console.error(`[ManagerService] ❌ DNS lookup failed for ${address}:`, dnsError);
        return {
          valid: false,
          error: `Please make sure your internet connection is stable and that ${address} is responsive`
        };
      }

      if (signal?.aborted) {
        return { valid: false, error: 'Peer validation cancelled' };
      }

      // Step 2: Try to connect to the port
      return new Promise((resolve) => {
        const socket = new Socket();
        const timeout = 5000; // 5 second timeout
        let settled = false;

        const finish = (result: { valid: boolean; error?: string }) => {
          if (settled) {
            return;
          }
          settled = true;
          signal?.removeEventListener('abort', onAbort);
          socket.destroy();
          resolve(result);
        };

        const onAbort = () => {
          finish({ valid: false, error: 'Peer validation cancelled' });
        };

        signal?.addEventListener('abort', onAbort, { once: true });
        socket.setTimeout(timeout);

        socket.on('connect', () => {
          console.log(`[ManagerService] ✅ Successfully connected to ${address}:${port}`);
          finish({ valid: true });
        });

        socket.on('timeout', () => {
          console.error(`[ManagerService] ❌ Connection timeout for ${address}:${port}`);
          finish({
            valid: false,
            error: `Connection timeout: ${address}:${port} is not responding. Please verify the address and port.`
          });
        });

        socket.on('error', (err) => {
          console.error(`[ManagerService] ❌ Connection error for ${address}:${port}:`, err.message);
          finish({
            valid: false,
            error: `Cannot connect to ${address}:${port}. Error: ${err.message}`
          });
        });

        socket.connect(port, address);
      });
    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : 'Unknown error';
      console.error(`[ManagerService] ❌ Peer validation failed:`, errorMessage);
      return { valid: false, error: `Validation failed: ${errorMessage}` };
    }
  }

  setCustomPeerAddress(address: string, port: number) {
    return this.runLifecycle(async gen => {
      this.assertActive(gen);
      await this.stopTargetWalletProcess(this.walletProcess);
      this.assertActive(gen);

      // Update peer settings (don't validate here - validate when unlocking)
      setCustomPeer(address, port);

      return { success: true };
    });
  }

  resetPeerToDefault() {
    return this.runLifecycle(async gen => {
      this.assertActive(gen);
      await this.stopTargetWalletProcess(this.walletProcess);
      this.assertActive(gen);

      resetToDefaultPeer();

      return { success: true };
    });
  }
}

export { ManagerService };
