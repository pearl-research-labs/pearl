import { spawn, ChildProcess } from 'child_process';
import { join } from 'path';
import { app } from 'electron';
import fs from 'fs';
import path from 'path';
import { WalletService } from './wallet-service/wallet-service';
import { getCurrentNetworkConfig } from '../config/network-config';
import {
  removeRpcConfigFile,
  removeSetupFile,
  rpcConfigFileGeneration,
  setupFileGeneration,
  untrackRpcConfigFile,
  untrackSetupFile,
  writeRpcConfigFile,
  writeSetupFile,
} from './setup-file';
import { assertPathContained } from './wallet-paths';
import { shutdownProcess } from './process-shutdown';
import { findOrphanDaemons, terminateProcesses } from './orphan-daemon';

// Oyster exits within moments of being asked to, unless the wallet is in the middle of a recovery batch.
const STOP_TIMEOUT_MS = 10_000;
// Locking during recovery can't wait that long.
const FORCE_STOP_TIMEOUT_MS = 2_000;
const SIGNAL_TIMEOUT_MS = 5_000;
const STARTUP_SETTLE_MS = 500;
const STARTUP_POLL_INTERVAL_MS = 1_000;
const STARTUP_MAX_WAIT_MS = 60_000;
const STARTUP_HARD_TIMEOUT_MS = STARTUP_MAX_WAIT_MS + 5_000;
const SETUP_TIMEOUT_MS = 30_000;
const SETUP_KILL_DELAY_MS = 2_000;
const SETUP_GIVE_UP_MS = 5_000;

const binaryNameMap: Record<string, Record<string, string>> = {
  win32: {
    x64: 'oyster-windows-x64.exe',
    ia32: 'oyster-windows-ia32.exe',
  },
  linux: {
    x64: 'oyster-linux-x64',
    arm64: 'oyster-linux-arm64',
  },
  darwin: {
    x64: 'oyster-darwin-x64',
    arm64: 'oyster-darwin-arm64',
  },
};

interface WalletProcessConfig {
  dataDir: string;
  baseWalletDir?: string;
  rpcUser: string;
  rpcPassword: string;
  peerAddress?: string;
  peerPort?: number;
}

type StartResult = { success: true; message: string } | { success: false; message: string };

class WalletProcess {
  private process: ChildProcess | null = null;
  private setupChild: ChildProcess | null = null;
  private setupFile: string | null = null;
  private setupRpcConfigFile: string | null = null;
  private isProcessRunning = false;
  // Incremented by stop() so an in-flight start() cannot spawn or mark running after stop() was requested.
  private startGeneration = 0;
  private startingPromise: Promise<StartResult> | null = null;
  private stoppingPromise: Promise<void> | null = null;
  // The shutdown of a leftover daemon that start() began. stop() joins it for the daemon instead of starting a second.
  private leftoverShutdown: Promise<void> | null = null;

  constructor(
    private readonly config: WalletProcessConfig,
    private readonly walletService: WalletService
  ) {}

  private assertDataDirContained(): string {
    if (this.config.baseWalletDir) {
      return assertPathContained(this.config.baseWalletDir, this.config.dataDir);
    }
    return path.resolve(this.config.dataDir);
  }

  isRunning() {
    return this.isProcessRunning;
  }

  isStopping() {
    return this.stoppingPromise !== null || this.leftoverShutdown !== null;
  }

  getStatus() {
    return {
      isRunning: this.isProcessRunning,
      pid: this.process?.pid,
    };
  }

  getBinaryPath(): string {
    const { platform, arch } = process;
    const binaryName = binaryNameMap[platform]?.[arch];
    if (!binaryName) {
      throw new Error(`Unsupported platform: ${platform} architecture: ${arch}`);
    }

    const isDev = !app.isPackaged;
    const basePath = isDev ? join(__dirname, '../../bin') : join(process.resourcesPath, 'bin');
    const binaryPath = join(basePath, binaryName);

    try {
      if (!fs.existsSync(binaryPath)) {
        throw new Error(`Binary not found at path: ${binaryPath}`);
      }

      fs.accessSync(binaryPath, fs.constants.F_OK | fs.constants.X_OK);
    } catch (error) {
      throw new Error(
        `Binary not accessible: ${error instanceof Error ? error.message : 'Unknown error'}`
      );
    }

    return binaryPath;
  }

  getWalletArgs(configFilePath: string): string[] {
    const networkConfig = getCurrentNetworkConfig();
    const args = [
      '--usespv',
      `--appdata=${this.config.dataDir}`,
      `--configfile=${configFilePath}`,
      `--rpclisten=127.0.0.1:${networkConfig.rpcPort}`,
      '--noservertls',
    ];

    // Only pass --addpeer when the user has configured a custom peer; otherwise the daemon uses DNS seeding.
    if (this.config.peerAddress && this.config.peerPort) {
      args.push(`--addpeer=${this.config.peerAddress}:${this.config.peerPort}`);
    }

    if (networkConfig.walletFlag) {
      args.splice(1, 0, networkConfig.walletFlag);
    }

    return args;
  }

  createWalletAndGetSeed(passphrase?: string) {
    return this.runSetupProcess(passphrase);
  }

  importWalletFromSeed(seed: string, passphrase?: string) {
    return this.runSetupProcess(passphrase, seed);
  }

  private async runSetupProcess(
    passphrase: string = 'walletpass',
    seed?: string
  ): Promise<{ success: true; message: string; seed?: string } | { success: false; error: string }> {
    const binaryPath = this.getBinaryPath();

    try {
      const safeDataDir = this.assertDataDirContained();
      const networkConfig = getCurrentNetworkConfig();
      const networkDir = assertPathContained(safeDataDir, path.join(safeDataDir, networkConfig.dataSubdir));
      if (fs.existsSync(networkDir)) {
        fs.rmSync(networkDir, { recursive: true, force: true });
      }

      const walletDbPath = assertPathContained(safeDataDir, path.join(safeDataDir, 'wallet.db'));
      if (fs.existsSync(walletDbPath)) {
        fs.unlinkSync(walletDbPath);
      }

      const isImport = !!seed;
      const walletConfig = {
        seed,
        privatepassphrase: passphrase,
        bday: isImport ? '1724644369' : undefined,
      };

      const walletConfigFile = writeSetupFile(safeDataDir, JSON.stringify(walletConfig, null, 2));
      const setupGeneration = setupFileGeneration(walletConfigFile);
      let rpcConfigFile: string;
      let rpcConfigGeneration: number;
      try {
        rpcConfigFile = writeRpcConfigFile(safeDataDir, this.config.rpcUser, this.config.rpcPassword);
        rpcConfigGeneration = rpcConfigFileGeneration(rpcConfigFile);
      } catch (error) {
        removeSetupFile(walletConfigFile, setupGeneration);
        throw error;
      }

      return new Promise<
        { success: true; message: string; seed?: string } | { success: false; error: string }
      >(resolve => {
        const cleanup = () => {
          // Ignore a close that arrives after a retry has rewritten these paths.
          removeSetupFile(walletConfigFile, setupGeneration);
          removeRpcConfigFile(rpcConfigFile, rpcConfigGeneration);
        };

        try {
          const args = this.getWalletArgs(rpcConfigFile);
          args.push(`--createfromfile=${walletConfigFile}`);

          const childProcess = spawn(binaryPath, args, {
            stdio: isImport ? ['ignore', 'pipe', 'pipe'] : ['pipe', 'pipe', 'pipe'],
          });
          this.setupChild = childProcess;
          this.setupFile = walletConfigFile;
          this.setupRpcConfigFile = rpcConfigFile;

          let output = '';
          let errorOutput = '';
          let hasResolved = false;
          let extractedSeed = '';

          childProcess.stdout?.on('data', data => {
            const text = data.toString();
            output += text;

            if (!isImport) {
              const seedMatch = text.match(/^([a-z]+(?: [a-z]+){11})$/m);
              if (seedMatch) {
                extractedSeed = seedMatch[1] ? seedMatch[1].trim() : seedMatch[0].trim();
              }
            }
          });

          childProcess.stderr?.on('data', data => {
            errorOutput += data.toString();
          });

          const setupTimer = setTimeout(() => {
            if (!hasResolved) {
              hasResolved = true;
              try {
                childProcess.kill('SIGTERM');
              } catch {}

              setTimeout(() => {
                if (childProcess.exitCode === null && childProcess.signalCode === null) {
                  try {
                    childProcess.kill('SIGKILL');
                  } catch {}
                }
              }, SETUP_KILL_DELAY_MS);

              // Wipe only from the close handler, after the child has exited.
              resolve({
                success: false,
                error: `Wallet ${isImport ? 'import' : 'creation'} timed out after 30 seconds`,
              });
            }
          }, SETUP_TIMEOUT_MS);

          childProcess.on('close', code => {
            clearTimeout(setupTimer);
            if (this.setupChild === childProcess) {
              this.setupChild = null;
              this.setupFile = null;
              this.setupRpcConfigFile = null;
            }
            cleanup();

            if (!hasResolved) {
              hasResolved = true;
              if (code === 0) {
                if (isImport) {
                  resolve({ success: true, message: 'Wallet imported successfully' });
                } else if (extractedSeed) {
                  resolve({
                    success: true,
                    seed: extractedSeed,
                    message: 'Wallet created successfully',
                  });
                } else {
                  resolve({
                    success: false,
                    error: 'Wallet creation succeeded but no seed found in output',
                  });
                }
              } else {
                resolve({
                  success: false,
                  error: `Wallet ${isImport ? 'import' : 'creation'} failed with code: ${code}. Output: ${errorOutput || output}`,
                });
              }
            }
          });

          childProcess.on('error', error => {
            clearTimeout(setupTimer);
            // A failed kill emits 'error' while the child is still alive. Wiping
            // here would publish zeros to a process that has not read the file.
            // Spawn failures have pid === undefined or an exit/signal code.
            if (
              childProcess.pid === undefined ||
              childProcess.exitCode !== null ||
              childProcess.signalCode !== null
            ) {
              cleanup();
            }

            if (!hasResolved) {
              hasResolved = true;
              resolve({ success: false, error: (error as Error).message });
            }
          });
        } catch (error) {
          cleanup();
          const errorMessage = error instanceof Error ? error.message : 'Unknown error';
          resolve({ success: false, error: errorMessage });
        }
      });
    } catch (error) {
      return {
        success: false,
        error: `Failed to setup wallet process: ${error instanceof Error ? error.message : 'Unknown error'}`,
      };
    }
  }

  start(): Promise<StartResult> {
    if (this.isProcessRunning) {
      return Promise.resolve({ success: false, message: 'Wallet is already running' });
    }
    if (this.startingPromise) {
      return this.startingPromise;
    }

    const generation = ++this.startGeneration;
    const promise = (async (): Promise<StartResult> => {
      const binaryPath = this.getBinaryPath();

      try {
        await this.killExistingWalletProcesses();
        await new Promise(resolve => setTimeout(resolve, STARTUP_SETTLE_MS));
      } catch {}

      if (generation !== this.startGeneration) {
        return { success: false, message: 'Wallet start cancelled' };
      }

      return this.spawnAndWaitForReady(binaryPath, generation);
    })().finally(() => {
      if (this.startingPromise === promise) {
        this.startingPromise = null;
      }
    });

    this.startingPromise = promise;
    return promise;
  }

  private spawnAndWaitForReady(binaryPath: string, generation: number): Promise<StartResult> {
    return new Promise<StartResult>((resolve, reject) => {
      let rpcConfigFile: string | null = null;
      let rpcConfigGeneration = 0;
      const cleanupRpcConfig = () => {
        if (rpcConfigFile) {
          removeRpcConfigFile(rpcConfigFile, rpcConfigGeneration);
        }
      };

      try {
        if (generation !== this.startGeneration) {
          resolve({ success: false, message: 'Wallet start cancelled' });
          return;
        }

        const safeDataDir = this.assertDataDirContained();
        rpcConfigFile = writeRpcConfigFile(safeDataDir, this.config.rpcUser, this.config.rpcPassword);
        rpcConfigGeneration = rpcConfigFileGeneration(rpcConfigFile);

        const proc = spawn(binaryPath, this.getWalletArgs(rpcConfigFile), {
          stdio: ['ignore', 'pipe', 'pipe'],
        });
        this.process = proc;

        let isSettled = false;
        let polling = false;
        const startTime = Date.now();

        proc.stdout?.on('data', data => {
          console.log(`### ${data.toString()}`);
        });

        proc.stderr?.on('data', data => {
          console.log(`error with data: ${data}`);
        });

        const cleanupTimers = () => {
          clearInterval(pollInterval);
          clearTimeout(timeoutTimer);
        };

        const settleResolve = (result: StartResult) => {
          if (isSettled) return;
          isSettled = true;
          cleanupTimers();
          resolve(result);
        };

        const settleReject = (error: Error) => {
          if (isSettled) return;
          isSettled = true;
          cleanupTimers();
          reject(error);
        };

        const pollInterval = setInterval(async () => {
          if (isSettled || polling) return;
          if (generation !== this.startGeneration) {
            settleResolve({ success: false, message: 'Wallet start cancelled' });
            return;
          }

          polling = true;
          try {
            await this.walletService.getBalance('*', 0);
            if (generation !== this.startGeneration) {
              settleResolve({ success: false, message: 'Wallet start cancelled' });
              return;
            }
            this.isProcessRunning = true;
            settleResolve({ success: true, message: 'Wallet started successfully' });
          } catch (e: unknown) {
            const elapsed = Date.now() - startTime;
            if (elapsed >= STARTUP_MAX_WAIT_MS) {
              const message = e instanceof Error ? e.message : 'Unknown error';
              settleReject(new Error(`Timed out waiting for wallet to be ready: ${message}`));
            }
          } finally {
            polling = false;
          }
        }, STARTUP_POLL_INTERVAL_MS);

        const timeoutTimer = setTimeout(() => {
          settleReject(new Error('Timed out starting wallet'));
        }, STARTUP_HARD_TIMEOUT_MS);

        proc.on('error', error => {
          if (this.process === proc) {
            this.isProcessRunning = false;
            this.process = null;
          }
          if (proc.pid === undefined || proc.exitCode !== null || proc.signalCode !== null) {
            cleanupRpcConfig();
          }
          settleReject(new Error(`Failed to start wallet: ${error.message}`));
        });

        proc.on('exit', () => {
          if (this.process === proc) {
            this.isProcessRunning = false;
            this.process = null;
          }
          cleanupRpcConfig();
          if (generation !== this.startGeneration) {
            settleResolve({ success: false, message: 'Wallet start cancelled' });
          } else {
            settleReject(new Error('Wallet process exited before it was ready'));
          }
        });

        proc.on('close', () => {
          cleanupRpcConfig();
        });
      } catch (error) {
        cleanupRpcConfig();
        reject(error);
      }
    });
  }

  private async stopSetupChild(): Promise<void> {
    const child = this.setupChild;
    if (!child || child.exitCode !== null || child.signalCode !== null) {
      this.setupChild = null;
      this.setupFile = null;
      this.setupRpcConfigFile = null;
      return;
    }

    const file = this.setupFile;
    const rpcFile = this.setupRpcConfigFile;
    await new Promise<void>(resolve => {
      let settled = false;
      let killTimer: NodeJS.Timeout | undefined;
      let giveUpTimer: NodeJS.Timeout | undefined;
      const finish = (giveUp: boolean) => {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(killTimer);
        clearTimeout(giveUpTimer);
        if (giveUp && child.exitCode === null && child.signalCode === null) {
          // Quit is proceeding and the child is still alive. Drop the paths so
          // will-quit does not zero files oyster may still read.
          if (file) {
            untrackSetupFile(file);
          }
          if (rpcFile) {
            untrackRpcConfigFile(rpcFile);
          }
        }
        if (this.setupChild === child) {
          this.setupChild = null;
          this.setupFile = null;
          this.setupRpcConfigFile = null;
        }
        resolve();
      };

      child.once('close', () => finish(false));
      killTimer = setTimeout(() => {
        if (child.exitCode === null && child.signalCode === null) {
          try {
            child.kill('SIGKILL');
          } catch {}
        }
      }, SETUP_KILL_DELAY_MS);
      giveUpTimer = setTimeout(() => finish(true), SETUP_GIVE_UP_MS);
      try {
        child.kill('SIGTERM');
      } catch {}
    });
  }

  stop(options: { force?: boolean } = {}): Promise<void> {
    // Invalidate any in-flight start() immediately so it cannot spawn or flip running state after stop().
    this.startGeneration++;

    // Coalesce concurrent callers onto one shutdown; once the first call delivers `stop`, oyster closes its RPC port
    // while flushing, so a second caller would see ECONNREFUSED and escalate straight to SIGKILL.
    if (this.stoppingPromise) {
      return this.stoppingPromise;
    }

    if (!this.setupChild && !this.process) {
      return Promise.resolve();
    }

    const promise = (async () => {
      // Stop any create/import child before will-quit wipes secret files.
      await this.stopSetupChild();

      // Unready daemons still hold the wallet DB and RPC port, so stop by handle rather than isProcessRunning.
      const proc = this.process;
      if (proc) {
        await (this.leftoverShutdown ?? this.shutdownDaemon(proc, options));
      }
    })().finally(() => {
      if (this.stoppingPromise === promise) {
        this.stoppingPromise = null;
      }
    });

    this.stoppingPromise = promise;
    return promise;
  }

  private async shutdownDaemon(proc: ChildProcess, options: { force?: boolean }): Promise<void> {
    const stopTimeoutMs = options.force ? FORCE_STOP_TIMEOUT_MS : STOP_TIMEOUT_MS;
    const exited = await shutdownProcess(proc, {
      requestStop: () => this.walletService.stopDaemon(stopTimeoutMs),
      stopTimeoutMs,
      signalTimeoutMs: SIGNAL_TIMEOUT_MS,
      // A termination request would meet the same slow shutdown as the stop request.
      skipTerminate: options.force,
    });
    if (!exited) {
      console.warn(`Wallet process ${proc.pid} did not exit`);
    }
  }

  // start() gets here only while the wallet is neither running nor starting, so a daemon it still tracks is left from
  // a start that never became ready. It is shut down as stop() does it. A stop() that arrives meanwhile joins this
  // shutdown for the daemon and still stops the setup child itself; a stop already in flight is waited for.
  private stopLeftoverDaemon(): Promise<void> {
    if (this.stoppingPromise) {
      return this.stoppingPromise.catch(() => {});
    }
    const proc = this.process;
    if (proc && !this.leftoverShutdown) {
      const promise = this.shutdownDaemon(proc, {}).finally(() => {
        if (this.leftoverShutdown === promise) {
          this.leftoverShutdown = null;
        }
      });
      this.leftoverShutdown = promise;
    }
    return (this.leftoverShutdown ?? Promise.resolve()).catch(() => {});
  }

  // The daemon opens wallet.db before it binds the RPC port, so a leftover daemon that is still opening the database
  // holds the lock without showing up in the port check below. The tracked daemon is handled through its handle
  // first, and is never signalled by pid.
  private async terminateOrphanDaemons(): Promise<void> {
    try {
      await this.stopLeftoverDaemon();
      const ours = [this.process?.pid, this.setupChild?.pid].filter((pid): pid is number => pid !== undefined);
      const pids = await findOrphanDaemons(this.getBinaryPath(), this.config.dataDir, ours);
      await terminateProcesses(pids, { timeoutMs: SIGNAL_TIMEOUT_MS });
    } catch {}
  }

  async killExistingWalletProcesses() {
    await this.terminateOrphanDaemons();
    return new Promise<void>(resolve => {
      const lsofProcess = spawn('lsof', ['-i', ':8335'], { stdio: 'pipe' });
      let output = '';

      lsofProcess.stdout?.on('data', data => {
        output += data.toString();
      });

      lsofProcess.on('close', code => {
        // The shipped daemon binary is named `oyster-<platform>-<arch>`, which
        // lsof reports (truncated) as `oyster-...` in its COMMAND column. The
        // previous match string ('pearlwall') never appears, so a wedged prior
        // daemon holding the RPC port was never reaped. Match on 'oyster'.
        if (code === 0 && output.includes('oyster')) {
          const lines = output.split('\n');
          const pids: string[] = [];

          for (const line of lines) {
            if (line.includes('oyster')) {
              const parts = line.split(/\s+/);
              if (parts.length > 1) {
                pids.push(parts[1]);
              }
            }
          }

          if (pids.length > 0) {
            for (const pid of pids) {
              try {
                spawn('kill', ['-9', pid]);
              } catch {}
            }
          }
        }
        resolve();
      });

      lsofProcess.on('error', () => {
        resolve();
      });
    });
  }
}

export { WalletProcess };
export type { WalletProcessConfig, StartResult };
