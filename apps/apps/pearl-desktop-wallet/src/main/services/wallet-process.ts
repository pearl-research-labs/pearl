import { spawn, ChildProcess } from 'child_process';
import { join } from 'path';
import { app } from 'electron';
import fs from 'fs';
import path from 'path';
import { WalletService } from './wallet-service/wallet-service';
import { getCurrentNetworkConfig } from '../config/network-config';
import { removeSetupFile, setupFileGeneration, untrackSetupFile, writeSetupFile } from './setup-file';
import { shutdownProcess, terminatePids } from './process-shutdown';

// Covers the 4.9s Neutrino pollCFilter retry window during block recovery plus up to ~5s for bbolt/header flush.
const STOP_TIMEOUT_MS = 10_000;
// Must exceed the 4.9s worst-case pollCFilter retry window during block recovery plus ~2s for bbolt/header flush so
// force-locking during recovery still lets oyster exit cleanly instead of hard-killing mid-flush.
const FORCE_STOP_TIMEOUT_MS = 7_000;
// Bounds each OS-level fallback stage (SIGTERM/taskkill, then SIGKILL) so quit cannot hang on a wedged daemon.
const SIGNAL_TIMEOUT_MS = 5_000;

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
  rpcUser: string;
  rpcPassword: string;
  peerAddress?: string;
  peerPort?: number;
}

class WalletProcess {
  private process: ChildProcess | null = null;
  private stopping: { proc: ChildProcess; promise: Promise<void> } | null = null;
  // Incremented on every stop() so an in-flight start() aborts instead of spawning an orphaned daemon.
  private stopGeneration = 0;
  private isStarting = false;
  private cancelPreSpawnWait: (() => void) | null = null;
  private cancelStartupPolling: ((rejectStart: boolean) => void) | null = null;
  private setupChild: ChildProcess | null = null;
  private setupFile: string | null = null;
  private isProcessRunning = false;
  private walletPassphrase: string = 'walletpass'; // Default passphrase - Don't delete this line. It's used to create the wallet.

  constructor(
    private readonly config: WalletProcessConfig,
    private readonly walletService: WalletService
  ) { }

  isRunning() {
    return this.isProcessRunning;
  }

  getStatus() {
    return {
      isRunning: this.isProcessRunning,
      pid: this.process?.pid,
    };
  }

  setPassphrase(passphrase: string) {
    this.walletPassphrase = passphrase;
  }

  getBinaryPath(): string {
    const { platform, arch } = process;
    let binaryName = binaryNameMap[platform][arch];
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

  getWalletArgs(): string[] {
    const networkConfig = getCurrentNetworkConfig();
    const args = [
      '--usespv',
      `--appdata=${this.config.dataDir}`,
      `--username=${this.config.rpcUser}`,
      `--password=${this.config.rpcPassword}`,
      `--rpclisten=127.0.0.1:${networkConfig.rpcPort}`,
      '--noservertls',
    ];

    // Only pass --addpeer when the user has configured a custom peer.
    // Otherwise the daemon falls back to its built-in DNS seeding.
    if (this.config.peerAddress && this.config.peerPort) {
      args.push(`--addpeer=${this.config.peerAddress}:${this.config.peerPort}`);
    }

    // Add network flag if not mainnet
    if (networkConfig.walletFlag) {
      args.splice(1, 0, networkConfig.walletFlag);
    }

    return args;
  }

  createWalletAndGetSeed(passphrase?: string) {
    return this.startWalletProcess(passphrase);
  }

  importWalletFromSeed(seed: string, passphrase?: string) {
    return this.startWalletProcess(passphrase, seed);
  }

  private async startWalletProcess(
    passphrase: string = 'walletpass',
    seed?: string
  ): Promise<{ success: true; message: string; seed?: string } | { success: false; error: string }> {
    const binaryPath = this.getBinaryPath();

    try {
      const networkConfig = getCurrentNetworkConfig();
      const networkDir = path.join(this.config.dataDir, networkConfig.dataSubdir);
      if (fs.existsSync(networkDir)) {
        fs.rmSync(networkDir, { recursive: true, force: true });
      }

      const walletDbPath = path.join(this.config.dataDir, 'wallet.db');
      if (fs.existsSync(walletDbPath)) {
        fs.unlinkSync(walletDbPath);
      }

      const isImport = !!seed;
      const walletConfig = {
        seed,
        privatepassphrase: passphrase,
        bday: isImport ? '1724644369' : undefined,
      };

      const walletConfigFile = writeSetupFile(this.config.dataDir, JSON.stringify(walletConfig, null, 2));
      const setupGeneration = setupFileGeneration(walletConfigFile);

      return new Promise<
        { success: true; message: string; seed?: string } | { success: false; error: string }
      >(resolve => {
        try {
          const args = this.getWalletArgs();

          args.push(`--createfromfile=${walletConfigFile}`);

          const childProcess = spawn(binaryPath, args, {
            stdio: isImport ? ['ignore', 'pipe', 'pipe'] : ['pipe', 'pipe', 'pipe'],
          });
          this.setupChild = childProcess;
          this.setupFile = walletConfigFile;

          let output = '';
          let errorOutput = '';
          let hasResolved = false;
          let extractedSeed = '';

          childProcess.stdout?.on('data', data => {
            const text = data.toString();
            output += text;

            if (!isImport) {
              // Match a 12-word BIP39 mnemonic on a single line.
              let seedMatch = text.match(/^([a-z]+(?: [a-z]+){11})$/m);

              if (seedMatch) {
                extractedSeed = seedMatch[1] ? seedMatch[1].trim() : seedMatch[0].trim();
              }
            }
          });

          childProcess.stderr?.on('data', data => {
            const text = data.toString();
            errorOutput += text;
          });

          const cleanup = () => {
            // Ignore a close that arrives after a retry has rewritten this path.
            removeSetupFile(walletConfigFile, setupGeneration);
          };

          childProcess.on('close', code => {
            if (this.setupChild === childProcess) {
              this.setupChild = null;
              this.setupFile = null;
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
            // A failed kill emits 'error' while the child is still alive. Wiping
            // here would publish zeros to a process that has not read the file.
            // Spawn failures already have an exit code; their close handler also
            // removes the file.
            if (childProcess.exitCode !== null || childProcess.signalCode !== null) {
              cleanup();
            }

            if (!hasResolved) {
              hasResolved = true;
              resolve({ success: false, error: (error as Error).message });
            }
          });

          setTimeout(() => {
            if (!hasResolved) {
              hasResolved = true;
              try {
                childProcess.kill('SIGTERM');
              } catch { }

              setTimeout(() => {
                if (childProcess.exitCode === null && childProcess.signalCode === null) {
                  try {
                    childProcess.kill('SIGKILL');
                  } catch { }
                }
              }, 2000);

              // Wipe only from the close handler, after the child has exited.
              resolve({
                success: false,
                error: `Wallet ${isImport ? 'import' : 'creation'} timed out after 30 seconds`,
              });
            }
          }, 30000);
        } catch (error) {
          removeSetupFile(walletConfigFile);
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

  async start() {
    if (this.isProcessRunning || this.process || this.isStarting) {
      return { success: false as const, message: 'Wallet is already running' };
    }

    const startGeneration = this.stopGeneration;
    this.isStarting = true;

    try {
      const binaryPath = this.getBinaryPath();

      if (!fs.existsSync(binaryPath)) {
        throw new Error(`Wallet binary not found at: ${binaryPath}`);
      }

      try {
        await this.killExistingWalletProcesses();
      } catch { }

      if (this.stopGeneration !== startGeneration) {
        throw new Error('Wallet start cancelled');
      }

      await new Promise<void>(resolve => {
        const finish = () => {
          clearTimeout(timer);
          if (this.cancelPreSpawnWait === finish) {
            this.cancelPreSpawnWait = null;
          }
          resolve();
        };
        const timer = setTimeout(finish, 500);
        this.cancelPreSpawnWait = finish;
      });

      if (this.stopGeneration !== startGeneration) {
        throw new Error('Wallet start cancelled');
      }

      return await new Promise<{ success: true; message: string }>((resolve, reject) => {
        try {
          const args = [...this.getWalletArgs()];

          const proc = spawn(binaryPath, args, {
            stdio: ['ignore', 'pipe', 'pipe'],
          });
          this.process = proc;

          let isResolved = false;
          let pollTimer: NodeJS.Timeout | null = null;
          let timeoutTimer: NodeJS.Timeout | null = null;

          proc.stdout?.on('data', data => {
            const output = data.toString();
            console.log(`### ${output}`);
          });

          proc.stderr?.on('data', data => {
            console.log(`error with data: ${data}`);
          });

          const cleanup = () => {
            if (pollTimer) {
              clearTimeout(pollTimer);
              pollTimer = null;
            }
            if (timeoutTimer) {
              clearTimeout(timeoutTimer);
              timeoutTimer = null;
            }
            if (this.cancelStartupPolling === cancelPolling) {
              this.cancelStartupPolling = null;
            }
          };

          const cancelPolling = (rejectStart: boolean) => {
            if (pollTimer) {
              clearTimeout(pollTimer);
              pollTimer = null;
            }
            if (rejectStart && !isResolved) {
              isResolved = true;
              cleanup();
              reject(new Error('Wallet start cancelled'));
            }
          };
          this.cancelStartupPolling = cancelPolling;

          const startPolling = () => {
            const maxWaitMs = 60000;
            const intervalMs = 1000;
            const startTime = Date.now();

            // Poll sequentially rather than with setInterval so a slow daemon cannot accumulate overlapping getBalance
            // requests and trip oyster's MaxPOSTClients=10 HTTP 429 throttle.
            const schedulePoll = () => {
              if (isResolved || this.stopGeneration !== startGeneration) {
                return;
              }
              pollTimer = setTimeout(async () => {
                pollTimer = null;
                if (isResolved || this.stopGeneration !== startGeneration) {
                  return;
                }

                const elapsed = Date.now() - startTime;

                try {
                  await this.walletService.getBalance('*', 0);
                  if (this.stopGeneration !== startGeneration || this.process !== proc) {
                    cancelPolling(true);
                    return;
                  }
                  if (!isResolved) {
                    isResolved = true;
                    this.isProcessRunning = true;
                    cleanup();
                    resolve({ success: true, message: 'Wallet started successfully' });
                  }
                } catch (e: any) {
                  if (this.stopGeneration !== startGeneration) {
                    return;
                  }
                  // Wallet not ready yet, keep trying
                  if (elapsed >= maxWaitMs && !isResolved) {
                    isResolved = true;
                    cleanup();
                    reject(
                      new Error(
                        `Timed out waiting for wallet to be ready: ${e?.message || 'Unknown error'}`
                      )
                    );
                    return;
                  }
                  schedulePoll();
                }
              }, intervalMs);
            };

            schedulePoll();

            timeoutTimer = setTimeout(() => {
              if (!isResolved) {
                isResolved = true;
                cleanup();
                reject(new Error('Timed out starting wallet'));
              }
            }, maxWaitMs + 5000);
          };

          startPolling();

          proc.on('error', error => {
            // Spawn errors do not emit 'exit', so clear the dead reference here.
            if (this.process === proc) {
              this.isProcessRunning = false;
              this.process = null;
            }
            if (!isResolved) {
              isResolved = true;
              cleanup();
              reject(new Error(`Failed to start wallet: ${error.message}`));
            }
          });

          proc.on('exit', () => {
            if (this.process === proc) {
              this.isProcessRunning = false;
              this.process = null;
            }
            if (!isResolved) {
              isResolved = true;
              cleanup();
              reject(new Error('Wallet process exited before it was ready'));
            }
          });
        } catch (error) {
          reject(error);
        }
      });
    } finally {
      this.isStarting = false;
      this.cancelPreSpawnWait = null;
    }
  }

  async stopSetupChild(): Promise<void> {
    const child = this.setupChild;
    if (!child || child.exitCode !== null || child.signalCode !== null) {
      this.setupChild = null;
      this.setupFile = null;
      return;
    }

    const file = this.setupFile;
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
        if (giveUp && file && child.exitCode === null && child.signalCode === null) {
          // Quit is proceeding and the child is still alive. Drop the path so
          // will-quit does not zero a file oyster may still read.
          untrackSetupFile(file);
        }
        if (this.setupChild === child) {
          this.setupChild = null;
          this.setupFile = null;
        }
        resolve();
      };

      child.once('close', () => finish(false));
      killTimer = setTimeout(() => {
        if (child.exitCode === null && child.signalCode === null) {
          try {
            child.kill('SIGKILL');
          } catch { }
        }
      }, 2000);
      giveUpTimer = setTimeout(() => finish(true), 5000);
      try {
        child.kill('SIGTERM');
      } catch { }
    });
  }

  stop(options: { force?: boolean } = {}): Promise<void> {
    this.stopGeneration++;
    this.cancelPreSpawnWait?.();
    this.cancelStartupPolling?.(false);

    // A process that is still starting up has to be stopped too, or it outlives the app and keeps the wallet files and
    // the RPC port.
    const proc = this.process;
    if (!proc) {
      return Promise.resolve();
    }

    // Coalesce concurrent callers onto one shutdown; once the first call delivers `stop`, oyster closes its RPC port
    // while flushing, so a second caller would see ECONNREFUSED and escalate straight to SIGKILL.
    if (this.stopping?.proc === proc) {
      return this.stopping.promise;
    }

    const stopTimeoutMs = options.force ? FORCE_STOP_TIMEOUT_MS : STOP_TIMEOUT_MS;
    const promise = (async () => {
      const exited = await shutdownProcess(proc, {
        requestStop: signal => this.walletService.stopDaemon(stopTimeoutMs, signal),
        stopTimeoutMs,
        signalTimeoutMs: SIGNAL_TIMEOUT_MS,
        // A termination request would meet the same slow shutdown as the stop request.
        skipTerminate: options.force,
      });
      if (!exited) {
        console.warn(`Wallet process ${proc.pid} did not exit`);
        // Unblock a start() still waiting for 'exit' if the child survived SIGKILL.
        this.cancelStartupPolling?.(true);
      }
    })().finally(() => {
      if (this.stopping?.proc === proc) {
        this.stopping = null;
      }
    });

    this.stopping = { proc, promise };
    return promise;
  }

  async killExistingWalletProcesses() {
    if (process.platform === 'win32') {
      // TODO Or: Reap orphaned oyster processes on Windows (e.g. Job Object or port-owner lookup) once verified on native Windows.
      return;
    }

    const rpcPort = getCurrentNetworkConfig().rpcPort;
    const pids = await new Promise<number[]>(resolve => {
      let lsofProcess: ChildProcess;
      try {
        lsofProcess = spawn('lsof', ['-i', `:${rpcPort}`], { stdio: 'pipe' });
      } catch {
        resolve([]);
        return;
      }
      let output = '';

      lsofProcess.stdout?.on('data', data => {
        output += data.toString();
      });

      lsofProcess.once('close', code => {
        // The shipped daemon binary is named `oyster-<platform>-<arch>`, which
        // lsof reports (truncated) as `oyster-...` in its COMMAND column. Match on 'oyster'.
        if (code !== 0 || !output.includes('oyster')) {
          resolve([]);
          return;
        }

        const found: number[] = [];
        for (const line of output.split('\n')) {
          if (line.includes('oyster')) {
            const parts = line.trim().split(/\s+/);
            const pid = Number(parts[1]);
            if (Number.isInteger(pid) && pid > 0) {
              found.push(pid);
            }
          }
        }
        resolve(found);
      });

      lsofProcess.once('error', () => {
        resolve([]);
      });
    });

    if (pids.length > 0) {
      await terminatePids(pids, SIGNAL_TIMEOUT_MS);
    }
  }
}

export { WalletProcess };
export type { WalletProcessConfig };
