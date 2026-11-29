import { spawn, ChildProcess } from 'child_process';
import { join } from 'path';
import { app } from 'electron';
import fs from 'fs';
import path from 'path';
import { WalletService } from './wallet-service/wallet-service';
import { getCurrentNetworkConfig } from '../config/network-config';
import { removeSetupFile, setupFileGeneration, untrackSetupFile, writeSetupFile } from './setup-file';
import { shutdownProcess, terminatePids } from './process-shutdown';

// Gives oyster time to flush bbolt and header state on normal shutdown before falling back to OS signals.
const STOP_TIMEOUT_MS = 10_000;
// Keep force-stop grace short so the UI stays responsive when a daemon is stuck; prompt shutdown during recovery
// depends on the daemon aborting scans on stop rather than waiting out a long desktop timeout.
const FORCE_STOP_TIMEOUT_MS = 2_000;
// Bounds each Unix signal stage and lsof probe so stop and startup cannot hang on a wedged process.
const SIGNAL_TIMEOUT_MS = 5_000;
const LSOF_TIMEOUT_MS = SIGNAL_TIMEOUT_MS;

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

// Linux truncates /proc/<pid>/comm to 15 chars (macOS lsof -F c emits up to 31 chars). Require at least a 9-char prefix
// of the shipped daemon binary name so standalone `oyster` or `oystercli` cannot match.
function isDaemonCommand(command: string, binaryName: string): boolean {
  const minLen = Math.min(binaryName.length, 9);
  return command.length >= minLen && binaryName.startsWith(command);
}

// Fail closed on incomplete `lsof -F pcu` records so only same-UID processes whose command matches the shipped daemon
// binary name on the listening port are eligible for cleanup.
function parseLsofListeningDaemonPids(
  output: string,
  binaryName: string,
  expectedUid: number,
  selfPid: number
): number[] {
  const found: number[] = [];
  let pid: number | null = null;
  let command: string | null = null;
  let uid: number | null = null;

  const flush = () => {
    if (
      pid !== null &&
      pid !== selfPid &&
      command !== null &&
      uid === expectedUid &&
      isDaemonCommand(command, binaryName)
    ) {
      found.push(pid);
    }
  };

  for (const rawLine of output.split(/\r?\n/)) {
    if (!rawLine) {
      continue;
    }
    const field = rawLine[0];
    const value = rawLine.slice(1);
    if (field === 'p') {
      flush();
      const parsed = /^\d+$/.test(value) ? Number(value) : NaN;
      pid = Number.isInteger(parsed) && parsed > 0 ? parsed : null;
      command = null;
      uid = null;
    } else if (field === 'c') {
      command = value;
    } else if (field === 'u') {
      const parsed = /^\d+$/.test(value) ? Number(value) : NaN;
      uid = Number.isInteger(parsed) && parsed >= 0 ? parsed : null;
    }
  }
  flush();

  return Array.from(new Set(found));
}

interface WalletProcessConfig {
  dataDir: string;
  rpcUser: string;
  rpcPassword: string;
  peerAddress?: string;
  peerPort?: number;
}

interface WalletProcessTimings {
  preSpawnDelayMs?: number;
  pollIntervalMs?: number;
  lsofTimeoutMs?: number;
  signalTimeoutMs?: number;
  setupTimeoutMs?: number;
  setupKillTimeoutMs?: number;
  setupGiveUpTimeoutMs?: number;
}

class WalletProcess {
  private process: ChildProcess | null = null;
  private stopping: { proc: ChildProcess; promise: Promise<void> } | null = null;
  private abandonedProcess: ChildProcess | null = null;
  // Incremented on every stop() so an in-flight start() aborts instead of spawning an orphaned daemon.
  private stopGeneration = 0;
  private activeStartToken = 0;
  private isStarting = false;
  private preSpawnAbort: AbortController | null = null;
  private preSpawnDone: Promise<void> | null = null;
  private cancelStartupPolling: ((rejectStart: boolean) => void) | null = null;
  private setupChild: ChildProcess | null = null;
  private setupFile: string | null = null;
  private cancelSetup: (() => void) | null = null;
  private stoppingSetup: { child: ChildProcess; promise: Promise<void> } | null = null;
  private isProcessRunning = false;
  private walletPassphrase: string = 'walletpass'; // Default passphrase - Don't delete this line. It's used to create the wallet.
  private readonly timings: Required<WalletProcessTimings>;

  constructor(
    private readonly config: WalletProcessConfig,
    private readonly walletService: WalletService,
    timings: WalletProcessTimings = {}
  ) {
    this.timings = {
      preSpawnDelayMs: timings.preSpawnDelayMs ?? 500,
      pollIntervalMs: timings.pollIntervalMs ?? 1000,
      lsofTimeoutMs: timings.lsofTimeoutMs ?? LSOF_TIMEOUT_MS,
      signalTimeoutMs: timings.signalTimeoutMs ?? SIGNAL_TIMEOUT_MS,
      setupTimeoutMs: timings.setupTimeoutMs ?? 30_000,
      setupKillTimeoutMs: timings.setupKillTimeoutMs ?? 2_000,
      setupGiveUpTimeoutMs: timings.setupGiveUpTimeoutMs ?? 5_000,
    };
  }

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
            // Hide the console window on Windows so the console-subsystem binary does not flash a conhost window.
            windowsHide: true,
          });
          this.setupChild = childProcess;
          this.setupFile = walletConfigFile;

          let output = '';
          let errorOutput = '';
          let hasResolved = false;
          let extractedSeed = '';
          let killTimer: NodeJS.Timeout | undefined;
          const setupTimer = setTimeout(() => {
            if (!hasResolved) {
              hasResolved = true;
              if (this.cancelSetup === cancelSetup) {
                this.cancelSetup = null;
              }
              try {
                childProcess.kill('SIGTERM');
              } catch { }

              killTimer = setTimeout(() => {
                if (childProcess.exitCode === null && childProcess.signalCode === null) {
                  try {
                    childProcess.kill('SIGKILL');
                  } catch { }
                }
              }, this.timings.setupKillTimeoutMs);

              // Wipe only from the close handler, after the child has exited.
              resolve({
                success: false,
                error: `Wallet ${isImport ? 'import' : 'creation'} timed out after 30 seconds`,
              });
            }
          }, this.timings.setupTimeoutMs);

          const cancelSetup = () => {
            if (this.cancelSetup === cancelSetup) {
              this.cancelSetup = null;
            }
            if (!hasResolved) {
              hasResolved = true;
              clearTimeout(setupTimer);
              clearTimeout(killTimer);
              resolve({
                success: false,
                error: 'Wallet setup cancelled',
              });
            }
          };
          this.cancelSetup = cancelSetup;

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
            clearTimeout(setupTimer);
            clearTimeout(killTimer);
            if (this.setupChild === childProcess) {
              this.setupChild = null;
              this.setupFile = null;
            }
            if (this.cancelSetup === cancelSetup) {
              this.cancelSetup = null;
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
              clearTimeout(setupTimer);
              clearTimeout(killTimer);
              if (this.setupChild === childProcess) {
                this.setupChild = null;
                this.setupFile = null;
              }
              if (this.cancelSetup === cancelSetup) {
                this.cancelSetup = null;
              }
              cleanup();
            }

            if (!hasResolved) {
              hasResolved = true;
              clearTimeout(setupTimer);
              if (this.cancelSetup === cancelSetup) {
                this.cancelSetup = null;
              }
              resolve({ success: false, error: (error as Error).message });
            }
          });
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
    const startToken = ++this.activeStartToken;
    this.isStarting = true;

    const preSpawnAbort = new AbortController();
    this.preSpawnAbort = preSpawnAbort;
    let resolvePreSpawn!: () => void;
    const preSpawnDone = new Promise<void>(resolve => {
      resolvePreSpawn = resolve;
    });
    this.preSpawnDone = preSpawnDone;

    const finishPreSpawn = () => {
      if (this.preSpawnAbort === preSpawnAbort) {
        this.preSpawnAbort = null;
      }
      if (this.preSpawnDone === preSpawnDone) {
        this.preSpawnDone = null;
      }
      resolvePreSpawn();
    };

    try {
      const binaryPath = this.getBinaryPath();

      if (!fs.existsSync(binaryPath)) {
        throw new Error(`Wallet binary not found at: ${binaryPath}`);
      }

      try {
        await this.killExistingWalletProcesses(startGeneration, preSpawnAbort.signal);
      } catch { }

      if (this.stopGeneration !== startGeneration || preSpawnAbort.signal.aborted) {
        throw new Error('Wallet start cancelled');
      }

      if (this.timings.preSpawnDelayMs > 0) {
        await new Promise<void>(resolve => {
          if (preSpawnAbort.signal.aborted) {
            resolve();
            return;
          }
          const onAbort = () => {
            clearTimeout(timer);
            resolve();
          };
          const timer = setTimeout(() => {
            preSpawnAbort.signal.removeEventListener('abort', onAbort);
            resolve();
          }, this.timings.preSpawnDelayMs);
          preSpawnAbort.signal.addEventListener('abort', onAbort, { once: true });
        });
      }

      if (this.stopGeneration !== startGeneration || preSpawnAbort.signal.aborted) {
        throw new Error('Wallet start cancelled');
      }

      return await new Promise<{ success: true; message: string }>((resolve, reject) => {
        try {
          const args = [...this.getWalletArgs()];

          const proc = spawn(binaryPath, args, {
            stdio: ['ignore', 'pipe', 'pipe'],
            // Hide the console window on Windows so the console-subsystem daemon runs without creating conhost.
            windowsHide: true,
          });
          this.process = proc;
          if (this.activeStartToken === startToken) {
            this.isStarting = false;
          }
          // Once the child handle is stored, stop() tracks proc directly instead of pre-spawn cleanup.
          finishPreSpawn();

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
            const intervalMs = this.timings.pollIntervalMs;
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
                } catch (e: unknown) {
                  if (this.stopGeneration !== startGeneration) {
                    return;
                  }
                  // Wallet not ready yet, keep trying
                  if (elapsed >= maxWaitMs && !isResolved) {
                    isResolved = true;
                    cleanup();
                    const detail = e instanceof Error ? e.message : 'Unknown error';
                    reject(new Error(`Timed out waiting for wallet to be ready: ${detail}`));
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
            const exited = proc.pid === undefined || proc.exitCode !== null || proc.signalCode !== null;
            if (!exited) {
              // A failed kill() emits 'error' while the child is still alive; keep the reference so stop() can still track it.
              console.warn(`Wallet process ${proc.pid} error: ${error.message}`);
              return;
            }
            // Spawn errors do not emit 'exit', so clear the dead reference here.
            if (this.process === proc) {
              this.isProcessRunning = false;
              this.process = null;
            }
            if (this.abandonedProcess === proc) {
              this.abandonedProcess = null;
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
            if (this.abandonedProcess === proc) {
              this.abandonedProcess = null;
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
      if (this.activeStartToken === startToken) {
        this.isStarting = false;
      }
      // Resolve after clearing isStarting so callers awaiting stop() can call start() immediately.
      finishPreSpawn();
    }
  }

  stopSetupChild(): Promise<void> {
    const child = this.setupChild;
    if (!child) {
      return Promise.resolve();
    }
    if (this.stoppingSetup?.child === child) {
      return this.stoppingSetup.promise;
    }
    if (child.exitCode !== null || child.signalCode !== null) {
      this.setupChild = null;
      this.setupFile = null;
      this.cancelSetup?.();
      return Promise.resolve();
    }

    const file = this.setupFile;
    const promise = new Promise<void>(resolve => {
      let settled = false;
      let killTimer: NodeJS.Timeout | undefined;
      let giveUpTimer: NodeJS.Timeout | undefined;
      const onClose = () => finish(false);
      const finish = (giveUp: boolean) => {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(killTimer);
        clearTimeout(giveUpTimer);
        child.off('close', onClose);
        if (giveUp && file && child.exitCode === null && child.signalCode === null) {
          // Quit is proceeding and the child is still alive. Drop the path so
          // will-quit does not zero a file oyster may still read.
          untrackSetupFile(file);
        }
        if (this.setupChild === child) {
          this.setupChild = null;
          this.setupFile = null;
        }
        if (giveUp) {
          // Unblock create/import immediately at the give-up bound instead of waiting out the 30s setupTimer.
          this.cancelSetup?.();
        }
        resolve();
      };

      child.once('close', onClose);
      killTimer = setTimeout(() => {
        if (child.exitCode === null && child.signalCode === null) {
          try {
            child.kill('SIGKILL');
          } catch { }
        }
      }, this.timings.setupKillTimeoutMs);
      giveUpTimer = setTimeout(() => finish(true), this.timings.setupGiveUpTimeoutMs);
      try {
        child.kill('SIGTERM');
      } catch { }
    }).finally(() => {
      if (this.stoppingSetup?.child === child) {
        this.stoppingSetup = null;
      }
    });

    this.stoppingSetup = { child, promise };
    return promise;
  }

  stop(options: { force?: boolean } = {}): Promise<void> {
    this.stopGeneration++;
    this.preSpawnAbort?.abort();
    this.cancelStartupPolling?.(false);

    // A process that is still starting up has to be stopped too, or it outlives the app and keeps the wallet files and
    // the RPC port.
    const proc = this.process;
    if (!proc) {
      // Wait for cancelled pre-spawn cleanup to unwind so isStarting is cleared before stop() resolves.
      return this.preSpawnDone ?? Promise.resolve();
    }

    // Coalesce concurrent callers onto one shutdown; once the first call delivers `stop`, oyster closes its RPC port
    // while flushing, so a second caller would see ECONNREFUSED and escalate straight to SIGKILL.
    if (this.stopping?.proc === proc) {
      return this.stopping.promise;
    }
    // Do not run a second full shutdown sequence against a child that already survived SIGKILL.
    if (this.abandonedProcess === proc) {
      return Promise.resolve();
    }

    const stopTimeoutMs = options.force ? FORCE_STOP_TIMEOUT_MS : STOP_TIMEOUT_MS;
    const promise = (async () => {
      const exited = await shutdownProcess(proc, {
        requestStop: signal => this.walletService.stopDaemon(stopTimeoutMs, signal),
        stopTimeoutMs,
        signalTimeoutMs: this.timings.signalTimeoutMs,
        // A termination request would meet the same slow shutdown as the stop request.
        skipTerminate: options.force,
      });
      if (!exited) {
        console.warn(`Wallet process ${proc.pid} did not exit`);
        this.abandonedProcess = proc;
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

  async killExistingWalletProcesses(startGeneration?: number, signal?: AbortSignal) {
    if (process.platform === 'win32' || signal?.aborted) {
      // TODO Or: Reap orphaned oyster processes on Windows (e.g. Job Object or port-owner lookup) once verified on native Windows.
      return;
    }

    // Refuse to reap if we cannot identify the platform daemon binary or establish current-user ownership.
    const binaryName = binaryNameMap[process.platform]?.[process.arch];
    const currentUid = typeof process.getuid === 'function' ? process.getuid() : null;
    if (!binaryName || currentUid === null) {
      return;
    }

    const rpcPort = getCurrentNetworkConfig().rpcPort;
    const pids = await new Promise<number[]>(resolve => {
      let lsofProcess: ChildProcess;
      try {
        lsofProcess = spawn('lsof', ['-nP', `-iTCP:${rpcPort}`, '-sTCP:LISTEN', '-F', 'pcu'], {
          stdio: ['ignore', 'pipe', 'ignore'],
        });
      } catch {
        resolve([]);
        return;
      }

      let settled = false;
      let output = '';

      const stopLsof = () => {
        if (typeof lsofProcess.kill === 'function' && lsofProcess.exitCode == null && lsofProcess.signalCode == null) {
          lsofProcess.once('error', () => {});
          try {
            lsofProcess.kill('SIGKILL');
          } catch { }
        }
      };

      const finish = (result: number[], killHelper: boolean) => {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        lsofProcess.off('close', onClose);
        lsofProcess.off('error', onError);
        if (killHelper) {
          stopLsof();
        }
        resolve(result);
      };

      const onAbort = () => finish([], true);
      const onError = () => finish([], false);
      const onClose = (code: number | null) => {
        if (code !== 0 || signal?.aborted) {
          finish([], false);
          return;
        }
        finish(parseLsofListeningDaemonPids(output, binaryName, currentUid, process.pid), false);
      };

      const timer = setTimeout(() => {
        console.warn(`Timed out checking port ${rpcPort} with lsof after ${this.timings.lsofTimeoutMs}ms`);
        finish([], true);
      }, this.timings.lsofTimeoutMs);

      lsofProcess.stdout?.on('data', data => {
        output += data.toString();
      });
      lsofProcess.once('close', onClose);
      lsofProcess.once('error', onError);
      signal?.addEventListener('abort', onAbort, { once: true });
      if (signal?.aborted) {
        onAbort();
      }
    });

    if (
      pids.length === 0 ||
      signal?.aborted ||
      (startGeneration !== undefined && this.stopGeneration !== startGeneration)
    ) {
      return;
    }

    await terminatePids(pids, this.timings.signalTimeoutMs, undefined, signal);
  }
}

export { WalletProcess, parseLsofListeningDaemonPids };
export type { WalletProcessConfig, WalletProcessTimings };
