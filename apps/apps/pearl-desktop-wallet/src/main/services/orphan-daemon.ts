import {spawn} from 'child_process';
import {join} from 'path';

const PS_TIMEOUT_MS = 5_000;

interface TerminateOptions {
  timeoutMs: number;
  pollMs?: number;
  kill?: (pid: number, signal: NodeJS.Signals | 0) => unknown;
  sleep?: (ms: number) => Promise<void>;
}

// Paths may contain spaces, so match on the whole command string rather than on split arguments.
function parseOrphanDaemons(psOutput: string, binaryPath: string, dataDir: string, ours: number[]): number[] {
  const pids: number[] = [];
  for (const line of psOutput.split('\n')) {
    const match = /^\s*(\d+)\s+(.*)$/.exec(line);
    if (!match) continue;
    const pid = Number(match[1]);
    const command = match[2];
    if (!command.startsWith(`${binaryPath} `) || ours.includes(pid) || pid === process.pid) continue;
    // The wallet name itself can end in ' --testnet2'. Require the
    // paired config or setup path to be inside the same directory.
    const args = command.slice(binaryPath.length);
    const flag = ' --appdata=' + dataDir;
    const directory = join(dataDir, '/');
    if (
      args.endsWith(flag) ||
      args.includes(flag + ' --configfile=' + directory) ||
      args.includes(flag + ' --testnet2 --configfile=' + directory) ||
      args.includes(flag + ' --createfromfile=' + directory)
    ) {
      pids.push(pid);
    }
  }
  return pids;
}

function findOrphanDaemons(binaryPath: string, dataDir: string, ours: number[]): Promise<number[]> {
  if (process.platform === 'win32') {
    return Promise.resolve([]);
  }
  return new Promise(resolve => {
    try {
      const ps = spawn('ps', ['-A', '-ww', '-o', 'pid=,args='], {stdio: 'pipe', timeout: PS_TIMEOUT_MS});
      let output = '';
      ps.stdout?.on('data', data => {
        output += data.toString();
      });
      ps.on('close', code => resolve(code === 0 ? parseOrphanDaemons(output, binaryPath, dataDir, ours) : []));
      ps.on('error', () => resolve([]));
    } catch {
      resolve([]);
    }
  });
}

// A process that is gone (ESRCH) or not ours to signal (EPERM) is not waited for.
function isAlive(kill: NonNullable<TerminateOptions['kill']>, pid: number): boolean {
  try {
    kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function terminateProcesses(pids: number[], options: TerminateOptions): Promise<void> {
  const {
    timeoutMs,
    pollMs = 50,
    kill = (pid, signal) => process.kill(pid, signal),
    sleep = ms => new Promise<void>(resolve => setTimeout(resolve, ms)),
  } = options;
  try {
    let alive = pids;
    for (const signal of ['SIGTERM', 'SIGKILL'] as const) {
      alive = alive.filter(pid => isAlive(kill, pid));
      if (alive.length === 0) return;
      console.warn(`Sending ${signal} to orphaned wallet process(es) ${alive.join(', ')}`);
      for (const pid of alive) {
        try {
          kill(pid, signal);
        } catch {}
      }
      alive = alive.filter(pid => isAlive(kill, pid));
      for (let waited = 0; alive.length > 0 && waited < timeoutMs; waited += pollMs) {
        await sleep(pollMs);
        alive = alive.filter(pid => isAlive(kill, pid));
      }
    }
    if (alive.length > 0) {
      console.warn(`Orphaned wallet process(es) ${alive.join(', ')} did not exit`);
    }
  } catch (error) {
    console.warn(`Could not terminate orphaned wallet processes: ${error instanceof Error ? error.message : error}`);
  }
}

export {findOrphanDaemons, parseOrphanDaemons, terminateProcesses};
