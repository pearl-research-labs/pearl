import type {ChildProcess} from 'child_process';

interface ShutdownOptions {
  requestStop: () => Promise<unknown>;
  stopTimeoutMs: number;
  signalTimeoutMs: number;
  // Skip SIGTERM when the process cannot respond promptly to a second graceful signal.
  skipTerminate?: boolean;
}

function hasExited(proc: ChildProcess): boolean {
  return proc.exitCode !== null || proc.signalCode !== null;
}

function waitForExit(proc: ChildProcess, timeoutMs: number): Promise<boolean> {
  if (hasExited(proc)) {
    return Promise.resolve(true);
  }
  if (timeoutMs <= 0) {
    return Promise.resolve(false);
  }

  return new Promise<boolean>(resolve => {
    const onExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    const timer = setTimeout(() => {
      proc.off('exit', onExit);
      resolve(false);
    }, timeoutMs);
    proc.once('exit', onExit);
  });
}

function requestGracefulStop(
  proc: ChildProcess,
  requestStop: () => Promise<unknown>,
  timeoutMs: number
): Promise<'exited' | 'delivered' | 'failed'> {
  if (hasExited(proc)) {
    return Promise.resolve('exited');
  }
  if (timeoutMs <= 0) {
    return Promise.resolve('failed');
  }

  return new Promise<'exited' | 'delivered' | 'failed'>(resolve => {
    let settled = false;
    const finish = (outcome: 'exited' | 'delivered' | 'failed') => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      proc.off('exit', onExit);
      resolve(outcome);
    };
    const onExit = () => finish('exited');
    const timer = setTimeout(() => {
      console.warn(`Timed out asking process ${proc.pid} to stop after ${timeoutMs}ms`);
      finish('failed');
    }, timeoutMs);
    proc.once('exit', onExit);

    void Promise.resolve()
      .then(requestStop)
      .then(
        () => finish('delivered'),
        error => {
          if (!settled && !hasExited(proc)) {
            console.warn(`Could not ask process ${proc.pid} to stop: ${error instanceof Error ? error.message : error}`);
          }
          finish(hasExited(proc) ? 'exited' : 'failed');
        }
      );
  });
}

// On Windows ChildProcess.kill() is always TerminateProcess, so only the RPC stop stage is graceful there.
async function shutdownProcess(proc: ChildProcess, options: ShutdownOptions): Promise<boolean> {
  if (proc.pid === undefined || hasExited(proc)) {
    return true;
  }

  const stopDeadline = Date.now() + options.stopTimeoutMs;
  const stopOutcome = await requestGracefulStop(proc, options.requestStop, options.stopTimeoutMs);
  if (stopOutcome === 'exited') {
    return true;
  }
  if (stopOutcome === 'delivered' && (await waitForExit(proc, stopDeadline - Date.now()))) {
    return true;
  }
  if (hasExited(proc)) {
    return true;
  }

  if (!options.skipTerminate && process.platform !== 'win32') {
    const sent = proc.kill('SIGTERM');
    if (await waitForExit(proc, sent ? options.signalTimeoutMs : 0)) {
      return true;
    }
  }

  console.warn(`Process ${proc.pid} is still running, killing it`);
  proc.kill('SIGKILL');
  return waitForExit(proc, options.signalTimeoutMs);
}

export {shutdownProcess};
export type {ShutdownOptions};
