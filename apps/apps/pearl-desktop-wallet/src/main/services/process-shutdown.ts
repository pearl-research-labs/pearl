import type {ChildProcess} from 'child_process';

interface ShutdownOptions {
  // Asks the process to exit by itself; aborted if the process exits or stopTimeoutMs elapses first.
  requestStop: (signal?: AbortSignal) => Promise<unknown>;
  stopTimeoutMs: number;
  // Bounds each OS-level fallback stage (termination request, then kill).
  signalTimeoutMs: number;
  // For callers that can't wait for a process that is slow to exit.
  skipTerminate?: boolean;
}

type StageResult = 'exited' | 'delivered' | 'failed';
type SignalResult = 'sent' | 'missing' | 'error';

// Give libuv a brief beat to deliver an in-flight SIGCHLD 'exit' event when kill() returns false (UV_ESRCH).
const EXIT_DELIVERY_GRACE_MS = 50;

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function hasExited(proc: ChildProcess): boolean {
  return proc.exitCode != null || proc.signalCode != null;
}

function waitForExit(proc: ChildProcess, timeoutMs: number): Promise<boolean> {
  if (hasExited(proc)) {
    return Promise.resolve(true);
  }

  return new Promise<boolean>(resolve => {
    const onExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    const timer = setTimeout(
      () => {
        proc.off('exit', onExit);
        resolve(false);
      },
      Math.max(timeoutMs, 0)
    );
    proc.once('exit', onExit);
  });
}

// Race the stop RPC against child exit and stopTimeoutMs so a wedged socket cannot outlast the stop budget or keep
// waiting after the child has already died.
function deliverStop(proc: ChildProcess, options: ShutdownOptions): Promise<StageResult> {
  if (hasExited(proc)) {
    return Promise.resolve('exited');
  }

  const controller = new AbortController();
  let request: Promise<unknown>;
  try {
    request = Promise.resolve(options.requestStop(controller.signal));
  } catch (error) {
    console.warn(`Could not ask process ${proc.pid} to stop: ${errorMessage(error)}`);
    return Promise.resolve('failed');
  }

  if (hasExited(proc)) {
    controller.abort();
    request.catch(() => {});
    return Promise.resolve('exited');
  }

  return new Promise<StageResult>(resolve => {
    let settled = false;
    const finish = (result: StageResult, abortRequest: boolean) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      proc.off('exit', onExit);
      if (abortRequest) {
        controller.abort();
      }
      resolve(result);
    };

    const onExit = () => finish('exited', true);
    const timer = setTimeout(
      () => {
        console.warn(`Timed out asking process ${proc.pid} to stop after ${options.stopTimeoutMs}ms`);
        finish('failed', true);
      },
      Math.max(options.stopTimeoutMs, 0)
    );

    proc.once('exit', onExit);

    // Always consume rejections so a late RPC failure after exit or timeout cannot surface as unhandled.
    request.then(
      () => finish(hasExited(proc) ? 'exited' : 'delivered', false),
      error => {
        if (!settled) {
          console.warn(`Could not ask process ${proc.pid} to stop: ${errorMessage(error)}`);
        }
        finish('failed', false);
      }
    );
  });
}

// Distinguish an actual kill error (e.g. EPERM, which emits 'error' synchronously or throws) from a silent false
// return (UV_ESRCH when the kernel process exited right before SIGCHLD was processed).
function sendSignal(proc: ChildProcess, signal: NodeJS.Signals): SignalResult {
  if (hasExited(proc)) {
    return 'missing';
  }
  let errored = false;
  const onError = () => {
    errored = true;
  };
  proc.once('error', onError);
  try {
    const sent = proc.kill(signal);
    if (sent) {
      return 'sent';
    }
    return errored ? 'error' : 'missing';
  } catch (error) {
    console.warn(`Failed to send ${signal} to process ${proc.pid}: ${errorMessage(error)}`);
    return 'error';
  } finally {
    proc.off('error', onError);
  }
}

// On Windows every child-handle signal is TerminateProcess and taskkill without /F cannot close a hidden console
// daemon (and can close conhost while exiting 1, risking TerminateProcess mid-flush), so Windows escalates directly
// from authenticated RPC stop to SIGKILL. Resolves true once the process has exited.
async function shutdownProcess(proc: ChildProcess, options: ShutdownOptions): Promise<boolean> {
  if (proc.pid === undefined || hasExited(proc)) {
    return true;
  }

  const stopResult = await deliverStop(proc, options);
  if (stopResult === 'exited' || hasExited(proc)) {
    return true;
  }
  // Start the post-acceptance flush wait after delivery so slow RPC round-trips do not eat the flush budget.
  if (stopResult === 'delivered' && (await waitForExit(proc, options.stopTimeoutMs))) {
    return true;
  }

  // Re-check before signalling so we do not signal a child whose exit was already observed.
  if (hasExited(proc)) {
    return true;
  }

  if (!options.skipTerminate && process.platform !== 'win32') {
    const termResult = sendSignal(proc, 'SIGTERM');
    if (hasExited(proc)) {
      return true;
    }
    if (termResult === 'sent' && (await waitForExit(proc, options.signalTimeoutMs))) {
      return true;
    }
    if (
      termResult === 'missing' &&
      (await waitForExit(proc, Math.min(options.signalTimeoutMs, EXIT_DELIVERY_GRACE_MS)))
    ) {
      return true;
    }
  }

  if (hasExited(proc)) {
    return true;
  }

  console.warn(`Process ${proc.pid} is still running, killing it`);
  const killResult = sendSignal(proc, 'SIGKILL');
  if (hasExited(proc)) {
    return true;
  }
  if (killResult === 'sent') {
    return waitForExit(proc, options.signalTimeoutMs);
  }
  if (killResult === 'missing') {
    return waitForExit(proc, Math.min(options.signalTimeoutMs, EXIT_DELIVERY_GRACE_MS));
  }
  return hasExited(proc);
}

// Stray daemons found on the RPC port have no ChildProcess handle or known RPC credentials, so request graceful
// shutdown with SIGTERM and only escalate surviving PIDs to SIGKILL after timeoutMs.
async function terminatePids(
  pids: number[],
  timeoutMs: number,
  pollMs: number = 100,
  signal?: AbortSignal
): Promise<void> {
  if (signal?.aborted) {
    return;
  }

  const uniquePids = Array.from(new Set(pids.filter(pid => Number.isInteger(pid) && pid > 0 && pid !== process.pid)));
  if (uniquePids.length === 0) {
    return;
  }

  const isAlive = (pid: number): boolean => {
    try {
      process.kill(pid, 0);
      return true;
    } catch (error) {
      // EPERM means the process still exists under another user; ESRCH means it is gone.
      return (error as NodeJS.ErrnoException).code === 'EPERM';
    }
  };

  const signalled: number[] = [];
  for (const pid of uniquePids) {
    try {
      process.kill(pid, 'SIGTERM');
      signalled.push(pid);
    } catch (error) {
      // Drop ESRCH (already gone) and EPERM/other errors (not killable by this user) so startup does not stall
      // polling or try SIGKILL on a process we do not own.
      if ((error as NodeJS.ErrnoException).code !== 'ESRCH') {
        console.warn(`Failed to send SIGTERM to process ${pid}: ${errorMessage(error)}`);
      }
    }
  }
  if (signalled.length === 0 || signal?.aborted) {
    return;
  }

  const waitStep = (ms: number): Promise<void> =>
    new Promise(resolve => {
      if (signal?.aborted) {
        resolve();
        return;
      }
      const onAbort = () => {
        clearTimeout(timer);
        resolve();
      };
      const timer = setTimeout(() => {
        signal?.removeEventListener('abort', onAbort);
        resolve();
      }, ms);
      signal?.addEventListener('abort', onAbort, {once: true});
    });

  const deadline = Date.now() + Math.max(timeoutMs, 0);
  while (!signal?.aborted && signalled.some(isAlive) && Date.now() < deadline) {
    await waitStep(Math.min(pollMs, Math.max(deadline - Date.now(), 1)));
  }
  if (signal?.aborted) {
    return;
  }

  const survivors = signalled.filter(isAlive);
  if (survivors.length > 0) {
    console.warn(`Processes ${survivors.join(', ')} did not exit after SIGTERM, killing them`);
    for (const pid of survivors) {
      try {
        process.kill(pid, 'SIGKILL');
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ESRCH') {
          console.warn(`Failed to send SIGKILL to process ${pid}: ${errorMessage(error)}`);
        }
      }
    }
  }
}

export {shutdownProcess, terminatePids};
export type {ShutdownOptions};
