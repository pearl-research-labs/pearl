import {spawn} from 'child_process';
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

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function hasExited(proc: ChildProcess): boolean {
  return proc.exitCode != null || proc.signalCode != null;
}

// Re-check identity and liveness before every OS-level escalation so a reused PID or stale handle is never signalled.
function isSameLiveProcess(proc: ChildProcess, pid: number): boolean {
  return proc.pid === pid && !hasExited(proc);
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
function deliverStop(proc: ChildProcess, pid: number, options: ShutdownOptions): Promise<StageResult> {
  if (!isSameLiveProcess(proc, pid)) {
    return Promise.resolve('exited');
  }

  const controller = new AbortController();
  let request: Promise<unknown>;
  try {
    request = Promise.resolve(options.requestStop(controller.signal));
  } catch (error) {
    console.warn(`Could not ask process ${pid} to stop: ${errorMessage(error)}`);
    return Promise.resolve('failed');
  }

  if (!isSameLiveProcess(proc, pid)) {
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
        console.warn(`Timed out asking process ${pid} to stop after ${options.stopTimeoutMs}ms`);
        finish('failed', true);
      },
      Math.max(options.stopTimeoutMs, 0)
    );

    proc.once('exit', onExit);

    // Always consume rejections so a late RPC failure after exit or timeout cannot surface as unhandled.
    request.then(
      () => finish(isSameLiveProcess(proc, pid) ? 'delivered' : 'exited', false),
      error => {
        if (!settled) {
          console.warn(`Could not ask process ${pid} to stop: ${errorMessage(error)}`);
        }
        finish('failed', false);
      }
    );
  });
}

// taskkill without /F asks the process to close its windows. Console programs have none, for which it fails at once,
// so the exit code tells whether waiting for the process is worthwhile. Bound taskkill itself so a hung helper cannot
// wedge shutdown, and verify the child is still the same live process before spawning so a reused PID is never hit.
function closeWindowsProcess(proc: ChildProcess, pid: number, timeoutMs: number): Promise<StageResult> {
  if (!isSameLiveProcess(proc, pid)) {
    return Promise.resolve('exited');
  }

  let taskkill: ChildProcess;
  try {
    taskkill = spawn('taskkill', ['/PID', String(pid), '/T'], {stdio: 'ignore', windowsHide: true});
  } catch (error) {
    console.warn(`Could not spawn taskkill for process ${pid}: ${errorMessage(error)}`);
    return Promise.resolve('failed');
  }

  const stopHelper = () => {
    if (typeof taskkill.kill === 'function' && !hasExited(taskkill)) {
      try {
        taskkill.kill();
      } catch {
        // ignore
      }
    }
  };

  if (!isSameLiveProcess(proc, pid)) {
    taskkill.once('error', () => {});
    stopHelper();
    return Promise.resolve('exited');
  }

  if (hasExited(taskkill)) {
    return Promise.resolve(taskkill.exitCode === 0 ? 'delivered' : 'failed');
  }

  return new Promise<StageResult>(resolve => {
    let settled = false;
    const finish = (result: StageResult, killTaskkill: boolean) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      proc.off('exit', onProcExit);
      taskkill.off('exit', onTaskkillExit);
      taskkill.off('error', onTaskkillError);
      if (killTaskkill) {
        // Keep a swallow listener after killing taskkill so a late error event cannot throw uncaught.
        taskkill.once('error', () => {});
        stopHelper();
      }
      resolve(result);
    };

    const onProcExit = () => finish('exited', true);
    const onTaskkillExit = (code: number | null) => {
      if (!isSameLiveProcess(proc, pid)) {
        finish('exited', false);
        return;
      }
      finish(code === 0 ? 'delivered' : 'failed', false);
    };
    const onTaskkillError = () => finish('failed', false);

    const timer = setTimeout(
      () => {
        console.warn(`Timed out waiting for taskkill on process ${pid} after ${timeoutMs}ms`);
        finish('failed', true);
      },
      Math.max(timeoutMs, 0)
    );

    proc.once('exit', onProcExit);
    taskkill.once('error', onTaskkillError);
    taskkill.once('exit', onTaskkillExit);
  });
}

function sendSignal(proc: ChildProcess, pid: number, signal: NodeJS.Signals): boolean {
  if (!isSameLiveProcess(proc, pid)) {
    return false;
  }
  try {
    return proc.kill(signal);
  } catch (error) {
    console.warn(`Failed to send ${signal} to process ${pid}: ${errorMessage(error)}`);
    return false;
  }
}

// On Windows every signal sent through the child handle is a hard kill, so the termination request goes through
// taskkill instead. Resolves true once the process has exited.
async function shutdownProcess(proc: ChildProcess, options: ShutdownOptions): Promise<boolean> {
  const pid = proc.pid;
  if (pid === undefined || hasExited(proc)) {
    return true;
  }

  const stopDeadline = Date.now() + options.stopTimeoutMs;
  const stopResult = await deliverStop(proc, pid, options);
  if (stopResult === 'exited' || !isSameLiveProcess(proc, pid)) {
    return true;
  }
  if (stopResult === 'delivered' && (await waitForExit(proc, stopDeadline - Date.now()))) {
    return true;
  }

  if (!isSameLiveProcess(proc, pid)) {
    return true;
  }

  if (!options.skipTerminate) {
    if (process.platform === 'win32') {
      const terminateDeadline = Date.now() + options.signalTimeoutMs;
      const closeResult = await closeWindowsProcess(proc, pid, options.signalTimeoutMs);
      if (closeResult === 'exited' || !isSameLiveProcess(proc, pid)) {
        return true;
      }
      if (closeResult === 'delivered' && (await waitForExit(proc, terminateDeadline - Date.now()))) {
        return true;
      }
    } else {
      const terminating = sendSignal(proc, pid, 'SIGTERM');
      if (!isSameLiveProcess(proc, pid)) {
        return true;
      }
      if (terminating && (await waitForExit(proc, options.signalTimeoutMs))) {
        return true;
      }
    }
  }

  if (!isSameLiveProcess(proc, pid)) {
    return true;
  }

  console.warn(`Process ${pid} is still running, killing it`);
  const killed = sendSignal(proc, pid, 'SIGKILL');
  if (!isSameLiveProcess(proc, pid)) {
    return true;
  }
  return killed ? waitForExit(proc, options.signalTimeoutMs) : hasExited(proc);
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
