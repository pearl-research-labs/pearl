// Regression test for the single-instance guard in src/main/index.ts.
//
// Without the guard, a second launch of the app spawns a wallet process that
// cannot bind the RPC port (held by the first instance's wallet process), and
// its RPC calls hit the surviving listener with mismatched per-session
// credentials, failing with HTTP 401. The guard makes that state unreachable:
// a duplicate launch must exit immediately and leave the primary untouched.
//
// Uses only node:test and the electron devDependency — no additional test
// framework. Run via `pnpm test` (builds first; the test exercises the real
// production bundle in out/). Needs a display: on headless Linux run it under
// xvfb-run (Electron's ozone headless mode cannot render this app's window and
// crashes, so the test skips itself on Linux when no display server exists).
//
// At startup the app chmods ~/.pearl-wallet and wipes any wallet-setup.json it
// finds there. It must never see the developer's own wallet, so every launch is
// sandboxed in a temp dir (see sandbox()), and before the app is launched a
// probe run of the same Electron binary checks that every path the app writes
// to resolves inside it.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const electronBinary = require('electron');
const testDir = dirname(fileURLToPath(import.meta.url));
const appDir = join(testDir, '..');
const mainBundle = join(appDir, 'out', 'main', 'index.js');
const pathsProbe = join(testDir, 'electron-paths-probe.cjs');
const appPackage = JSON.parse(readFileSync(join(appDir, 'package.json'), 'utf8'));

const LOG_LOCATION = /Log file location: (.+?)\r?\n/;
const DUPLICATE_MESSAGE = 'already running; exiting this duplicate instance';

const PROBE_TIMEOUT_MS = 20_000;
const STARTUP_TIMEOUT_MS = 20_000;
const DUPLICATE_EXIT_TIMEOUT_MS = 15_000;

// Environment and switches that confine the app to `root`. HOME (USERPROFILE on
// Windows) moves os.homedir(), which holds the wallet data root and, on macOS,
// electron-log's ~/Library/Logs directory. --user-data-dir moves Electron's
// userData on every platform, and with it the single-instance lock and, on
// Linux and Windows, the log file. macOS Cocoa APIs ignore HOME, so
// CFFIXED_USER_HOME keeps Electron's own preferences and saved state out of the
// real ~/Library, and the XDG variables are pinned so inherited values cannot
// point Chromium outside the sandbox on Linux.
function sandbox(root) {
  const home = join(root, 'home');
  mkdirSync(home);
  return {
    env: {
      ...process.env,
      HOME: home,
      USERPROFILE: home,
      CFFIXED_USER_HOME: home,
      XDG_CONFIG_HOME: join(home, '.config'),
      XDG_CACHE_HOME: join(home, '.cache'),
    },
    args: ['--no-sandbox', '--disable-gpu', `--user-data-dir=${join(root, 'user-data')}`],
  };
}

// Resolves symlinked ancestors (macOS /var -> /private/var) so paths compare
// reliably whether or not they exist yet.
function canonicalPath(path) {
  let existing = resolve(path);
  const missing = [];
  while (!existsSync(existing) && dirname(existing) !== existing) {
    missing.unshift(basename(existing));
    existing = dirname(existing);
  }
  return join(realpathSync(existing), ...missing);
}

function assertInside(root, label, path) {
  const rel = relative(canonicalPath(root), canonicalPath(path));
  assert.ok(
    rel !== '' && !rel.startsWith('..') && !isAbsolute(rel),
    `${label} resolves to ${path}, outside the test sandbox ${root}; refusing to launch the app`,
  );
}

function spawnElectron(args, env) {
  const child = spawn(electronBinary, args, { env, stdio: ['ignore', 'pipe', 'pipe'] });
  child.output = '';
  for (const stream of [child.stdout, child.stderr]) {
    stream.setEncoding('utf8');
    stream.on('data', (chunk) => {
      child.output += chunk;
    });
  }
  return child;
}

// Runs the paths probe under the app's sandbox and returns where the app would write.
async function probeAppPaths(root, launch) {
  const out = join(root, 'probe.json');
  const probe = spawnElectron([pathsProbe, ...launch.args], {
    ...launch.env,
    PROBE_APP_NAME: appPackage.productName ?? appPackage.name,
    PROBE_ELECTRON_LOG: require.resolve('electron-log'),
    PROBE_OUT: out,
  });
  try {
    const code = await waitForExit(probe, PROBE_TIMEOUT_MS);
    assert.ok(code === 0 && existsSync(out), `paths probe failed (code ${code}). Output:\n${probe.output}`);
  } finally {
    await terminate(probe);
  }
  return JSON.parse(readFileSync(out, 'utf8'));
}

function waitForOutput(child, pattern, timeoutMs, label) {
  return new Promise((resolve, reject) => {
    const check = () => {
      const match = child.output.match(pattern);
      if (match) {
        cleanup();
        resolve(match);
      }
    };
    const onExit = (code) => {
      cleanup();
      reject(new Error(`${label} exited (code ${code}) before printing ${pattern}. Output:\n${child.output}`));
    };
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`${label} did not print ${pattern} within ${timeoutMs}ms. Output:\n${child.output}`));
    }, timeoutMs);
    const poll = setInterval(check, 50);
    const cleanup = () => {
      clearTimeout(timer);
      clearInterval(poll);
      child.off('exit', onExit);
    };
    child.on('exit', onExit);
    check();
  });
}

function waitForExit(child, timeoutMs) {
  return new Promise((resolve, reject) => {
    if (child.exitCode !== null || child.signalCode !== null) {
      resolve(child.exitCode);
      return;
    }
    const timer = setTimeout(() => {
      reject(new Error(`process did not exit within ${timeoutMs}ms. Output:\n${child.output}`));
    }, timeoutMs);
    child.on('exit', (code) => {
      clearTimeout(timer);
      resolve(code);
    });
  });
}

// Waits for the process to be gone so the sandbox is not deleted under it.
async function terminate(child) {
  if (child.exitCode !== null || child.signalCode !== null) return;
  child.kill('SIGTERM');
  try {
    await waitForExit(child, 10_000);
  } catch {
    child.kill('SIGKILL');
    await waitForExit(child, 10_000);
  }
}

test('duplicate launch exits immediately and leaves the primary instance running', async (t) => {
  if (process.platform === 'linux' && !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY) {
    t.skip('requires a display server — run under xvfb-run on headless machines');
    return;
  }
  assert.ok(
    existsSync(mainBundle),
    `missing ${mainBundle} — run \`pnpm build\` first (or run the test via \`pnpm test\`)`,
  );

  const root = mkdtempSync(join(tmpdir(), 'pearl-wallet-test-'));
  const launch = sandbox(root);
  let primary;
  let duplicate;
  try {
    const paths = await probeAppPaths(root, launch);
    for (const [label, path] of Object.entries(paths)) {
      assertInside(root, label, path);
    }

    primary = spawnElectron([appDir, ...launch.args], launch.env);
    // The log location is printed immediately before the lock is acquired;
    // give the primary a beat to finish acquiring it before racing a duplicate.
    const [, mainLog] = await waitForOutput(primary, LOG_LOCATION, STARTUP_TIMEOUT_MS, 'primary instance');
    assert.equal(
      canonicalPath(mainLog),
      canonicalPath(paths.logFile),
      'the app logs somewhere the paths probe did not predict; update electron-paths-probe.cjs',
    );
    await new Promise((r) => setTimeout(r, 500));

    duplicate = spawnElectron([appDir, ...launch.args], launch.env);
    const exitCode = await waitForExit(duplicate, DUPLICATE_EXIT_TIMEOUT_MS);

    assert.equal(exitCode, 0, `duplicate should exit cleanly. Output:\n${duplicate.output}`);
    // Assert on the shared log file rather than the duplicate's stdout: the
    // file transport writes synchronously, while pipe output can be lost when
    // the process exits immediately.
    assert.ok(
      readFileSync(mainLog, 'utf8').includes(DUPLICATE_MESSAGE),
      'duplicate should log the single-instance message before exiting',
    );
    assert.equal(primary.exitCode, null, 'primary instance must still be running after the duplicate exits');
  } finally {
    if (primary) await terminate(primary);
    if (duplicate) await terminate(duplicate);
    rmSync(root, { recursive: true, force: true });
  }
});
