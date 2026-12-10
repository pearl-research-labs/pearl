import fs from 'fs';
import path from 'path';
import { isValidFilename } from '../../utils/filename-utils.ts';
import { assertPathContained } from './wallet-paths.ts';

export const SETUP_FILE_NAME = 'wallet-setup.json';
export const RPC_CONFIG_FILE_NAME = 'oyster-rpc.conf';

const DATA_DIR_MODE = 0o700;
const SECRET_FILE_MODE = 0o600;

const activeSecretFiles = new Set<string>();
// Bumped on every rewrite of a path so a prior child's close/exit handler cannot
// wipe a newer file written by a retry or restart.
const secretFileGenerations = new Map<string, number>();
// Paths a live child may still have open. Unlink can fail on Windows; zeroing
// them would publish zeros to that reader.
const openSecretFiles = new Set<string>();

function trackedFileGeneration(file: string): number {
  return secretFileGenerations.get(file) ?? 0;
}

function advanceTrackedFileGeneration(file: string): void {
  secretFileGenerations.set(file, trackedFileGeneration(file) + 1);
}

export function setupFileGeneration(file: string): number {
  return trackedFileGeneration(file);
}

export function rpcConfigFileGeneration(file: string): number {
  return trackedFileGeneration(file);
}

export function setupFilePath(dataDir: string): string {
  return assertPathContained(dataDir, path.join(dataDir, SETUP_FILE_NAME));
}

export function rpcConfigFilePath(dataDir: string): string {
  return assertPathContained(dataDir, path.join(dataDir, RPC_CONFIG_FILE_NAME));
}

export function formatRpcConfig(rpcUser: string, rpcPassword: string): string {
  if (/[\r\n\0]/.test(rpcUser) || /[\r\n\0]/.test(rpcPassword)) {
    throw new Error('RPC credentials contain invalid control characters');
  }
  return `username=${rpcUser}\npassword=${rpcPassword}\n`;
}

export function ensureDataDir(dir: string): void {
  fs.mkdirSync(dir, { recursive: true, mode: DATA_DIR_MODE });
  if (process.platform === 'win32') {
    return;
  }
  try {
    fs.chmodSync(dir, DATA_DIR_MODE);
  } catch {
    // ignore
  }
}

function isErrno(error: unknown, code: string): error is NodeJS.ErrnoException {
  return error instanceof Error && (error as NodeJS.ErrnoException).code === code;
}

function openNoFollow(file: string, flags: number): number {
  // O_NOFOLLOW is 0 on Windows; callers lstat first so a symlink is never opened there.
  return fs.openSync(file, flags | (fs.constants.O_NOFOLLOW || 0));
}

function isMissing(file: string): boolean {
  try {
    fs.lstatSync(file);
    return false;
  } catch (error) {
    return isErrno(error, 'ENOENT');
  }
}

function writeTrackedSecretFile(file: string, contents: string): string {
  // Publish the new generation before replacing bytes so a prior child's armed
  // close handler cannot zero the newly written file.
  advanceTrackedFileGeneration(file);
  activeSecretFiles.add(file);
  const stillOpen = openSecretFiles.delete(file);
  if (stillOpen) {
    // Child is still alive. Unlink detaches the name on POSIX without altering
    // the inode the child is reading.
    try {
      fs.unlinkSync(file);
    } catch {
      // ignore
    }
  } else {
    removeTrackedSecretFile(file);
  }
  try {
    try {
      fs.writeFileSync(file, contents, { mode: SECRET_FILE_MODE, flag: 'wx' });
    } catch (error) {
      if (!isErrno(error, 'EEXIST')) {
        throw error;
      }
      // Unlink can fail while another handle still has the file open (Windows).
      // Replace a regular file in place without ever following a symlink.
      const stat = fs.lstatSync(file);
      if (stat.isSymbolicLink() || !stat.isFile()) {
        throw error;
      }
      const fd = openNoFollow(file, fs.constants.O_WRONLY | fs.constants.O_TRUNC);
      try {
        fs.writeFileSync(fd, contents);
        try {
          fs.fchmodSync(fd, SECRET_FILE_MODE);
        } catch {
          // ignore
        }
        fs.fsyncSync(fd);
      } finally {
        fs.closeSync(fd);
      }
    }
  } catch (error) {
    if (isMissing(file)) {
      activeSecretFiles.delete(file);
    } else {
      activeSecretFiles.add(file);
      if (stillOpen) {
        openSecretFiles.add(file);
      }
    }
    throw error;
  }
  activeSecretFiles.add(file);
  return file;
}

function untrackTrackedSecretFile(file: string): void {
  activeSecretFiles.delete(file);
  openSecretFiles.add(file);
}

function removeTrackedSecretFile(file: string, generation?: number): void {
  if (generation !== undefined && secretFileGenerations.get(file) !== generation) {
    return;
  }
  openSecretFiles.delete(file);

  let stat: fs.Stats;
  try {
    stat = fs.lstatSync(file);
  } catch (error) {
    // Quit retries tracked paths. ENOENT has nothing left to retry.
    if (isErrno(error, 'ENOENT')) {
      activeSecretFiles.delete(file);
    }
    return;
  }

  // stat/open follow symlinks. Unlink the link itself and leave its target alone.
  if (!stat.isSymbolicLink() && stat.isFile() && stat.size > 0) {
    try {
      const fd = openNoFollow(file, fs.constants.O_RDWR);
      try {
        fs.writeSync(fd, Buffer.alloc(stat.size), 0, stat.size, 0);
        fs.fsyncSync(fd);
      } finally {
        fs.closeSync(fd);
      }
    } catch {
      // ignore
    }
  }

  try {
    fs.unlinkSync(file);
    activeSecretFiles.delete(file);
  } catch {
    // Leave the path tracked so quit cleanup can retry a locked leftover.
  }
}

export function writeSetupFile(dataDir: string, contents: string): string {
  return writeTrackedSecretFile(setupFilePath(dataDir), contents);
}

export function untrackSetupFile(file: string): void {
  untrackTrackedSecretFile(file);
}

export function removeSetupFile(file: string, generation?: number): void {
  removeTrackedSecretFile(file, generation);
}

export function writeRpcConfigFile(dataDir: string, rpcUser: string, rpcPassword: string): string {
  return writeTrackedSecretFile(rpcConfigFilePath(dataDir), formatRpcConfig(rpcUser, rpcPassword));
}

export function untrackRpcConfigFile(file: string): void {
  untrackTrackedSecretFile(file);
}

export function removeRpcConfigFile(file: string, generation?: number): void {
  removeTrackedSecretFile(file, generation);
}

export function removeActiveSetupFiles(): void {
  for (const file of Array.from(activeSecretFiles)) {
    removeTrackedSecretFile(file);
  }
}

export function removeStaleSetupFiles(baseWalletDir: string): void {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(baseWalletDir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const entry of entries) {
    if (!entry.isDirectory() || !isValidFilename(entry.name)) {
      continue;
    }
    let entryDir: string;
    try {
      entryDir = assertPathContained(baseWalletDir, path.join(baseWalletDir, entry.name));
    } catch {
      continue;
    }
    removeSetupFile(setupFilePath(entryDir));
    removeRpcConfigFile(rpcConfigFilePath(entryDir));
  }
}
