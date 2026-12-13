import path from 'path';
import { displayToFs, isValidFilename } from '../../utils/filename-utils.ts';

export function assertPathContained(baseDir: string, targetPath: string): string {
  const resolvedBase = path.resolve(baseDir);
  const resolvedTarget = path.resolve(targetPath);
  const basePrefix = resolvedBase.endsWith(path.sep) ? resolvedBase : `${resolvedBase}${path.sep}`;
  if (!resolvedTarget.startsWith(basePrefix)) {
    throw new Error('Path escapes allowed base directory');
  }
  return resolvedTarget;
}

export function resolveWalletDataDir(baseDir: string, walletName: string): string {
  if (!isValidFilename(walletName)) {
    throw new Error('Invalid wallet name');
  }
  const fsName = displayToFs(walletName);
  if (!isValidFilename(fsName)) {
    throw new Error('Invalid wallet name');
  }
  const resolvedBase = path.resolve(baseDir);
  const candidate = assertPathContained(resolvedBase, path.resolve(resolvedBase, fsName));
  if (path.dirname(candidate) !== resolvedBase) {
    throw new Error('Wallet directory must be a direct child of base wallet directory');
  }
  return candidate;
}
