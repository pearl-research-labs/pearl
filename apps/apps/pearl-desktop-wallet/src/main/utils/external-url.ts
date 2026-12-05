import path from 'path';
import { fileURLToPath } from 'url';

export interface NavigationGuardOptions {
  isDev: boolean;
  devRendererUrl?: string;
  prodRendererHtmlPath: string;
}

export function isAllowedExternalUrl(rawUrl: string): boolean {
  if (typeof rawUrl !== 'string' || rawUrl.length === 0) {
    return false;
  }
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:') {
    return false;
  }
  if (!parsed.hostname || parsed.username || parsed.password) {
    return false;
  }
  return true;
}

export function isAllowedGithubReleaseUrl(rawUrl: string, owner: string, repo: string): boolean {
  if (typeof rawUrl !== 'string' || rawUrl.length === 0 || rawUrl.includes('\\')) {
    return false;
  }
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:') {
    return false;
  }
  if (parsed.hostname !== 'github.com' || parsed.port !== '') {
    return false;
  }
  if (parsed.username || parsed.password) {
    return false;
  }
  const requiredPrefix = `/${owner}/${repo}/releases/`;
  return parsed.pathname.startsWith(requiredPrefix);
}

export function resolveGithubReleaseUrl(
  releaseUrl: string | null | undefined,
  owner: string,
  repo: string
): string {
  if (releaseUrl && isAllowedGithubReleaseUrl(releaseUrl, owner, repo)) {
    return new URL(releaseUrl).toString();
  }
  return `https://github.com/${owner}/${repo}/releases`;
}

function pathsMatch(a: string, b: string): boolean {
  const resolvedA = path.resolve(a);
  const resolvedB = path.resolve(b);
  if (process.platform === 'win32') {
    return resolvedA.toLowerCase() === resolvedB.toLowerCase();
  }
  return resolvedA === resolvedB;
}

export function isAllowedNavigationUrl(targetUrl: string, options: NavigationGuardOptions): boolean {
  if (typeof targetUrl !== 'string' || targetUrl.length === 0) {
    return false;
  }
  let parsedTarget: URL;
  try {
    parsedTarget = new URL(targetUrl);
  } catch {
    return false;
  }

  if (options.isDev && options.devRendererUrl) {
    let parsedDev: URL;
    try {
      parsedDev = new URL(options.devRendererUrl);
    } catch {
      return false;
    }
    if (parsedTarget.protocol !== 'http:' && parsedTarget.protocol !== 'https:') {
      return false;
    }
    return parsedTarget.origin === parsedDev.origin;
  }

  if (parsedTarget.protocol !== 'file:') {
    return false;
  }
  try {
    const targetFilePath = fileURLToPath(parsedTarget);
    return pathsMatch(targetFilePath, options.prodRendererHtmlPath);
  } catch {
    return false;
  }
}
