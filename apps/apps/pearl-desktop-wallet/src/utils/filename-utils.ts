function codePointLen(s: string): number {
  return Array.from(s).length;
}

const WINDOWS_RESERVED = new Set([
  'CON',
  'PRN',
  'AUX',
  'NUL',
  'COM1',
  'COM2',
  'COM3',
  'COM4',
  'COM5',
  'COM6',
  'COM7',
  'COM8',
  'COM9',
  'LPT1',
  'LPT2',
  'LPT3',
  'LPT4',
  'LPT5',
  'LPT6',
  'LPT7',
  'LPT8',
  'LPT9',
]);

function hasAsciiControl(name: string): boolean {
  for (let i = 0; i < name.length; i++) {
    const c = name.charCodeAt(i);
    if (c <= 31 || c === 127) return true;
  }
  return false;
}

export function isValidFilename(filename: string): boolean {
  if (typeof filename !== 'string') return false;
  if (filename.length === 0) return false;
  if (filename === '.' || filename === '..') return false;
  if (codePointLen(filename) > 255) return false;
  if (hasAsciiControl(filename)) return false;
  // Enforce a single cross-platform component charset so ':', '/', and '\' can
  // never traverse or alias separators on any OS.
  if (/[<>:"/\\|?*]/.test(filename)) return false;
  if (/^\s|[ .]$/.test(filename)) return false;
  const base = filename.split('.')[0].toUpperCase();
  if (WINDOWS_RESERVED.has(base)) return false;
  return true;
}

export function displayToFs(filename: string): string {
  if (typeof filename !== 'string') {
    throw new Error('Expected a single filename component, not a full path.');
  }
  const trimmed = filename.trim();
  if (!isValidFilename(trimmed)) {
    throw new Error('Expected a single filename component, not a full path.');
  }
  return trimmed;
}

export function fsToDisplay(filename: string): string {
  if (
    typeof filename !== 'string' ||
    filename.length === 0 ||
    filename === '.' ||
    filename === '..' ||
    /[/\\:]/.test(filename)
  ) {
    throw new Error('Expected a single filename component, not a full path.');
  }
  return filename;
}
