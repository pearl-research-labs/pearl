// Keep the payment in integer grains until the legacy sendmany boundary.
export function parseGrains(text: string): number {
  const match = /^(\d+)(?:\.(\d{0,8}))?$/.exec(text.trim());
  if (!match) throw new Error('Enter a PRL amount with up to eight decimal places.');
  const grains = Number(match[1] + (match[2] ?? '').padEnd(8, '0'));
  if (!Number.isSafeInteger(grains) || grains <= 0) throw new Error('Enter a positive amount within the exact range.');
  return grains;
}

export function formatGrains(value: number | undefined) {
  if (value === undefined) return 'Unavailable';
  const digits = String(value).padStart(9, '0');
  const decimal = digits.slice(-8).replace(/0+$/, '');
  return digits.slice(0, -8) + (decimal ? '.' + decimal : '') + ' PRL';
}
