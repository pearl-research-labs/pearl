/**
 * Persists the network the user last selected, so the wallet reopens on it instead of always on mainnet.
 *
 * Stored next to peer-settings.json as ~/.pearl-wallet/settings/network-settings.json: {"network": "testnet"}.
 */
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { getAllNetworks, type Network } from './network-config';

const DEFAULT_NETWORK: Network = 'mainnet';

export const NETWORK_SETTINGS_FILE = path.join(os.homedir(), '.pearl-wallet', 'settings', 'network-settings.json');

function isNetwork(value: unknown): value is Network {
  return typeof value === 'string' && (getAllNetworks() as string[]).includes(value);
}

// A missing profile is a new installation. A damaged profile must never
// switch a private wallet to a different network.
export function loadSavedNetwork(file: string = NETWORK_SETTINGS_FILE): Network {
  let data: string;
  try {
    data = fs.readFileSync(file, 'utf-8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return DEFAULT_NETWORK;
    throw error;
  }
  const network = JSON.parse(data)?.network;
  if (!isNetwork(network)) throw new Error('Invalid network in ' + file);
  return network;
}

export function saveSelectedNetwork(network: Network, file: string = NETWORK_SETTINGS_FILE): void {
  saveSettings(file, { network });
}

export function saveSettings(file: string, settings: unknown): void {
  const tmp = file + '.' + process.pid + '.tmp';
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  try {
    fs.writeFileSync(tmp, JSON.stringify(settings, null, 2), { mode: 0o600 });
    fs.renameSync(tmp, file);
  } finally {
    fs.rmSync(tmp, { force: true });
  }
}
