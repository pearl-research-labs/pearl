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

// Returns the saved network, or mainnet when the file is missing, unreadable, malformed or names an unknown network.
// Never throws, so a bad file cannot block startup.
export function loadSavedNetwork(file: string = NETWORK_SETTINGS_FILE): Network {
  let data: string;
  try {
    data = fs.readFileSync(file, 'utf-8');
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
      console.error('Failed to read network settings:', error);
    }
    return DEFAULT_NETWORK;
  }

  try {
    const network = (JSON.parse(data) as { network?: unknown } | null)?.network;
    if (isNetwork(network)) {
      return network;
    }
    console.error(`Ignoring unknown network in network settings: ${JSON.stringify(network)}`);
  } catch (error) {
    console.error('Failed to parse network settings:', error);
  }
  return DEFAULT_NETWORK;
}

// Saves the selected network. Writes a temp file and renames it over the old one so a crash cannot leave a torn
// file. Failures are logged and swallowed: switching networks must keep working even if the setting is not saved.
export function saveSelectedNetwork(network: Network, file: string = NETWORK_SETTINGS_FILE): void {
  const tmp = `${file}.${process.pid}.tmp`;
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
    fs.writeFileSync(tmp, JSON.stringify({ network }, null, 2), { encoding: 'utf-8', mode: 0o600 });
    fs.renameSync(tmp, file);
  } catch (error) {
    console.error('Failed to save network settings:', error);
    try {
      fs.rmSync(tmp, { force: true });
    } catch {
      // Nothing more to do; the next save overwrites it.
    }
  }
}
