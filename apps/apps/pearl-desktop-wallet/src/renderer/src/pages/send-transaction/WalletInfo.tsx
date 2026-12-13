import {formatGrains} from '../../lib/send-result';
import KeyValueRow from './KeyValueRow';

type WalletInfoProps = {
  walletName?: string;
  available?: number;
};

export default function WalletInfo({walletName, available}: WalletInfoProps) {
  return (
    <div className="rounded-xl border border-gray-300 bg-white p-4 shadow-sm">
      <div className="space-y-1">
        <KeyValueRow label="From wallet" rightContent={walletName} />

        <KeyValueRow label="Available before fees" rightContent={formatGrains(available)} />
      </div>
    </div>
  );
}
