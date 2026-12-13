import {formatGrains} from '@/lib/send-result';

type Props = {
  amount: string;
  available: number;
  onChange: (amount: string) => void;
};

export default function AmountInput({amount, available, onChange}: Props) {
  return (
    <div className="space-y-2">
      <label htmlFor="payment-amount" className="text-sm text-gray-600">
        Amount in PRL
      </label>
      <div className="flex gap-2">
        <input
          id="payment-amount"
          inputMode="decimal"
          value={amount}
          onChange={e => onChange(e.target.value)}
          placeholder="0.00"
          className="min-w-0 flex-1 rounded-lg border border-gray-300 bg-white px-4 py-3 text-gray-900 shadow-sm focus:border-brand-green"
        />
        <button
          type="button"
          className="rounded-lg border border-gray-300 bg-white px-4 font-semibold text-gray-800"
          onClick={() => onChange('Max')}
        >
          Max
        </button>
      </div>
      <p className="text-xs text-gray-600">
        {formatGrains(available)} available before fees. Max uses the wallet’s calculation after fees.
      </p>
    </div>
  );
}
