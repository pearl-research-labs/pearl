import {useState} from 'react';

type Props = {
  rate: string;
  onChange: (rate: string) => void;
  allowEstimate: boolean;
};

export default function FeeSelector({rate, onChange, allowEstimate}: Props) {
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  async function estimate() {
    setLoading(true);
    setFailed(false);
    try {
      const grains = Math.ceil(Number(await window.appBridge.wallet.estimateFee(10)) * 1e8);
      if (!Number.isSafeInteger(grains) || grains <= 0) throw new Error();
      onChange(String(Math.max(1000, grains)));
    } catch {
      setFailed(true);
    } finally {
      setLoading(false);
    }
  }
  return (
    <div className="space-y-2">
      <label htmlFor="payment-rate" className="text-sm text-gray-600">
        Fee rate in grains per 1,000 vB
      </label>
      <input
        id="payment-rate"
        type="number"
        step="1"
        min="1000"
        value={rate}
        onChange={e => onChange(e.target.value)}
        disabled={loading}
        className="w-full rounded-lg border border-gray-300 bg-white px-4 py-3 text-gray-900 shadow-sm"
      />
      <p className="text-xs text-gray-600">
        Local default of 1,000 grains per 1,000 vB.{' '}
        {allowEstimate ? (
          <button type="button" className="underline" disabled={loading} onClick={estimate}>
            {loading ? 'Estimating…' : 'Get a 10-block estimate from Blockbook'}
          </button>
        ) : (
          'External estimates are disabled.'
        )}
      </p>
      {failed && <p className="text-xs text-amber-700">Estimate unavailable. The entered rate is unchanged.</p>}
    </div>
  );
}
