import type {PaymentReview} from '../../../../types/app-bridge';
import {formatGrains} from '@/lib/send-result';
import KeyValueRow from './KeyValueRow';

export default function TransactionPreview({review}: {review: PaymentReview}) {
  const {address, quote, rate} = review;
  return (
    <div className="space-y-3 rounded-xl border border-gray-300 bg-white p-5 text-gray-900 shadow-sm">
      <h2 className="font-semibold">Review payment</h2>
      <p className="break-all font-mono text-sm">{address}</p>
      <KeyValueRow label={review.max ? 'Recipient (Max)' : 'Recipient'} rightContent={formatGrains(quote.amount)} />
      <KeyValueRow label="Fee" rightContent={formatGrains(quote.fee)} />
      <KeyValueRow label="Total debit" rightContent={<strong>{formatGrains(quote.total_debit)}</strong>} />
      <KeyValueRow label="Change" rightContent={formatGrains(quote.change)} />
      <p className="text-xs text-gray-600">
        {quote.input_count} inputs · {quote.vsize} vB · {rate} grains per 1,000 vB · Block {quote.block_height}
      </p>
      {!!quote.ancestors.length && (
        <div className="space-y-2 rounded-lg bg-amber-50 p-3 text-sm text-amber-900">
          <strong>Depends on {quote.ancestors.length} pending transaction(s)</strong>
          <p>
            Peers may be missing these payments. Oyster will submit only the new payment, which may be delayed. You can
            wait for confirmation or rebroadcast separately from Activity.
          </p>
          {quote.ancestors.map(id => (
            <p key={id} className="break-all font-mono text-xs">
              {id}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}
