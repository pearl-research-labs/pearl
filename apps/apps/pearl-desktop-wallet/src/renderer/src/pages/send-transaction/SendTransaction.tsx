import {useRef, useState} from 'react';
import {useNavigate} from 'react-router-dom';
import {Button} from '@pearl/ui';
import type {PaymentReview} from '../../../../types/app-bridge';
import {useWalletStore} from '../../store/walletStore';
import {formatTxid} from '@/lib/crypto';
import {getErrorMessage} from '@/lib/utils';
import {parseGrains} from '@/lib/send-result';
import SendHeader from './SendHeader';
import WalletInfo from './WalletInfo';
import AddressInput from './AddressInput';
import AmountInput from './AmountInput';
import FeeSelector from './FeeSelector';
import ErrorAlert from './ErrorAlert';
import TransactionPreview from './TransactionPreview';
import SuccessBanner from './SuccessBanner';
import SendButton from './SendButton';

export default function SendTransaction() {
  const navigate = useNavigate();
  const {walletName, availableBalance, snapshot, syncWalletData} = useWalletStore();
  const [address, setAddress] = useState('');
  const [amount, setAmount] = useState('');
  const [rate, setRate] = useState('1000');
  const [review, setReview] = useState<PaymentReview>();
  const [pending, setPending] = useState<{txid: string; warning?: string}>();
  const [error, setError] = useState('');
  const [uncertain, setUncertain] = useState(false);
  const [busy, setBusy] = useState(false);
  const submitting = useRef(false);
  const unavailable = snapshot ? snapshot.status.send_unavailable : 'Checking wallet status…';

  async function preview() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const max = amount.trim().toLowerCase() === 'max';
      const grains = max ? 0 : parseGrains(amount);
      const feeRate = Number(rate);
      if (!Number.isSafeInteger(feeRate) || feeRate < 1000)
        throw new Error('Enter a whole number of at least 1,000 grains per 1,000 vB.');
      const recipient = address.trim();
      const quote = await window.appBridge.wallet.quotePayment(recipient, grains, feeRate, max);
      setReview({address: recipient, rate: feeRate, max, quote});
    } catch (err) {
      setError(getErrorMessage(err, 'Unable to quote this payment.'));
    } finally {
      setBusy(false);
    }
  }

  async function submit() {
    if (!review || unavailable || submitting.current) return;
    submitting.current = true;
    setBusy(true);
    setError('');
    try {
      const result = await window.appBridge.wallet.sendFromDefaultAccount(review);
      if (!result.ok) {
        // A definite rejection before recording requires a fresh quote.
        if (result.error.code === -8 || result.error.code === -9 || result.error.code === -13) {
          submitting.current = false;
          setReview(undefined);
          setError(result.error.message);
          return;
        }
        throw new Error(result.error.message);
      }
      setPending(result);
    } catch (err) {
      setUncertain(true);
      setError(
        getErrorMessage(err, 'No reply from the wallet.') +
          ' Check Activity before sending again. A second payment could pay the recipient twice.'
      );
    } finally {
      setBusy(false);
      void syncWalletData();
    }
  }

  return (
    <div className="flex h-full w-full flex-col bg-transparent">
      <SendHeader
        title="Send Pearl"
        onBack={() => {
          if (!busy) navigate('/wallet');
        }}
      />
      <div className="flex-1 overflow-y-auto px-8 py-10">
        <div className="mx-auto max-w-md space-y-5">
          {error && <ErrorAlert message={error} />}
          {pending || uncertain ? (
            <>
              {pending && <SuccessBanner message="Payment pending" txid={pending.txid} formatTxid={formatTxid} />}
              {pending?.warning && <p className="text-sm text-amber-800">{pending.warning}</p>}
              <Button className="w-full" onClick={() => navigate('/activity')}>
                Open Activity
              </Button>
            </>
          ) : review ? (
            <>
              <TransactionPreview review={review} />
              {unavailable && <ErrorAlert message={unavailable} />}
              <SendButton disabled={busy || !!unavailable} isLoading={busy} onClick={submit} />
              <button
                className="w-full text-sm text-gray-700 underline"
                disabled={busy}
                onClick={() => setReview(undefined)}
              >
                Edit payment
              </button>
              {!!review.quote.ancestors.length && (
                <button
                  className="w-full text-sm text-gray-700 underline"
                  disabled={busy}
                  onClick={() => navigate('/activity')}
                >
                  Wait or rebroadcast from Activity
                </button>
              )}
            </>
          ) : (
            <form
              onSubmit={e => {
                e.preventDefault();
                void preview();
              }}
            >
              <fieldset disabled={busy} className="space-y-5">
                <WalletInfo walletName={walletName} balance={availableBalance} />
                <AddressInput address={address} onChange={setAddress} />
                <AmountInput amount={amount} available={snapshot?.available ?? 0} onChange={setAmount} />
                <FeeSelector rate={rate} onChange={setRate} allowEstimate={!!snapshot && !snapshot.status.exclusive} />
                <Button type="submit" className="h-12 w-full" disabled={busy || !address.trim() || !amount}>
                  {busy ? 'Calculating…' : 'Review payment'}
                </Button>
              </fieldset>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}
