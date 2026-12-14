import {useRef, useState} from 'react';
import {useNavigate} from 'react-router-dom';
import {Button} from '@pearl/ui';
import type {PaymentReview} from '../../../../types/app-bridge';
import {useWalletStore} from '../../store/walletStore';
import {formatTxid} from '@/lib/crypto';
import {getErrorMessage} from '@/lib/utils';
import {formatGrains, parseGrains} from '@/lib/send-result';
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
  const {walletName, snapshot, syncWalletData} = useWalletStore();
  const [address, setAddress] = useState('');
  const [amount, setAmount] = useState('');
  const [rate, setRate] = useState('1000');
  const [review, setReview] = useState<PaymentReview>();
  const [pending, setPending] = useState<{txid: string; warning?: string}>();
  const [error, setError] = useState('');
  const [locked, setLocked] = useState(false);
  const [uncertain, setUncertain] = useState<{walletName: string; address: string; amount: number}>();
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

  async function unlock(form: HTMLFormElement) {
    if (busy) return;
    const password = new FormData(form).get('password');
    form.reset();
    if (!password || typeof password !== 'string') return;
    setBusy(true);
    try {
      await window.appBridge.wallet.unlockWallet(password, 3600);
      setLocked(false);
      setError('');
    } catch (err) {
      setError(getErrorMessage(err, 'Unable to unlock the wallet.'));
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
        submitting.current = false;
        setReview(undefined);
        setLocked(!!result.locked);
        setError(result.error);
        return;
      }
      setPending(result);
    } catch (err) {
      setUncertain({walletName, address: review.address, amount: review.quote.amount});
      setError(
        getErrorMessage(err, 'No reply from the wallet.') +
          ' Check Activity before sending again. A second payment could pay the recipient twice.'
      );
    } finally {
      setBusy(false);
      void syncWalletData(true);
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
              {uncertain && (
                <p className="text-sm">
                  {formatGrains(uncertain.amount)} to <span className="break-all font-mono">{uncertain.address}</span>
                </p>
              )}
              <Button className="w-full" onClick={() => navigate('/activity', {state: {uncertain}})}>
                Open Activity
              </Button>
            </>
          ) : locked ? (
            <form
              className="space-y-4"
              onSubmit={event => {
                event.preventDefault();
                void unlock(event.currentTarget);
              }}
            >
              <label htmlFor="unlock-password">Wallet password</label>
              <input
                id="unlock-password"
                type="password"
                name="password"
                autoComplete="current-password"
                className="w-full rounded-lg border border-gray-300 px-4 py-3"
                required
                disabled={busy}
              />
              <Button type="submit" className="w-full" disabled={busy}>
                Unlock wallet
              </Button>
            </form>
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
                <WalletInfo walletName={walletName} available={snapshot?.available} />
                <AddressInput address={address} onChange={setAddress} />
                <AmountInput amount={amount} onChange={setAmount} />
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
