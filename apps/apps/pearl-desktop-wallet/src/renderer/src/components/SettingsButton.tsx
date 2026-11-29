import { useState } from 'react';
import { Settings } from 'lucide-react';
import { PeerSettingsModal } from './PeerSettingsModal';

export function SettingsButton({ disabled = false }: { disabled?: boolean }) {
  const [isModalOpen, setIsModalOpen] = useState(false);

  return (
    <>
      <button
        onClick={() => setIsModalOpen(true)}
        disabled={disabled}
        className="flex items-center gap-2 rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm text-gray-700 transition-colors hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-50"
        title="Settings"
      >
        <Settings className="h-4 w-4" />
        <span>Settings</span>
      </button>

      <PeerSettingsModal isOpen={isModalOpen && !disabled} onClose={() => setIsModalOpen(false)} />
    </>
  );
}

