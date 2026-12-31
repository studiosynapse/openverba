'use client'

import React, { createContext, useContext, useCallback, useEffect } from 'react';
import { UpdateInfo, openReleasesPage } from '@/services/updateService';

// Round 27 (public repo): OpenVerba has no signed updater feed yet.
// The previous background Tauri-updater check (which had no endpoint and
// failed on every start) is gone: the tray item "Check for Updates" and the
// About button open the GitHub Releases page in the browser.

interface UpdateCheckContextType {
  updateInfo: UpdateInfo | null;
  isChecking: boolean;
  checkForUpdates: (force?: boolean) => Promise<void>;
  showUpdateDialog: () => void;
}

const UpdateCheckContext = createContext<UpdateCheckContextType | undefined>(undefined);

export function UpdateCheckProvider({ children }: { children: React.ReactNode }) {
  const checkForUpdates = useCallback(async () => {
    try {
      await openReleasesPage();
    } catch (error) {
      console.error('Failed to open releases page:', error);
    }
  }, []);

  const showUpdateDialog = useCallback(() => {
    // No in-app updater dialog anymore; updates live on GitHub Releases.
    checkForUpdates();
  }, [checkForUpdates]);

  // Listen for tray menu events
  useEffect(() => {
    const handleTrayCheck = () => {
      checkForUpdates();
    };

    window.addEventListener('check-updates-from-tray', handleTrayCheck);
    return () => window.removeEventListener('check-updates-from-tray', handleTrayCheck);
  }, [checkForUpdates]);

  return (
    <UpdateCheckContext.Provider
      value={{
        updateInfo: null,
        isChecking: false,
        checkForUpdates,
        showUpdateDialog,
      }}
    >
      {children}
    </UpdateCheckContext.Provider>
  );
}

export function useUpdateCheckContext() {
  const context = useContext(UpdateCheckContext);
  if (context === undefined) {
    throw new Error('useUpdateCheckContext must be used within UpdateCheckProvider');
  }
  return context;
}
