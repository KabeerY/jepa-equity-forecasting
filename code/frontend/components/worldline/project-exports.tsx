'use client';

import { createContext, useCallback, useContext, useState } from 'react';
import { CheckCircle2, FolderOpen, TriangleAlert, X } from 'lucide-react';

type ExportKind = 'forecasts' | 'inputs' | 'simulations' | 'market';
type Notice = { path?: string; error?: string };
const ExportContext = createContext<
  (kind: ExportKind, payload: unknown) => Promise<string | undefined>
>(async () => undefined);

export function ProjectExportProvider({
  children,
}: {
  children: React.ReactNode;
}) {
  const [notice, setNotice] = useState<Notice | null>(null);
  const save = useCallback(async (kind: ExportKind, payload: unknown) => {
    try {
      const root =
        process.env.NEXT_PUBLIC_WORLDLINE_API_URL ??
        'http://127.0.0.1:8000/api/v1';
      const response = await fetch(`${root}/exports`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind, payload }),
      });
      const result = (await response.json()) as {
        detail?: unknown;
        relative_path?: unknown;
      };
      if (!response.ok)
        throw new Error(
          typeof result.detail === 'string'
            ? result.detail
            : 'The project export could not be saved.',
        );
      if (typeof result.relative_path !== 'string')
        throw new Error('The export response did not include a saved path.');
      setNotice({ path: result.relative_path });
      return result.relative_path;
    } catch (error) {
      setNotice({
        error:
          error instanceof Error
            ? error.message
            : 'The project export could not be saved.',
      });
    }
  }, []);
  return (
    <ExportContext.Provider value={save}>
      {children}
      {notice && (
        <div
          className={`research-export-notice ${notice.error ? 'is-error' : ''}`}
          role={notice.error ? 'alert' : 'status'}
        >
          {notice.error ? (
            <TriangleAlert size={20} />
          ) : (
            <CheckCircle2 size={20} />
          )}
          <div>
            <strong>
              {notice.error
                ? 'Export could not be saved'
                : 'Saved in the project folder'}
            </strong>
            {notice.error ? (
              <p>{notice.error}</p>
            ) : (
              <p>
                <FolderOpen size={13} />
                <code>{notice.path}</code>
              </p>
            )}
          </div>
          <button
            aria-label="Dismiss export notification"
            onClick={() => setNotice(null)}
          >
            <X size={17} />
          </button>
        </div>
      )}
    </ExportContext.Provider>
  );
}

export function useProjectExport() {
  return useContext(ExportContext);
}
