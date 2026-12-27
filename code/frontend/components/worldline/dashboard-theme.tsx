'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react';

type Theme = 'light' | 'dark';
const ThemeContext = createContext<{ theme: Theme; toggleTheme: () => void }>({
  theme: 'light',
  toggleTheme: () => {},
});

export function DashboardThemeProvider({
  children,
}: {
  children: React.ReactNode;
}) {
  const [theme, setTheme] = useState<Theme>('light');
  useEffect(() => {
    const sync = () =>
      setTheme(
        document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
      );
    const timer = window.setTimeout(sync, 0);
    const storage = (event: StorageEvent) => {
      if (event.key !== 'worldline-theme') return;
      document.documentElement.dataset.theme =
        event.newValue === 'dark' ? 'dark' : 'light';
      sync();
    };
    window.addEventListener('storage', storage);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('storage', storage);
    };
  }, []);
  const toggleTheme = useCallback(() => {
    const next = theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try {
      window.localStorage.setItem('worldline-theme', next);
    } catch {
      /* Theme still works without storage. */
    }
    setTheme(next);
  }, [theme]);
  const value = useMemo(() => ({ theme, toggleTheme }), [theme, toggleTheme]);
  return (
    <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
  );
}

export function useDashboardTheme() {
  return useContext(ThemeContext);
}
