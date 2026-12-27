import type { Metadata } from 'next';
import { Geist, Geist_Mono } from 'next/font/google';
import './globals.css';
import './research.css';
import './project.css';
import './market.css';
import './market-refinements.css';
import { DashboardThemeProvider } from '@/components/worldline/dashboard-theme';
import { ProjectExportProvider } from '@/components/worldline/project-exports';

const geistSans = Geist({
  variable: '--font-geist-sans',
  subsets: ['latin'],
});

const geistMono = Geist_Mono({
  variable: '--font-geist-mono',
  subsets: ['latin'],
});

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL ?? 'http://localhost:3000',
  ),
  title: 'JEPA Equity Forecasting — Stocks & Forecasts',
  description:
    'Explore stock charts, a market heatmap and equity-return forecasts, with an interactive view of the model behind them.',
  icons: {
    icon: '/favicon.svg',
  },
  openGraph: {
    title: 'JEPA Equity Forecasting — Stocks & Forecasts',
    description:
      'Company return distributions, with the uncertainty and data provenance in view.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'JEPA Equity Forecasting — Stocks & Forecasts',
    description:
      'Company return distributions, with the uncertainty and data provenance in view.',
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html:
              "try{document.documentElement.dataset.theme=localStorage.getItem('worldline-theme')==='dark'?'dark':'light'}catch(e){document.documentElement.dataset.theme='light'}",
          }}
        />
      </head>
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased`}
      >
        <DashboardThemeProvider>
          <ProjectExportProvider>{children}</ProjectExportProvider>
        </DashboardThemeProvider>
      </body>
    </html>
  );
}
