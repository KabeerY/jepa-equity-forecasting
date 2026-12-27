'use client';
import { useCallback, useEffect, useState, useRef } from 'react';
import {
  ChartNoAxesCombined,
  Workflow,
  Layers3,
  Moon,
  Sun,
  ArrowUpRight,
  RefreshCw,
  Grid2X2,
} from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { useDashboardTheme } from './dashboard-theme';
import { ForecastWorkspace } from './forecast-workspace';
import { ModelJourney } from './model-journey';
import { ExperimentHistory } from './experiment-history';
import { MarketMapPage } from './market-map-page';
import {
  projectSummary,
  type ForecastContext,
  type ProjectSection,
  type ProjectSummary,
} from '@/lib/project-api';
const navigation = [
  { id: 'forecasts', name: 'Markets', icon: ChartNoAxesCombined },
  { id: 'heatmap', name: 'Heatmap', icon: Grid2X2 },
  { id: 'journey', name: 'The model', icon: Workflow },
  { id: 'experiments', name: 'Research journal', icon: Layers3 },
] as const;
export function ProjectDashboard() {
  const { theme, toggleTheme } = useDashboardTheme();
  const [section, setSection] = useState<ProjectSection>('forecasts');
  const [project, setProject] = useState<ProjectSummary | null>(null);
  const [context, setContext] = useState<ForecastContext | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [about, setAbout] = useState(false);
  const [requestedStock, setRequestedStock] = useState<{
    ticker: string;
    request: number;
  } | null>(null);
  const aboutTrigger = useRef<HTMLButtonElement>(null);
  const aboutTitle = useRef<HTMLHeadingElement>(null);
  const load = useCallback(async () => {
    try {
      setProject(await projectSummary());
      setError(null);
    } catch (e) {
      setError(
        e instanceof Error ? e.message : 'The local API is unavailable.',
      );
    }
  }, []);
  useEffect(() => {
    const start = window.setTimeout(() => void load(), 0);
    const timer = window.setInterval(() => void load(), 60000);
    return () => {
      window.clearTimeout(start);
      window.clearInterval(timer);
    };
  }, [load]);
  const navigate = useCallback((next: ProjectSection) => {
    setSection(next);
    window.scrollTo({ top: 0, behavior: 'instant' });
  }, []);
  return (
    <div className="research-app project-app market-app">
      <a className="research-skip" href="#project-main">
        Skip to application
      </a>
      <header className="market-header">
        <button
          className="market-brand"
          onClick={() => navigate('forecasts')}
          aria-label="JEPA Equity Forecasting markets"
        >
          <span>
            <ChartNoAxesCombined size={22} />
          </span>
          JEPA Equity<span className="market-brand-dot">.</span>
        </button>
        <nav aria-label="Application navigation">
          {navigation.map(({ id, name, icon: Icon }) => (
            <button
              key={id}
              onClick={() => navigate(id)}
              aria-current={section === id ? 'page' : undefined}
            >
              <Icon size={17} />
              {name}
            </button>
          ))}
        </nav>
        <div className="market-header-actions">
          <span className={`market-service ${error ? 'offline' : ''}`}>
            <i />
            {error ? 'API offline' : 'Daily market data'}
          </span>
          <button
            className="research-icon-button"
            onClick={toggleTheme}
            aria-label={
              theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'
            }
          >
            {theme === 'dark' ? <Sun size={19} /> : <Moon size={19} />}
          </button>
          <button
            className="market-about-button"
            ref={aboutTrigger}
            onClick={() => setAbout(true)}
          >
            About <ArrowUpRight size={14} />
          </button>
        </div>
      </header>
      <main
        id="project-main"
        className={`market-main ${section !== 'forecasts' ? 'market-secondary' : ''}`}
        tabIndex={-1}
      >
        {error && (
          <div className="project-error" role="alert">
            {error}
            <button className="research-button" onClick={() => void load()}>
              <RefreshCw size={15} /> Retry
            </button>
          </div>
        )}
        <div hidden={section !== 'forecasts'}>
          <ForecastWorkspace
            project={project}
            requestedExample={0}
            onContext={setContext}
            onNavigate={navigate}
            requestedStock={requestedStock}
          />
        </div>
        {section === 'heatmap' && (
          <MarketMapPage
            onSelect={(ticker) => {
              setRequestedStock({ ticker, request: Date.now() });
              navigate('forecasts');
            }}
          />
        )}
        {section === 'journey' && (
          <ModelJourney
            project={project}
            context={context}
            onForecast={() => navigate('forecasts')}
          />
        )}
        {section === 'experiments' && <ExperimentHistory />}
      </main>
      <Dialog open={about} onOpenChange={setAbout}>
        <DialogContent
          className="market-about-dialog"
          finalFocus={aboutTrigger}
          initialFocus={aboutTitle}
        >
          <DialogHeader>
            <DialogTitle ref={aboutTitle} tabIndex={-1}>
              About JEPA Equity Forecasting
            </DialogTitle>
            <DialogDescription>
              Daily stock charts and probabilistic forecasts.
            </DialogDescription>
          </DialogHeader>
          <p>
            Explore daily stock prices, compare JEPA and PCA forecasts, and
            inspect the information behind each prediction.
          </p>
          <div>
            <strong>{project?.coverage.supported ?? '—'} companies</strong>
            <span>1, 5 and 20-session forecasts</span>
          </div>
          <p>
            Prices are dated daily closes. Predictions use saved model weights.
            The model walkthrough explains the architecture; the research
            journal records the experiments and their findings.
          </p>
          <button
            className="terminal-predict"
            onClick={() => {
              setAbout(false);
              navigate('journey');
            }}
          >
            Explore the model <ArrowUpRight size={16} />
          </button>
        </DialogContent>
      </Dialog>
    </div>
  );
}
