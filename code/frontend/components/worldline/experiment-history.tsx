'use client';

import { useEffect, useState, useRef } from 'react';
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  CheckCircle2,
  Clock3,
  Cpu,
  Database,
  Layers3,
  LoaderCircle,
  Search,
  GitBranch,
} from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import {
  experimentCatalog,
  experimentDetails,
  type Experiment,
} from '@/lib/project-api';
import { ExperimentMap } from './experiment-map';

export function ExperimentHistory() {
  const [items, setItems] = useState<Experiment[]>([]);
  const [selected, setSelected] = useState('E21');
  const [phase, setPhase] = useState('All stages');
  const [query, setQuery] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [notes, setNotes] = useState<Experiment | null>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [mapOpen, setMapOpen] = useState(false);
  const mapTrigger = useRef<HTMLButtonElement>(null);
  const readTrigger = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    let active = true;
    void experimentCatalog()
      .then((d) => {
        if (active) setItems(d.items);
      })
      .catch((e) => {
        if (active)
          setError(e instanceof Error ? e.message : 'History unavailable');
      });
    return () => {
      active = false;
    };
  }, []);
  const phases = ['All stages', ...new Set(items.map((i) => i.phase))];
  const filtered = items.filter(
    (i) =>
      (phase === 'All stages' || i.phase === phase) &&
      `${i.id} ${i.title} ${i.question} ${i.data}`
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  const current = filtered.find((i) => i.id === selected) ?? filtered[0];
  async function read() {
    if (!current) return;
    setOpen(true);
    setLoading(true);
    setNotes(null);
    try {
      setNotes(await experimentDetails(current.id));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Notes unavailable');
    } finally {
      setLoading(false);
    }
  }
  return (
    <div className="project-experiments">
      <div className="project-section-title">
        <div>
          <span className="project-eyebrow">THE RESEARCH JOURNEY</span>
          <h1>Built through experiments.</h1>
          <p>
            What was tried, what was learned, and how the current model took
            shape.
          </p>
        </div>
        <div className="journal-title-actions">
          <span className="project-tag">
            {items.length || '—'} recorded stages
          </span>
          <button
            className="journal-map-button"
            ref={mapTrigger}
            aria-expanded={mapOpen}
            onClick={() => setMapOpen(true)}
          >
            <GitBranch size={18} /> Journey map <ArrowUpRight size={16} />
          </button>
        </div>
      </div>
      <div className="project-experiment-intro">
        <BookOpen size={19} />
        <p>
          These are historical research stages, including constructions,
          training campaigns and verification studies. Each stage keeps its
          original method, findings and evidence limits.
        </p>
      </div>
      {error && (
        <p className="project-error" role="alert">
          {error}
        </p>
      )}
      <div className="project-experiment-filters">
        <label>
          <Search size={16} />
          <input
            aria-label="Search experiments"
            placeholder="Search a question, model or dataset…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <select
          aria-label="Experiment phase"
          value={phase}
          onChange={(e) => setPhase(e.target.value)}
        >
          {phases.map((p) => (
            <option key={p}>{p}</option>
          ))}
        </select>
        <span>{filtered.length} stages</span>
      </div>
      <div className="project-experiment-layout">
        <nav
          className="project-experiment-timeline"
          aria-label="Recorded experiments"
        >
          {filtered.map((item) => (
            <button
              key={item.id}
              aria-pressed={current?.id === item.id}
              className={current?.id === item.id ? 'is-active' : ''}
              onClick={() => setSelected(item.id)}
            >
              <span className="project-stage-number">{item.id}</span>
              <span>
                <small>{item.phase}</small>
                <strong>
                  {item.title.replace(
                    /^(August|September|October|November)\s+(\d+[–-]?\d*\s+)?/,
                    '',
                  )}
                </strong>
              </span>
              <ArrowUpRight size={15} />
            </button>
          ))}
        </nav>
        {current ? (
          <article className="project-card project-experiment-detail">
            <div className="project-card-top">
              <span className="project-eyebrow">
                {current.id} · {current.phase}
              </span>
              <span className="project-tag">Recorded study</span>
            </div>
            <h2>{current.question}</h2>
            <p className="project-study-title">{current.title}</p>
            <div
              className="project-experiment-architecture"
              aria-label={`${current.id} method diagram`}
            >
              {current.architecture.map((node, i) => (
                <div key={node}>
                  <span>
                    <Layers3 size={18} />
                    {node}
                  </span>
                  {i < current.architecture.length - 1 && (
                    <ArrowRight size={15} />
                  )}
                </div>
              ))}
            </div>
            <div className="project-study-finding">
              <CheckCircle2 size={20} />
              <div>
                <span>WHAT THIS STAGE ESTABLISHED</span>
                <p>{current.finding}</p>
              </div>
            </div>
            <dl className="project-study-facts">
              <div>
                <dt>
                  <Database size={16} />
                  Data & scale
                </dt>
                <dd>{current.data}</dd>
              </div>
              <div>
                <dt>
                  <Cpu size={16} />
                  Recorded compute
                </dt>
                <dd>{current.compute}</dd>
              </div>
              <div>
                <dt>
                  <Clock3 size={16} />
                  Recorded time
                </dt>
                <dd>{current.duration}</dd>
              </div>
            </dl>
            <button
              className="research-button"
              ref={readTrigger}
              onClick={() => void read()}
            >
              <BookOpen size={16} /> Read the recorded findings{' '}
              <ArrowUpRight size={15} />
            </button>
            <details className="project-study-sources">
              <summary>Evidence and implementation references</summary>
              {current.readouts.map((p) => (
                <code key={p}>{p}</code>
              ))}
              {current.code.map((p) => (
                <code key={p}>{p}</code>
              ))}
              <p>{current.evidence_scope}</p>
            </details>
            <p className="project-caption">
              Compute and elapsed time are shown only where the retained summary
              records them. Missing timing information is not estimated from
              model size.
            </p>
          </article>
        ) : (
          <section className="project-card project-empty">
            <Search size={28} />
            <h2>No stages match.</h2>
            <p>Try a different question or choose All stages.</p>
          </section>
        )}
      </div>
      <ExperimentMap
        items={items}
        selected={current?.id}
        open={mapOpen}
        onOpenChange={setMapOpen}
        finalFocus={mapTrigger}
        onSelect={(id) => {
          setQuery('');
          setPhase('All stages');
          setSelected(id);
          setMapOpen(false);
        }}
      />
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent
          className="project-findings-dialog"
          finalFocus={readTrigger}
        >
          <DialogHeader>
            <span className="project-eyebrow">ORIGINAL RECORDED FINDINGS</span>
            <DialogTitle>
              {notes?.title ?? current?.title ?? 'Experiment'}
            </DialogTitle>
            <DialogDescription>
              The saved study narrative, including its controls, limitations and
              negative results.
            </DialogDescription>
          </DialogHeader>
          {loading ? (
            <div className="project-empty">
              <LoaderCircle className="is-spinning" size={25} />
            </div>
          ) : (
            <div className="project-recorded-prose">
              {notes?.narrative && <RecordedProse text={notes.narrative} />}
            </div>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}

function Inline({ text }: { text: string }) {
  return (
    <>
      {text
        .split(/\*\*(.*?)\*\*/g)
        .map((part, i) =>
          i % 2 ? (
            <strong key={i}>{part.replaceAll('`', '')}</strong>
          ) : (
            <span key={i}>{part.replaceAll('`', '')}</span>
          ),
        )}
    </>
  );
}
function RecordedProse({ text }: { text: string }) {
  return (
    <>
      {text.split(/\n\s*\n/).map((block, i) => {
        const lines = block.split('\n').filter(Boolean);
        if (block.startsWith('#'))
          return <h3 key={i}>{block.replace(/^#+\s*/, '')}</h3>;
        if (lines.every((l) => l.trim().startsWith('|'))) {
          const rows = lines.filter((l) => !/^\s*\|[\s:|-]+\|\s*$/.test(l));
          return (
            <div className="project-evidence-table" key={i}>
              <table>
                <tbody>
                  {rows.map((r, n) => (
                    <tr key={n}>
                      {r
                        .split('|')
                        .slice(1, -1)
                        .map((c, j) => (
                          <td key={j}>
                            <Inline text={c.trim()} />
                          </td>
                        ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        if (lines.every((l) => /^\s*([-*]|\d+\.)\s/.test(l)))
          return (
            <ul key={i}>
              {lines.map((l, n) => (
                <li key={n}>
                  <Inline text={l.replace(/^\s*([-*]|\d+\.)\s/, '')} />
                </li>
              ))}
            </ul>
          );
        return (
          <p key={i}>
            <Inline text={lines.join(' ')} />
          </p>
        );
      })}
    </>
  );
}
