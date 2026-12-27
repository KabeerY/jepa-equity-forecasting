'use client';
import type { RefObject } from 'react';
import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  Boxes,
  BrainCircuit,
  GitBranch,
  Microscope,
  ScanSearch,
  SlidersHorizontal,
} from 'lucide-react';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import type { Experiment } from '@/lib/project-api';

const names: Record<string, string> = {
  E01: 'First encoders',
  E02: 'Geometry checks',
  E03: 'ETF dependence',
  E04: 'Temporal benchmark',
  E05: 'Response targets',
  E06: 'Operator states',
  E07: 'Adaptation repair',
  E08: 'Policy response',
  E09: 'Anchor falsification',
  E10: 'Stock pilot',
  E11: 'Mean diagnosis',
  E12: 'Filing repair',
  E13: 'Persistence test',
  E14: 'Richer inputs',
  E15: 'Behavior completion',
  E16: 'Function targets',
  E17: 'Teacher checks',
  E18: 'Geometry repair',
  E19: 'Student comparison',
  E20: 'Transfer test',
  E21: 'Matched models',
  E22: 'Annual + serving',
  E23: 'Hybrid correction',
  E24: 'Dependence gate',
  E25: 'Forecast attribution',
};
const groups = [
  {
    phase: 'Foundations',
    title: 'Start with representations',
    lesson: 'Test the idea before adding complexity.',
    icon: Boxes,
    color: 'blue',
    ids: ['E01', 'E02', 'E03', 'E04'],
  },
  {
    phase: 'Response learning',
    title: 'Learn how stocks respond',
    lesson: 'Targets, timing and controls matter.',
    icon: BrainCircuit,
    color: 'violet',
    ids: ['E05', 'E06', 'E07', 'E08', 'E09'],
  },
  {
    phase: 'Company models',
    title: 'Bring in company information',
    lesson: 'Repair filings. Compare richer inputs.',
    icon: SlidersHorizontal,
    color: 'amber',
    ids: ['E10', 'E11', 'E12', 'E13', 'E14', 'E15'],
  },
  {
    phase: 'Function targets',
    title: 'Challenge the target encoder',
    lesson: 'Check numerical defects and usefulness.',
    icon: Microscope,
    color: 'rose',
    ids: ['E16', 'E17', 'E18', 'E19', 'E20'],
  },
  {
    phase: 'Current build',
    title: 'Build the working forecaster',
    lesson: 'Matched controls → annual fits → hybrid.',
    icon: GitBranch,
    color: 'green',
    ids: ['E21', 'E22', 'E23'],
  },
  {
    phase: 'Verification',
    title: 'Measure what earned the gain',
    lesson: 'Keep the results, including failed gates.',
    icon: ScanSearch,
    color: 'teal',
    ids: ['E24', 'E25'],
  },
];

export function ExperimentMap({
  items,
  selected,
  open,
  onOpenChange,
  onSelect,
  finalFocus,
}: {
  items: Experiment[];
  selected?: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onSelect: (id: string) => void;
  finalFocus: RefObject<HTMLButtonElement | null>;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="experiment-map-drawer" finalFocus={finalFocus}>
        <DialogHeader>
          <span className="journal-map-kicker">
            <GitBranch size={17} /> THE WHOLE JOURNEY
          </span>
          <DialogTitle>How the project took shape.</DialogTitle>
          <DialogDescription>
            Six chapters, {items.length} recorded stages. Click a study to open
            its evidence.
          </DialogDescription>
        </DialogHeader>
        <div className="experiment-map-grid">
          {groups.map((group, i) => (
            <section
              className={`experiment-map-chapter ${group.color}`}
              key={group.phase}
            >
              <header>
                <span className="chapter-icon">
                  <group.icon size={21} />
                </span>
                <div>
                  <small>
                    0{i + 1} · {group.phase}
                  </small>
                  <h3>{group.title}</h3>
                </div>
                {i % 2 === 0 ? (
                  <ArrowRight className="chapter-arrow" size={20} />
                ) : i < 5 ? (
                  <ArrowDown className="chapter-arrow" size={20} />
                ) : null}
              </header>
              <div className="experiment-map-nodes">
                {group.ids.map((id) => {
                  const study = items.find((item) => item.id === id);
                  return (
                    <button
                      key={id}
                      disabled={!study}
                      aria-label={`${id}: ${study?.title ?? names[id]}`}
                      aria-pressed={selected === id}
                      onClick={() => onSelect(id)}
                    >
                      <span>{id}</span>
                      <strong>{names[id]}</strong>
                      <ArrowUpRight size={13} />
                    </button>
                  );
                })}
              </div>
              <p>{group.lesson}</p>
            </section>
          ))}
        </div>
        <footer>
          <span>
            <i /> Working build
          </span>
          <p>
            Grouped research sequence, including revisions and negative
            findings. These stages are not 25 independent successful models.
          </p>
        </footer>
      </DialogContent>
    </Dialog>
  );
}
