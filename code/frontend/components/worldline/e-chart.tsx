'use client';

import type { EChartsOption, EChartsType } from 'echarts';
import { useEffect, useRef } from 'react';
import { useDashboardTheme } from '@/components/worldline/dashboard-theme';
import { chartForTheme } from '@/lib/chart-theme';

export function EChart({
  option,
  className,
  label,
  onPointClick,
}: {
  option: EChartsOption;
  className?: string;
  label?: string;
  onPointClick?: (event: { dataIndex?: number; name?: string }) => void;
}) {
  const chartRef = useRef<HTMLDivElement>(null);
  const { theme } = useDashboardTheme();

  useEffect(() => {
    let disposed = false;
    let chart: EChartsType | undefined;

    void import('./echarts-runtime').then((echarts) => {
      if (!chartRef.current || disposed) return;
      chart = echarts.init(
        chartRef.current,
        theme === 'dark' ? 'dark' : undefined,
        { renderer: 'canvas' },
      );
      chart.setOption(chartForTheme(option, theme), { notMerge: true });
      if (onPointClick)
        chart.on('click', (event: unknown) => {
          const point = event as { dataIndex?: unknown; name?: unknown };
          onPointClick({
            dataIndex:
              typeof point.dataIndex === 'number' ? point.dataIndex : undefined,
            name: typeof point.name === 'string' ? point.name : undefined,
          });
        });
    });

    const resizeObserver = new ResizeObserver(() => chart?.resize());
    if (chartRef.current) resizeObserver.observe(chartRef.current);

    return () => {
      disposed = true;
      resizeObserver.disconnect();
      chart?.dispose();
    };
  }, [option, onPointClick, theme]);

  return (
    <div
      ref={chartRef}
      className={className}
      role={label ? 'img' : undefined}
      aria-label={label}
    />
  );
}
