// Register only the chart families actually used by the research workspace.
// This module stays lazy-loaded; opening Forecasts does not load ECharts.
import { init, use as registerCharts } from 'echarts/core';
import {
  BarChart,
  CandlestickChart,
  LineChart,
  TreemapChart,
} from 'echarts/charts';
import {
  AriaComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

registerCharts([
  LineChart,
  CandlestickChart,
  BarChart,
  TreemapChart,
  AriaComponent,
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  CanvasRenderer,
]);
export { init };
