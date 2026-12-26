import type { EChartsOption } from 'echarts';

const darkColors: Record<string, string> = {
  '#526555': '#acbdca',
  '#fffefa': '#172330',
  '#dfe5dc': '#354555',
  '#243d32': '#e3ebf0',
  '#a5b5a9': '#728995',
  '#2a5141': '#215b48',
  '#2d705b': '#70ddb1',
  '#72826a': '#acbdca',
  '#e8ede2': '#2a3b4b',
  '#94a489': '#8da3b3',
  '#94a087': '#8da3b3',
  '#3b7c5e': '#70ddb1',
  '#a66d59': '#ee9b8d',
  '#cad6bc': '#59725e',
  '#e9eee2': '#2a3b4b',
  '#658458': '#86c5a5',
  '#b59669': '#d8b476',
  '#2d6a50': '#70ddb1',
  '#88a26d': '#b8cc91',
  '#708765': '#a9bcc8',
  '#6e8563': '#a9bcc8',
  '#e6ebdf': '#2a3b4b',
  '#294531': '#e3ebf0',
  '#76866e': '#adbdca',
  '#8b9a80': '#9aacbc',
  '#e2e8dc': '#354555',
  '#e9eee3': '#2a3b4b',
  '#c48a76': '#db9583',
  '#649375': '#68bf99',
  '#dfc3b2': '#a76e5e',
  '#b6cfaa': '#518f73',
  '#548b69': '#70ddb1',
  '#bf7e6b': '#ee9b8d',
  '#728078': '#aebfcb',
  '#839087': '#94a8b8',
  '#afbbb2': '#79909f',
  '#e0bbaa': '#a16a5b',
  '#b8cdb9': '#53876d',
  '#b48e52': '#d9b772',
  '#e9ede6': '#2a3b4b',
};

/** Preserve data and formatter functions while recolouring canvas primitives. */
export function chartForTheme(
  option: EChartsOption,
  theme: 'light' | 'dark',
): EChartsOption {
  if (theme === 'light') return option;
  function visit(value: unknown): unknown {
    if (typeof value === 'string')
      return darkColors[value.toLowerCase()] ?? value;
    if (Array.isArray(value)) return value.map(visit);
    if (value && typeof value === 'object')
      return Object.fromEntries(
        Object.entries(value).map(([key, item]) => [key, visit(item)]),
      );
    return value;
  }
  return {
    ...(visit(option) as EChartsOption),
    backgroundColor: 'transparent',
  };
}
