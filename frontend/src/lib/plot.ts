import type { ColorEncoding } from './types'

const raw = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()

let probe: HTMLSpanElement | null = null
/** A token as a colour Plotly understands: var() and color-mix() (used by the theme) resolved to rgb / rgba. */
function solid(v: string): string {
  if (!v || /^(#|rgba?\()/i.test(v)) return v
  if (!probe) {
    probe = document.createElement('span')
    probe.style.display = 'none'
    document.body.appendChild(probe)
  }
  probe.style.color = ''
  probe.style.color = v
  const c = getComputedStyle(probe).color
  const m = /^color\(srgb ([\d.e+-]+) ([\d.e+-]+) ([\d.e+-]+)(?: \/ ([\d.e+-]+))?\)$/.exec(c)
  if (!m) return c
  const ch = (x: string) => Math.round(Math.min(1, Math.max(0, parseFloat(x))) * 255)
  return `rgba(${ch(m[1])},${ch(m[2])},${ch(m[3])},${m[4] ?? 1})`
}
const css = (name: string) => solid(raw(name))
const isDark = () => document.documentElement.dataset.theme !== 'light'

export const MUTED_LEVELS = new Set(['Other', '(missing)', 'Noise', 'Unassigned', 'Not modelled'])

export function palette(): string[] {
  return ['--c1', '--c2', '--c3', '--c4', '--c5', '--c6', '--c7', '--c8'].map(css)
}

export function tokens() {
  return {
    text: css('--text'),
    text2: css('--text-2'),
    text3: css('--text-3'),
    muted: css('--chart-muted'),
    grid: css('--chart-grid'),
    axis: css('--chart-axis'),
    surface: css('--surface'),
    well: css('--well'),
    accent: css('--c1'), // the highlighted series
    /* named data colours for fixed meanings (the theme's chart palette) */
    amber: css('--c7'), // yellow
    blue: css('--c2'), // dark blue-green
    green: css('--c5'), // light teal
    red: css('--critical'),
    orange: css('--c3'), // red
    /* sign of a correlation / coefficient, as in the diverging scale: teal positive, red negative */
    pos: css('--c1'),
    neg: css('--c3'),
    dark: isDark(),
    font: raw('--font-ui') || "'Segoe UI', sans-serif",
  }
}

const ramp = (prefix: string): [number, string][] => [0, 1, 2, 3, 4].map((i) => [i / 4, css(`--${prefix}-${i}`)])

/** Sequential scale of the theme (low -> high). */
export const sequentialScale = () => ramp('seq')

/** Diverging scale of the theme: negative <-> neutral <-> positive. */
export const divergingScale = () => ramp('div')

/** Missingness map: present (well) -> a few missing -> all missing. */
export const missingScale = (): [number, string][] => [[0, css('--well')], [0.001, css('--miss-1')], [0.5, css('--miss-2')], [1, css('--miss-3')]]

export function levelColor(level: string, index: number, enc?: ColorEncoding | null): string {
  if (enc?.colors?.[level]) return enc.colors[level]
  if (MUTED_LEVELS.has(level)) return tokens().muted
  const p = palette()
  return p[index % p.length]
}

/** Stable level -> color map for a list of levels (muted levels do not consume a palette slot). */
export function levelColors(levels: string[], fixed?: Record<string, string> | null): Record<string, string> {
  const out: Record<string, string> = {}
  const p = palette()
  let i = 0
  for (const lv of levels) {
    if (fixed?.[lv]) out[lv] = fixed[lv]
    else if (MUTED_LEVELS.has(lv)) out[lv] = tokens().muted
    else out[lv] = p[i++ % p.length]
  }
  return out
}

const AXIS_KEY = /^[xy]axis\d*$/

export function axisDefaults() {
  const t = tokens()
  return {
    gridcolor: t.grid,
    zerolinecolor: t.axis,
    linecolor: t.axis,
    tickcolor: t.axis,
    tickfont: { color: t.text3, size: 12 },
    title: { font: { color: t.text2, size: 13.5 }, standoff: 8 },
    automargin: true,
    showline: false,
    zeroline: false,
    ticks: '',
  }
}

function deepMerge(a: any, b: any): any {
  if (typeof a !== 'object' || a === null || Array.isArray(a)) return b
  const out = { ...a }
  for (const [k, v] of Object.entries(b || {})) {
    out[k] = typeof v === 'object' && v !== null && !Array.isArray(v) && typeof a[k] === 'object' ? deepMerge(a[k], v) : v
  }
  return out
}

export function layout(overrides: Record<string, any> = {}): Record<string, any> {
  const t = tokens()
  const base: Record<string, any> = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: t.font, color: t.text2, size: 13 },
    margin: { l: 56, r: 18, t: 16, b: 46 },
    hoverlabel: {
      bgcolor: css('--surface-hi'),
      bordercolor: css('--line-2'),
      font: { color: t.text, size: 12.5, family: t.font },
      align: 'left',
    },
    legend: {
      font: { color: t.text2, size: 12.5 },
      bgcolor: 'rgba(0,0,0,0)',
      itemsizing: 'constant',
      orientation: 'h',
      y: -0.18,
      x: 0,
    },
    colorway: palette(),
    hovermode: 'closest',
    dragmode: 'zoom',
    newselection: { line: { color: t.accent, width: 1.5, dash: 'dot' } },
    activeselection: { fillcolor: t.accent, opacity: 0.08 },
    modebar: { bgcolor: 'rgba(0,0,0,0)', color: t.text3, activecolor: t.accent, orientation: 'h' },
    barcornerradius: 0,
    xaxis: axisDefaults(),
    yaxis: axisDefaults(),
  }
  const merged = deepMerge(base, overrides)
  for (const key of Object.keys(overrides)) {
    if (AXIS_KEY.test(key) && !(key in base)) merged[key] = deepMerge(axisDefaults(), overrides[key])
  }
  return merged
}

export function hexToRgba(hex: string, alpha: number): string {
  const h = hex.replace('#', '')
  const n = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`
}

/** Scatter traces for points colored by an encoding (one trace per category -> clickable legend). */
export function coloredScatter(opts: {
  x: (number | null)[]
  y: (number | null)[]
  z?: (number | null)[]
  text: string[]
  enc: ColorEncoding | null | undefined
  size?: number
  /** per-point marker diameters (bubble chart); bubbles get translucent fills and outlines */
  sizes?: number[]
  gl?: boolean
  baseColor?: string
  hoverExtra?: string[]
  xName?: string
  yName?: string
}): any[] {
  const { x, y, z, text, enc } = opts
  const n = x.length
  const size = opts.size ?? (n > 20000 ? 3.5 : n > 5000 ? 5 : n > 1000 ? 6.5 : 8)
  const type = z ? 'scatter3d' : opts.gl === false ? 'scatter' : 'scattergl'
  const ring = withAlpha(css('--surface'), 0.6)
  const bubbles = !!opts.sizes
  const line = bubbles ? { width: 0.8, color: withAlpha(css('--surface'), 0.55) } : n > 5000 || z ? { width: 0 } : { width: 0.6, color: ring }
  const hov = `%{text}<br>${opts.xName ?? 'x'}: %{x:.4g}<br>${opts.yName ?? 'y'}: %{y:.4g}${z ? '<br>z: %{z:.4g}' : ''}`
  const base = (idx: number[] | null, name: string, color: any, extra: any = {}) => {
    const pick = <T,>(arr: T[] | undefined) => (arr ? (idx ? idx.map((i) => arr[i]) : arr) : undefined)
    return {
      type,
      mode: 'markers',
      name,
      x: pick(x),
      y: pick(y),
      ...(z ? { z: pick(z) } : {}),
      text: pick(text),
      customdata: idx ?? x.map((_, i) => i),
      hovertemplate: hov + (enc ? `<br>${enc.name}: %{meta}` : '') + '<extra></extra>',
      marker: { size: bubbles ? pick(opts.sizes) : z ? size * 0.6 : size, color, line, opacity: bubbles ? 0.62 : n > 20000 ? 0.7 : 0.9, ...extra },
    }
  }
  if (!enc) return [{ ...base(null, 'Observations', opts.baseColor ?? tokens().accent), showlegend: false }]
  if (enc.type === 'numeric') {
    const tr: any = base(null, enc.name, enc.values, {
      colorscale: sequentialScale(),
      cmin: enc.min,
      cmax: enc.max,
      showscale: true,
      colorbar: {
        thickness: 10,
        outlinewidth: 0,
        len: 0.8,
        tickfont: { color: tokens().text3, size: 11.5 },
        title: { text: enc.name, side: 'right', font: { color: tokens().text2, size: 12 } },
        ...(enc.datetime ? { tickformat: '' } : {}),
      },
    })
    tr.hovertemplate = hov + `<br>${enc.name}: %{marker.color:.4g}<extra></extra>`
    tr.showlegend = false
    return [tr]
  }
  const levels = enc.levels ?? []
  const colors = levelColors(levels, enc.colors)
  const groups: Record<string, number[]> = {}
  enc.values.forEach((v, i) => {
    const k = String(v)
    ;(groups[k] ||= []).push(i)
  })
  // draw muted levels first so real groups sit on top
  const order = [...levels].sort((a, b) => Number(MUTED_LEVELS.has(b)) - Number(MUTED_LEVELS.has(a)))
  return order
    .filter((lv) => groups[lv]?.length)
    .map((lv) => {
      const tr: any = base(groups[lv], `${lv}`, colors[lv])
      tr.meta = lv
      tr.legendrank = levels.indexOf(lv)
      if (MUTED_LEVELS.has(lv)) tr.marker.opacity = 0.45
      return tr
    })
}

/** Scale every font size in a figure (layout + traces); marker sizes are left untouched. */
export function scaleFonts<T>(obj: T, k: number, parentKey = ''): T {
  if (k === 1 || obj === null || typeof obj !== 'object') return obj
  if (Array.isArray(obj)) {
    if (obj.length > 64 && typeof obj[0] !== 'object') return obj
    return obj.map((v) => scaleFonts(v, k, parentKey)) as any
  }
  const isFont = /font$/i.test(parentKey)
  const out: any = {}
  for (const [key, v] of Object.entries(obj as any)) {
    if (isFont && key === 'size') out[key] = typeof v === 'number' ? v * k : Array.isArray(v) ? v.map((x: any) => (typeof x === 'number' ? x * k : x)) : v
    else if (v !== null && typeof v === 'object') out[key] = scaleFonts(v, k, key)
    else out[key] = v
  }
  return out
}

/** Global chart text size (applied to every font in every chart by <Plot>). */
export const CHART_TEXT_SCALE = 1.3

export function withAlpha(c: string, a: number): string {
  const rgb = toRgb(c)
  return rgb ? `rgba(${rgb},${a})` : c
}

function toRgb(c: string): string | null {
  const s = c.trim()
  let m = /^#([0-9a-f]{6})$/i.exec(s)
  if (m) {
    const n = parseInt(m[1], 16)
    return `${(n >> 16) & 255},${(n >> 8) & 255},${n & 255}`
  }
  m = /^#([0-9a-f]{3})$/i.exec(s)
  if (m) return m[1].split('').map((h) => parseInt(h + h, 16)).join(',')
  m = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i.exec(s)
  return m ? `${m[1]},${m[2]},${m[3]}` : null
}
