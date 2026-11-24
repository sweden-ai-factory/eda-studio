/* Chart export: PNG / SVG files and clipboard images, optionally re-coloured
 * for documents (white background, light-theme ink and palette). */
import Plotly from 'plotly.js-dist-min'
import { divergingScale, missingScale, palette, sequentialScale, tokens, withAlpha } from './plot'
import { saveContent } from './native'
import { notify, notifyError, useApp } from './store'

const PREF_KEY = 'eda-export-white'

export function exportWhite(): boolean {
  try {
    return localStorage.getItem(PREF_KEY) !== '0' // default: white, as most exports go into documents
  } catch {
    return true
  }
}

export function setExportWhite(v: boolean) {
  try {
    localStorage.setItem(PREF_KEY, v ? '1' : '0')
  } catch {
    /* ignore */
  }
}

const norm = (s: string) => s.replace(/\s+/g, '').toLowerCase()

/** Colour tokens + palettes of a theme, read without a visible re-render. */
function readTheme(theme: 'dark' | 'light') {
  const root = document.documentElement
  const prev = root.dataset.theme
  root.dataset.theme = theme
  const t = tokens()
  const res = { t, pal: palette(), seq: sequentialScale().map((x) => x[1]), div: divergingScale().map((x) => x[1]), miss: missingScale().map((x) => x[1]) }
  root.dataset.theme = prev
  return res
}

/** Map every dark-theme colour string used by our charts to its light-theme counterpart. */
function darkToLightMap(): Map<string, string> {
  const d = readTheme('dark')
  const l = readTheme('light')
  const m = new Map<string, string>()
  const add = (a: string, b: string) => a && b && m.set(norm(a), b)
  for (const k of ['text', 'text2', 'text3', 'muted', 'grid', 'axis', 'surface', 'well', 'accent', 'amber', 'red', 'orange'] as const) add(d.t[k] as string, l.t[k] as string)
  d.pal.forEach((c, i) => add(c, l.pal[i]))
  d.seq.forEach((c, i) => add(c, l.seq[i]))
  d.div.forEach((c, i) => add(c, l.div[i]))
  d.miss.forEach((c, i) => add(c, l.miss[i]))
  // marker rings drawn in the surface colour
  for (const a of [0.55, 0.6]) add(withAlpha(d.t.surface, a), withAlpha(l.t.surface, a))
  return m
}

function remap<T>(obj: T, m: Map<string, string>, seen = new WeakMap()): T {
  if (typeof obj === 'string') return (m.get(norm(obj)) ?? obj) as any
  if (obj === null || typeof obj !== 'object') return obj
  if (ArrayBuffer.isView(obj)) return obj
  if (seen.has(obj as any)) return seen.get(obj as any)
  if (Array.isArray(obj)) {
    // long numeric arrays (the data itself) are returned as-is for speed
    if (obj.length > 64 && typeof obj[0] === 'number') return obj
    const out: any[] = []
    seen.set(obj as any, out)
    for (const v of obj) out.push(remap(v, m, seen))
    return out as any
  }
  const out: any = {}
  seen.set(obj as any, out)
  for (const [k, v] of Object.entries(obj as any)) out[k] = remap(v, m, seen)
  return out
}

function figureFor(gd: any, white: boolean) {
  const data = gd.data
  const layout = { ...gd.layout }
  delete layout.datarevision
  const dark = tokens().dark
  if (white) {
    const m = dark ? darkToLightMap() : new Map<string, string>()
    const d2 = dark ? remap(data, m) : data
    const l2 = dark ? remap(layout, m) : layout
    return { data: d2, layout: { ...l2, paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff' } }
  }
  const bg = tokens().surface
  return { data, layout: { ...layout, paper_bgcolor: bg, plot_bgcolor: bg } }
}

export async function chartImage(gd: any, format: 'png' | 'svg', white = exportWhite()): Promise<string> {
  const w = gd?._fullLayout?.width || 900
  const h = gd?._fullLayout?.height || 600
  const fig = figureFor(gd, white)
  return Plotly.toImage(fig as any, { format, width: w, height: h, scale: format === 'png' ? 2 : 1 } as any)
}

function fileBase(name: string) {
  const project = useApp.getState().projectName || useApp.getState().summary?.name.replace(/\.[^.]+$/, '') || ''
  const safe = (s: string) => s.replace(/[\\/:*?"<>|]+/g, '_').replace(/\s+/g, '_')
  return safe(project ? `${project}_${name}` : name)
}

export async function saveChart(gd: any, name: string, format: 'png' | 'svg') {
  try {
    const url = await chartImage(gd, format)
    const content = format === 'svg' ? decodeURIComponent(url.split(',', 2)[1]) : url
    const path = await saveContent(`${fileBase(name)}.${format}`, content, format)
    if (path) notify('Chart saved', path)
  } catch (e) {
    notifyError(e)
  }
}

export async function copyChart(gd: any) {
  try {
    const url = await chartImage(gd, 'png')
    let ok = false
    try {
      const blob = await (await fetch(url)).blob()
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })])
      ok = true
    } catch {
      // the browser refused clipboard access (e.g. the tab was not focused)
    }
    if (ok) notify('Chart copied', 'Paste it into PowerPoint, Word, Teams…')
    else notify('Could not copy the chart', 'Use “Save as PNG…” instead.', 'warn')
  } catch (e) {
    notifyError(e)
  }
}

// debugging hook: render any chart element to an image from the dev tools
;(window as any).__edaChartImage = chartImage
