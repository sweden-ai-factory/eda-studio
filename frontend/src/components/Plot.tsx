import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Check, Copy, FileImage, FileCode2 } from 'lucide-react'
import Plotly from 'plotly.js-dist-min'
import { useApp } from '../lib/store'
import { copyChart, exportWhite, saveChart, setExportWhite } from '../lib/exportChart'
import { CHART_TEXT_SCALE, scaleFonts } from '../lib/plot'

export interface SelectionEvent {
  lasso?: { x: number[]; y: number[] }
  range?: { x: number[]; y: number[] }
  points: { curve: number; index: number; custom: any }[]
}

interface Props {
  data: any[]
  layout: Record<string, any>
  config?: Record<string, any>
  className?: string
  style?: React.CSSProperties
  exportName?: string
  onSelected?: (e: SelectionEvent) => void
  onClick?: (p: { curve: number; index: number; custom: any; x: any; y: any }) => void
  onLegendClick?: (name: string) => boolean
  revision?: number | string
}

const EXPORT_ICON = {
  width: 24,
  height: 24,
  path: 'M12 3v11m0 0l-4-4m4 4l4-4M5 17v2a2 2 0 002 2h10a2 2 0 002-2v-2',
  transform: 'matrix(1 0 0 1 0 0)',
}

const debugPlots = () => {
  try {
    return localStorage.getItem('eda-debug-plots') === '1'
  } catch {
    return false
  }
}

export default function Plot({ data, layout, config, className, style, exportName = 'plot', onSelected, onClick, revision }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const theme = useApp((s) => s.theme)
  const handlers = useRef({ onSelected, onClick })
  handlers.current = { onSelected, onClick }
  // Plotly.react only recalculates traces when `datarevision` changes, so bump it for every new data object
  // (a constant revision with new arrays leaves the WebGL renderer working on stale geometry and can hang it)
  const dataGen = useRef<{ data: any[] | null; n: number }>({ data: null, n: 0 })
  // Plotly updates are asynchronous; overlapping react/resize calls on one plot can wedge Plotly.
  // Serialise them: while one runs, only the latest requested job is kept and runs next.
  const queue = useRef<{ running: boolean; pending: (() => any) | null; alive: boolean }>({ running: false, pending: null, alive: true })
  const schedule = (job: () => any) => {
    const q = queue.current
    if (q.running) {
      q.pending = job
      return
    }
    q.running = true
    const run = (j: () => any) => {
      Promise.resolve()
        .then(j)
        .catch((e) => console.warn('plot update failed', e))
        .finally(() => {
          const next = q.pending
          q.pending = null
          if (next && q.alive) run(next)
          else q.running = false
        })
    }
    run(job)
  }

  useEffect(() => {
    const el = ref.current as any
    if (!el) return
    const exportBtn = (fmt: 'png' | 'svg') => ({
      name: `Save as ${fmt.toUpperCase()} (or right-click the chart)`,
      icon: EXPORT_ICON,
      click: (gd: any) => saveChart(gd, exportName, fmt),
    })
    const cfg = {
      displaylogo: false,
      responsive: false,
      scrollZoom: false,
      doubleClick: 'reset+autosize',
      modeBarButtonsToRemove: ['toImage', 'sendDataToCloud', 'autoScale2d', 'toggleSpikelines', 'hoverClosestCartesian', 'hoverCompareCartesian'],
      modeBarButtonsToAdd: [exportBtn('png'), exportBtn('svg')],
      ...config,
    } as any
    if (dataGen.current.data !== data) dataGen.current = { data, n: dataGen.current.n + 1 }
    // one place that sizes all chart text (axis titles, ticks, legends, point/variable labels)
    const lay = { ...scaleFonts(layout, CHART_TEXT_SCALE), autosize: true, datarevision: `${revision ?? ''}|${dataGen.current.n}` }
    const traces = scaleFonts(data, CHART_TEXT_SCALE)
    if (debugPlots()) console.log('[plot]', exportName, 'rev', lay.datarevision, 'traces', data.length)
    schedule(async () => {
      if (!queue.current.alive) return
      await Plotly.react(el, traces, lay, cfg)
      bindEvents(el)
    })
  }, [data, layout, config, theme, revision, exportName])

  const bindEvents = (el: any) => {
    if (!el.__edaBound && typeof el.on === 'function') {
      el.__edaBound = true
      el.on('plotly_selected', (ev: any) => {
        const h = handlers.current.onSelected
        if (!h || !ev) return
        h({
          lasso: ev.lassoPoints ? { x: ev.lassoPoints.x, y: ev.lassoPoints.y } : undefined,
          range: ev.range ? { x: ev.range.x, y: ev.range.y } : undefined,
          points: (ev.points || []).map((p: any) => ({ curve: p.curveNumber, index: p.pointNumber, custom: p.customdata })),
        })
      })
      el.on('plotly_click', (ev: any) => {
        const h = handlers.current.onClick
        const p = ev?.points?.[0]
        if (h && p) h({ curve: p.curveNumber, index: p.pointNumber, custom: p.customdata, x: p.x, y: p.y })
      })
    }
  }

  useEffect(() => {
    const el = ref.current
    if (!el) return
    let raf = 0
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(raf)
      raf = requestAnimationFrame(() => {
        // a plot sliding out of view (collapsed pane, hidden tab) keeps its size until it is visible again
        if (el.clientWidth < 120 || el.clientHeight < 80 || el.closest('[aria-hidden="true"]')) return
        if ((el as any)._fullLayout) schedule(() => (queue.current.alive && (el as any)._fullLayout ? Plotly.Plots.resize(el) : undefined))
      })
    })
    ro.observe(el)
    return () => {
      ro.disconnect()
      cancelAnimationFrame(raf)
    }
  }, [])

  useEffect(() => {
    const el = ref.current
    queue.current.alive = true
    return () => {
      queue.current.alive = false
      queue.current.pending = null
      if (el) Plotly.purge(el)
    }
  }, [])

  // right-click menu (ignore right-drags, which pan 3D plots)
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null)
  const down = useRef<{ x: number; y: number } | null>(null)
  const onMouseDown = (e: React.MouseEvent) => {
    if (e.button === 2) down.current = { x: e.clientX, y: e.clientY }
  }
  const onContextMenu = (e: React.MouseEvent) => {
    e.preventDefault()
    const d = down.current
    if (d && Math.hypot(e.clientX - d.x, e.clientY - d.y) > 5) return
    if (!(ref.current as any)?._fullLayout) return
    setMenu({ x: e.clientX, y: e.clientY })
  }

  return (
    <>
      <div ref={ref} className={`plot ${className ?? ''}`} style={style} onMouseDown={onMouseDown} onContextMenu={onContextMenu} />
      {menu && <ChartMenu x={menu.x} y={menu.y} gd={ref.current} name={exportName} onClose={() => setMenu(null)} />}
    </>
  )
}

function ChartMenu({ x, y, gd, name, onClose }: { x: number; y: number; gd: any; name: string; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null)
  const [white, setWhite] = useState(exportWhite())
  const [pos, setPos] = useState({ left: x, top: y })
  useEffect(() => {
    const el = box.current
    if (el) setPos({ left: Math.min(x, window.innerWidth - el.offsetWidth - 8), top: Math.min(y, window.innerHeight - el.offsetHeight - 8) })
    const close = (e: Event) => {
      if (e.type === 'keydown' && (e as KeyboardEvent).key !== 'Escape') return
      if (e.type === 'mousedown' && box.current?.contains(e.target as Node)) return
      onClose()
    }
    document.addEventListener('mousedown', close)
    document.addEventListener('keydown', close)
    window.addEventListener('blur', onClose)
    window.addEventListener('resize', onClose)
    document.addEventListener('scroll', onClose, true)
    return () => {
      document.removeEventListener('mousedown', close)
      document.removeEventListener('keydown', close)
      window.removeEventListener('blur', onClose)
      window.removeEventListener('resize', onClose)
      document.removeEventListener('scroll', onClose, true)
    }
  }, [])
  const act = (fn: () => void) => () => {
    onClose()
    fn()
  }
  return createPortal(
    <div ref={box} className="popover ctx-menu" style={pos} role="menu" onContextMenu={(e) => e.preventDefault()}>
      <div className="grp">Export chart</div>
      <div className="opt" role="menuitem" onClick={act(() => saveChart(gd, name, 'png'))}>
        <FileImage size={14} /> <span className="t">Save as PNG…</span> <span className="d">high-res, for slides &amp; docs</span>
      </div>
      <div className="opt" role="menuitem" onClick={act(() => saveChart(gd, name, 'svg'))}>
        <FileCode2 size={14} /> <span className="t">Save as SVG…</span> <span className="d">vector, editable</span>
      </div>
      <div className="opt" role="menuitem" onClick={act(() => copyChart(gd))}>
        <Copy size={14} /> <span className="t">Copy image</span> <span className="d">paste anywhere</span>
      </div>
      <div className="ctx-sep" />
      <div className="opt" role="menuitemcheckbox" aria-checked={white} onClick={() => { setWhite(!white); setExportWhite(!white) }}>
        <span className={'ctx-check' + (white ? ' on' : '')}>{white && <Check size={11} strokeWidth={3} />}</span>
        <span className="t">White background (for documents)</span>
      </div>
    </div>,
    document.body,
  )
}
