import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowUp, Search } from 'lucide-react'
import { api, qs } from '../../lib/api'
import { notifyError, useApp } from '../../lib/store'
import { Card, KindBadge, Toggle } from '../../components/ui'
import { ROLE_META } from './roles'
import './setup.css'

const ROW_H = 30
const BLOCK = 200

interface Block {
  rows: { i: number; active: boolean; v: any[] }[]
}

export default function TablePage() {
  const summary = useApp((s) => s.summary)!
  const [sort, setSort] = useState<{ col: string | null; desc: boolean }>({ col: null, desc: false })
  const [search, setSearch] = useState('')
  const [q, setQ] = useState('')
  const [activeOnly, setActiveOnly] = useState(false)
  const [total, setTotal] = useState<number | null>(null)
  const [blocks, setBlocks] = useState<Record<number, Block>>({})
  const [scrollTop, setScrollTop] = useState(0)
  const [height, setHeight] = useState(600)
  const scroller = useRef<HTMLDivElement>(null)
  const pending = useRef<Set<number>>(new Set())
  const gen = useRef(0)
  const columns = summary.columns

  useEffect(() => {
    const t = setTimeout(() => setQ(search), 300)
    return () => clearTimeout(t)
  }, [search])

  const load = useCallback(
    async (b: number, g: number) => {
      if (pending.current.has(b)) return
      pending.current.add(b)
      try {
        const res = await api.get<any>(
          '/dataset/rows' + qs({ offset: b * BLOCK, limit: BLOCK, sort: sort.col, desc: sort.desc, search: q, active_only: activeOnly }),
        )
        if (g !== gen.current) return
        setTotal(res.total)
        setBlocks((prev) => ({ ...prev, [b]: { rows: res.rows } }))
      } catch (e) {
        notifyError(e)
      } finally {
        pending.current.delete(b)
      }
    },
    [sort, q, activeOnly],
  )

  // reset on query change
  useEffect(() => {
    gen.current++
    pending.current.clear()
    setBlocks({})
    setTotal(null)
    scroller.current?.scrollTo({ top: 0 })
    load(0, gen.current)
  }, [load, summary.data_version])

  useEffect(() => {
    const el = scroller.current
    if (!el) return
    const ro = new ResizeObserver(() => setHeight(el.clientHeight))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const first = Math.max(0, Math.floor(scrollTop / ROW_H) - 10)
  const last = Math.min(total ?? 0, Math.ceil((scrollTop + height) / ROW_H) + 10)
  useEffect(() => {
    if (total === null) return
    for (let b = Math.floor(first / BLOCK); b <= Math.floor(Math.max(last - 1, 0) / BLOCK); b++) if (!blocks[b]) load(b, gen.current)
  }, [first, last, total, blocks, load])

  const rowsToRender: { idx: number; row?: Block['rows'][number] }[] = []
  for (let i = first; i < last; i++) rowsToRender.push({ idx: i, row: blocks[Math.floor(i / BLOCK)]?.rows[i % BLOCK] })

  const headerClick = (c: string) => setSort((s) => (s.col !== c ? { col: c, desc: false } : s.desc ? { col: null, desc: false } : { col: c, desc: true }))
  const widths = columns.map((c) => Math.min(260, Math.max(c.config.kind === 'datetime' ? 170 : c.config.kind === 'numeric' ? 100 : 130, c.name.length * 7.2 + 72)))
  const tw = 70 + widths.reduce((a, b) => a + b, 0)

  return (
    <Card
      flush
      className="plot-card"
      style={{ flex: 1, minHeight: 0 }}
      title={`${(total ?? 0).toLocaleString()} rows`}
      sub={sort.col ? `sorted by ${sort.col} ${sort.desc ? '↓' : '↑'}` : 'click a header to sort'}
      actions={
        <>
          <Toggle checked={activeOnly} onChange={setActiveOnly} label="Only rows passing filters" />
          <div className="input-wrap" style={{ width: 240 }}>
            <Search size={13} />
            <input className="input sm" placeholder="Search all columns…" value={search} onChange={(e) => setSearch(e.target.value)} />
          </div>
        </>
      }
    >
      <div ref={scroller} className="vt" onScroll={(e) => setScrollTop((e.target as HTMLDivElement).scrollTop)}>
        <div style={{ width: tw, position: 'sticky', top: 0, zIndex: 2 }} className="vt-head">
          <div className="vt-cell idx">#</div>
          {columns.map((c, j) => (
            <div key={c.name} className="vt-cell th" style={{ width: widths[j] }} onClick={() => headerClick(c.name)} title={`${c.name} · ${ROLE_META[c.config.role].label}`}>
              <span className="role-dot" style={{ background: ROLE_META[c.config.role].color }} />
              <span className="ellipsis grow">{c.name}</span>
              {sort.col === c.name ? sort.desc ? <ArrowDown size={12} /> : <ArrowUp size={12} /> : <KindBadge kind={c.config.kind} />}
            </div>
          ))}
        </div>
        <div style={{ height: (total ?? 0) * ROW_H, width: tw, position: 'relative' }}>
          {rowsToRender.map(({ idx, row }) => (
            <div key={idx} className={'vt-row' + (row && !row.active ? ' inactive' : '')} style={{ top: idx * ROW_H, width: tw }}>
              <div className="vt-cell idx num">{row ? row.i + 1 : ''}</div>
              {columns.map((c, j) => {
                const v = row?.v[j]
                return (
                  <div key={c.name} className={'vt-cell' + (v === null || v === undefined ? ' nul' : typeof v === 'number' ? ' num' : '')} style={{ width: widths[j] }}>
                    {row ? (v === null || v === undefined ? '·' : typeof v === 'number' ? formatCell(v) : String(v)) : <span className="skel" />}
                  </div>
                )
              })}
            </div>
          ))}
        </div>
      </div>
    </Card>
  )
}

function formatCell(v: number) {
  if (Number.isInteger(v)) return String(v)
  const a = Math.abs(v)
  return a !== 0 && (a < 1e-4 || a >= 1e7) ? v.toExponential(3) : String(+v.toPrecision(7))
}
