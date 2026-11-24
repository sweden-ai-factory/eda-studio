import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Palette, Play, Search, Layers } from 'lucide-react'
import { api } from '../lib/api'
import { useApp } from '../lib/store'
import type { ColumnInfo, Summary } from '../lib/types'
import { fmt } from '../lib/format'
import { Opt, Select, Sparkline } from '../components/ui'
import { ROLE_META } from './dataset/roles'

/* ------------------------------------------------------------------ data hooks */
const memCache = new Map<string, any>()

/** POST `path` with `body` whenever it changes (debounced, abortable, memoised per data version). */
export function useAnalysis<T = any>(path: string, body: any | null, opts: { debounce?: number } = {}) {
  const dataVersion = useApp((s) => s.summary?.data_version)
  const key = body ? `${path}|${dataVersion}|${JSON.stringify(body)}` : null
  const [state, setState] = useState<{ data: T | null; loading: boolean; error: { message: string; hint?: string } | null; key: string | null }>(() => ({
    data: key ? memCache.get(key) ?? null : null,
    loading: false,
    error: null,
    key,
  }))
  useEffect(() => {
    if (!key) {
      setState({ data: null, loading: false, error: null, key })
      return
    }
    if (memCache.has(key)) {
      setState({ data: memCache.get(key), loading: false, error: null, key })
      return
    }
    const ctl = new AbortController()
    setState((s) => ({ ...s, loading: true, error: null }))
    const t = setTimeout(async () => {
      try {
        const data = await api.post<T>(path, body, ctl.signal)
        memCache.set(key, data)
        if (memCache.size > 80) memCache.delete(memCache.keys().next().value!)
        setState({ data, loading: false, error: null, key })
      } catch (e: any) {
        if (e?.name === 'AbortError') return
        setState({ data: null, loading: false, error: { message: e.message, hint: e.hint }, key })
      }
    }, opts.debounce ?? 120)
    return () => {
      clearTimeout(t)
      ctl.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return state
}

export function useGet<T = any>(path: string | null) {
  const dataVersion = useApp((s) => s.summary?.data_version)
  const key = path ? `GET ${path}|${dataVersion}` : null
  const [state, setState] = useState<{ data: T | null; loading: boolean; error: any }>({ data: key ? memCache.get(key) ?? null : null, loading: false, error: null })
  useEffect(() => {
    if (!key || !path) return
    if (memCache.has(key)) {
      setState({ data: memCache.get(key), loading: false, error: null })
      return
    }
    let alive = true
    setState((s) => ({ ...s, loading: true }))
    api
      .get<T>(path)
      .then((d) => {
        memCache.set(key, d)
        alive && setState({ data: d, loading: false, error: null })
      })
      .catch((e) => alive && setState({ data: null, loading: false, error: e }))
    return () => {
      alive = false
    }
  }, [key, path])
  return state
}

/* ------------------------------------------------------------------ column helpers */
export function numericVars(s: Summary, includeExcluded = false): ColumnInfo[] {
  return s.columns.filter((c) => c.config.kind === 'numeric' && (includeExcluded || (c.config.role !== 'excluded' && c.config.role !== 'id')))
}

export function groupOptions(s: Summary): Opt[] {
  const out: Opt[] = []
  for (const c of s.columns) {
    const cc = c.config
    if (cc.role === 'excluded' && !c.derived) continue
    const isGroupish = c.derived || cc.role === 'group' || cc.role === 'id' || cc.kind === 'categorical' || cc.kind === 'text'
    if (!isGroupish) continue
    out.push({ value: c.name, label: c.name, group: c.derived ? 'App-created' : ROLE_META[cc.role].label + 's', desc: `${c.unique} levels` })
  }
  const rank = (g?: string) => ['App-created', 'Groups', 'IDs', 'Targets', 'Features', 'Times'].indexOf(g ?? '')
  return out.sort((a, b) => rank(a.group) - rank(b.group))
}

export function colorOptions(s: Summary): Opt[] {
  return s.color_options.map((o) => ({ value: o.value, label: o.label, group: o.group, desc: o.type === 'numeric' ? 'scale' : undefined }))
}

export function StratifySelect({ value, onChange, width = 190 }: { value: string | null; onChange: (v: string | null) => void; width?: number }) {
  const summary = useApp((s) => s.summary)!
  const opts = useMemo(() => groupOptions(summary), [summary])
  return <Select size="sm" value={value} options={opts} onChange={onChange} placeholder="No stratification" clearable width={width} popWidth={260} icon={<Layers size={13} color="var(--text-3)" />} />
}

export function ColorBySelect({ value, onChange, width = 200 }: { value: string | null; onChange: (v: string | null) => void; width?: number }) {
  const summary = useApp((s) => s.summary)!
  const opts = useMemo(() => colorOptions(summary), [summary])
  return <Select size="sm" value={value} options={opts} onChange={onChange} placeholder="Color by…" clearable width={width} popWidth={270} icon={<Palette size={13} color="var(--text-3)" />} />
}

/* ------------------------------------------------------------------ variable "playlist" */
export function VarList(props: {
  vars: ColumnInfo[]
  selected: string[]
  onSelect: (names: string[]) => void
  multi?: boolean
  max?: number
  title?: string
}) {
  const [q, setQ] = useState('')
  const [role, setRole] = useState<'all' | 'feature' | 'target'>('all')
  const list = props.vars.filter((c) => (role === 'all' || c.config.role === role) && (!q || c.name.toLowerCase().includes(q.toLowerCase())))
  const activeRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    activeRef.current?.scrollIntoView({ block: 'nearest' })
  }, [props.selected[0]])
  const click = (name: string, e: React.MouseEvent) => {
    if (props.multi || e.ctrlKey || e.metaKey) {
      if (!props.multi) return props.onSelect([name])
      const has = props.selected.includes(name)
      if (has) props.onSelect(props.selected.filter((x) => x !== name))
      else if (!props.max || props.selected.length < props.max) props.onSelect([...props.selected, name])
    } else props.onSelect([name])
  }
  // keyboard: up/down moves through the list in single mode
  const onKey = (e: React.KeyboardEvent) => {
    if (props.multi || !list.length) return
    const i = list.findIndex((c) => c.name === props.selected[0])
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      props.onSelect([list[Math.min(list.length - 1, i + 1)].name])
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      props.onSelect([list[Math.max(0, i - 1)].name])
    }
  }
  const hasTargets = props.vars.some((c) => c.config.role === 'target')
  return (
    <div className="card varlist" tabIndex={0} onKeyDown={onKey}>
      <div className="row" style={{ gap: 8 }}>
        <div className="eyebrow grow">{props.title ?? 'Variables'}</div>
        {props.multi && (
          <span className="chip accent">
            {props.selected.length}
            {props.max ? ` / ${props.max}` : ''}
          </span>
        )}
      </div>
      <div className="input-wrap">
        <Search size={13} />
        <input className="input sm" placeholder="Search…" value={q} onChange={(e) => setQ(e.target.value)} />
      </div>
      {hasTargets && (
        <div className="seg sm" style={{ alignSelf: 'flex-start' }}>
          {(['all', 'feature', 'target'] as const).map((r) => (
            <button key={r} className={role === r ? 'on' : ''} onClick={() => setRole(r)}>
              {r === 'all' ? 'All' : r === 'feature' ? 'Features' : 'Targets'}
            </button>
          ))}
        </div>
      )}
      <div className="plist varlist-items">
        {list.map((c) => {
          const on = props.selected.includes(c.name)
          return (
            <div key={c.name} ref={on && !props.multi ? activeRef : undefined} className={'var-item' + (on ? ' on' : '')} onClick={(e) => click(c.name, e)}>
              {props.multi && (
                <span className={'ms-check' + (on ? ' on' : '')}>{on && <Check size={11} strokeWidth={3} />}</span>
              )}
              <div className="txt">
                <div className="nm" title={`${c.name} (${ROLE_META[c.config.role].label.toLowerCase()})`}>
                  <span className="role-dot" style={{ background: ROLE_META[c.config.role].color }} />
                  <span className="ellipsis">{c.name}</span>
                </div>
                <div className="sub num">
                  {c.mean !== undefined ? `mean ${fmt(c.mean)}` : ROLE_META[c.config.role].label}
                  {c.missing ? ` · ${c.missing.toLocaleString()} missing` : ''}
                </div>
              </div>
              <Sparkline values={c.spark} accent={on} height={18} />
            </div>
          )
        })}
        {list.length === 0 && <div className="muted" style={{ padding: 16, fontSize: 'var(--fs-meta)' }}>No numeric variables.</div>}
      </div>
    </div>
  )
}
