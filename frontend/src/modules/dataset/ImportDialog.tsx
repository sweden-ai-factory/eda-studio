import { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Columns3, FilePlus2, FileSpreadsheet, FolderPlus, Rows3, Search } from 'lucide-react'
import { api } from '../../lib/api'
import { loadWithOptions } from '../../lib/actions'
import { useApp } from '../../lib/store'
import type { ImportOptions } from '../../lib/types'
import { fmtBytes } from '../../lib/format'
import { Button, Field, KindBadge, Modal, Notes, Notice, NumberInput, Segmented, Select, Toggle } from '../../components/ui'

interface Preview {
  columns: string[]
  rows: any[][]
  notes: string[]
  dtypes: Record<string, string>
}

interface ColumnFacts {
  name: string
  dtype: string
  n_missing: number
  missing: number
  n_unique: number | null
  empty: boolean
  constant: boolean
  first_row: number | null
}
interface Profile {
  n_rows: number
  columns: ColumnFacts[]
  notes: string[]
}

const pctText = (x: number) => (x === 0 ? '0%' : x < 0.001 ? '<0.1%' : x < 0.1 ? `${(100 * x).toFixed(1)}%` : `${Math.round(100 * x)}%`)

const SEPS = [
  { value: ',', label: 'Comma' },
  { value: ';', label: 'Semicolon' },
  { value: '\t', label: 'Tab' },
  { value: '|', label: 'Pipe' },
]

export default function ImportDialog() {
  const imp = useApp((s) => s.importing)!
  const setImporting = useApp((s) => s.setImporting)
  const busy = useApp((s) => s.busy.app)
  const info = imp.info
  const [opts, setOpts] = useState<ImportOptions>(info.options)
  const [preview, setPreview] = useState<Preview | null>(info.preview ?? null)
  const [err, setErr] = useState<{ msg: string; hint?: string } | null>(null)
  const [loading, setLoading] = useState(false)
  const first = useRef(true)
  const isExcel = info.kind === 'excel'
  const project = useApp((s) => (s.summary ? s.projectName || s.summary.title : null))
  const nDatasets = useApp((s) => s.workspace?.datasets.length ?? 0)
  const [mode, setMode] = useState<'add' | 'new'>(project ? imp.mode : 'new')
  const [title, setTitle] = useState(() => imp.name.replace(/\.[^.]+$/, '').replace(/[_]+/g, ' ').trim())

  useEffect(() => {
    if (first.current && info.preview) {
      first.current = false
      return
    }
    first.current = false
    const ctl = new AbortController()
    setLoading(true)
    const t = setTimeout(async () => {
      try {
        const p = await api.post<Preview>('/dataset/preview', { path: imp.path, options: opts }, ctl.signal)
        setPreview(p)
        setErr(null)
      } catch (e: any) {
        if (e?.name !== 'AbortError') setErr({ msg: e.message, hint: e.hint })
      } finally {
        setLoading(false)
      }
    }, 250)
    return () => {
      clearTimeout(t)
      ctl.abort()
    }
  }, [opts, imp.path])

  // whole-file column facts (missing share, empty, constant) - the preview only shows the first rows
  const [profile, setProfile] = useState<Profile | null>(null)
  const [profiling, setProfiling] = useState(false)
  const [off, setOff] = useState<Set<string>>(new Set()) // columns the user left out
  const [view, setView] = useState<'preview' | 'columns'>('preview')
  const [q, setQ] = useState('')
  useEffect(() => {
    const ctl = new AbortController()
    setProfiling(true)
    const t = setTimeout(async () => {
      try {
        const p = await api.post<Profile>('/dataset/profile', { path: imp.path, options: opts }, ctl.signal)
        setProfile(p)
      } catch (e: any) {
        if (e?.name !== 'AbortError') setProfile(null)
      } finally {
        if (!ctl.signal.aborted) setProfiling(false)
      }
    }, 350)
    return () => {
      clearTimeout(t)
      ctl.abort()
    }
  }, [opts, imp.path])
  const facts = useMemo(() => Object.fromEntries((profile?.columns ?? []).map((c) => [c.name, c])), [profile])
  const allCols = profile?.columns.map((c) => c.name) ?? preview?.columns ?? []
  const isEmpty = (c: string) => !!facts[c]?.empty
  const included = (c: string) => !isEmpty(c) && !off.has(c)
  const nIncluded = allCols.filter(included).length
  const nUsable = allCols.filter((c) => !isEmpty(c)).length
  const toggleCol = (c: string) => {
    if (isEmpty(c)) return
    const next = new Set(off)
    if (next.has(c)) next.delete(c)
    else next.add(c)
    setOff(next)
  }
  const importOptions = (): ImportOptions => ({ ...opts, columns: profile && nIncluded < nUsable ? allCols.filter(included) : null })

  const set = (patch: Partial<ImportOptions>) => setOpts({ ...opts, ...patch })
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    Object.values(preview?.dtypes || {}).forEach((t) => (c[t] = (c[t] || 0) + 1))
    return c
  }, [preview])

  return (
    <Modal
      title={
        <span className="row" style={{ gap: 10 }}>
          <FileSpreadsheet size={18} color="var(--accent)" /> Import “{imp.name}”
        </span>
      }
      sub={`${fmtBytes(info.size / 1e6)} · settings were detected automatically - adjust if the preview looks wrong`}
      onClose={() => setImporting(null)}
      width={1080}
      footer={
        <>
          <span className="muted" style={{ fontSize: 'var(--fs-meta)' }}>
            {profile ? (
              <>
                <b style={{ color: nIncluded < allCols.length ? 'var(--accent)' : 'var(--text-2)' }}>{nIncluded}</b> of {allCols.length} columns will be imported · {profile.n_rows.toLocaleString()} rows
              </>
            ) : (
              <>
                {preview ? `${preview.columns.length} columns · ` : ''}
                {Object.entries(counts)
                  .map(([k, v]) => `${v} ${k}`)
                  .join(' · ')}
                {profiling ? ' · scanning the whole file…' : ''}
              </>
            )}
          </span>
          <div className="spacer" />
          <Button onClick={() => setImporting(null)}>Cancel</Button>
          <Button variant="primary" disabled={!preview || !!err || (!!profile && nIncluded === 0)} busy={!!busy} onClick={() => loadWithOptions(imp.path, importOptions(), mode, title.trim() || undefined)}>
            {mode === 'add' && project ? 'Add to project' : 'Import data'}
          </Button>
        </>
      }
    >
      <div className="import-dest">
        <Field label="Dataset name" help="How this dataset is called inside the project, e.g. “Line 2 – March” or “After cleaning”. Can be changed later.">
          <input className="input" value={title} onChange={(e) => setTitle(e.target.value)} placeholder={imp.name} style={{ width: 300 }} maxLength={120} />
        </Field>
        {project && (
          <Field label="Destination">
            <Segmented
              value={mode}
              onChange={setMode}
              options={[
                { value: 'add', label: `Add to “${project.length > 28 ? project.slice(0, 27) + '…' : project}”`, icon: <FilePlus2 size={13} />, title: `Becomes dataset ${nDatasets + 1} of the open project, with its own settings and analyses` },
                { value: 'new', label: 'New project', icon: <FolderPlus size={13} />, title: 'Close the open project and start a new one with this data' },
              ]}
            />
          </Field>
        )}
      </div>
      <div className="row wrap" style={{ gap: 18, alignItems: 'flex-end', marginBottom: 16 }}>
        {isExcel ? (
          <Field label="Sheet">
            <Select value={opts.sheet} options={(info.sheets as string[]).map((s) => ({ value: s, label: s }))} onChange={(v) => set({ sheet: v })} width={200} />
          </Field>
        ) : (
          <>
            <Field label="Delimiter">
              <Segmented options={SEPS} value={SEPS.some((s) => s.value === opts.sep) ? opts.sep : ','} onChange={(v) => set({ sep: v })} size="sm" />
            </Field>
            <Field label="Decimal">
              <Segmented options={[{ value: '.', label: '1.5' }, { value: ',', label: '1,5' }]} value={opts.decimal} onChange={(v) => set({ decimal: v })} size="sm" />
            </Field>
            <Field label="Encoding">
              <Select
                size="sm"
                width={130}
                value={opts.encoding}
                options={['utf-8', 'utf-8-sig', 'cp1252', 'latin-1', 'utf-16'].map((e) => ({ value: e, label: e }))}
                onChange={(v) => v && set({ encoding: v })}
              />
            </Field>
          </>
        )}
        <Field label="Skip rows">
          <NumberInput value={opts.skip_rows} min={0} max={1000} onChange={(v) => set({ skip_rows: v ?? 0 })} width={70} />
        </Field>
        <Toggle checked={opts.header} onChange={(v) => set({ header: v })} label="First row is header" />
        <Toggle checked={opts.parse_dates} onChange={(v) => set({ parse_dates: v })} label="Detect dates" />
        {loading && <div className="spinner" />}
      </div>
      {err && (
        <Notice kind="error" title={err.msg}>
          {err.hint}
        </Notice>
      )}
      {preview && !err && (
        <>
          <div className="row" style={{ gap: 12, marginBottom: 10 }}>
            <Segmented
              size="sm"
              value={view}
              onChange={setView}
              options={[
                { value: 'preview', label: 'Preview', icon: <Rows3 size={13} /> },
                { value: 'columns', label: `Columns · ${nIncluded} of ${allCols.length}`, icon: <Columns3 size={13} /> },
              ]}
            />
            <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>
              {view === 'preview' ? 'First rows of the file · tick a column header to include or leave it out' : profile ? `Facts from all ${profile.n_rows.toLocaleString()} rows` : 'Scanning the whole file…'}
            </span>
            {profiling && <div className="spinner" style={{ width: 14, height: 14 }} />}
          </div>
          {view === 'preview' ? (
            <div className="well tbl-wrap" style={{ maxHeight: 400 }}>
              <table className="tbl imp-tbl">
                <thead>
                  <tr>
                    {preview.columns.map((c) => (
                      <th key={c} className={included(c) ? '' : 'off'} onClick={() => toggleCol(c)} title={isEmpty(c) ? 'Completely empty in the whole file - not imported' : included(c) ? 'Click to leave this column out' : 'Click to include this column'}>
                        <div className="row" style={{ gap: 6 }}>
                          <span className={['col-check', included(c) && 'on', isEmpty(c) && 'disabled'].filter(Boolean).join(' ')}>{included(c) && <Check size={10} />}</span>
                          {c} <KindBadge kind={preview.dtypes[c]} />
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.rows.slice(0, 40).map((r, i) => (
                    <tr key={i}>
                      {r.map((v, j) => (
                        <td key={j} className={[v === null ? 'nul' : typeof v === 'number' ? 'num' : '', included(preview.columns[j]) ? '' : 'off'].filter(Boolean).join(' ')}>
                          {v === null ? 'empty' : String(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <ColumnPicker
              cols={allCols}
              facts={facts}
              dtypes={preview.dtypes}
              nRows={profile?.n_rows ?? 0}
              included={included}
              toggle={toggleCol}
              setOff={setOff}
              q={q}
              setQ={setQ}
            />
          )}
          <div style={{ marginTop: 12 }}>
            <Notes items={[...preview.notes, ...(profile?.notes ?? [])]} />
          </div>
        </>
      )}
    </Modal>
  )
}

/** Choose the columns to import, with facts from the whole file. */
function ColumnPicker(props: {
  cols: string[]
  facts: Record<string, ColumnFacts>
  dtypes: Record<string, string>
  nRows: number
  included: (c: string) => boolean
  toggle: (c: string) => void
  setOff: (s: Set<string>) => void
  q: string
  setQ: (q: string) => void
}) {
  const { cols, facts, dtypes, included, toggle, setOff, q, setQ } = props
  const shown = cols.filter((c) => !q || c.toLowerCase().includes(q.toLowerCase()))
  const leaveOut = (pred: (f: ColumnFacts) => boolean) => setOff(new Set(cols.filter((c) => facts[c] && pred(facts[c]))))
  const nMostly = cols.filter((c) => facts[c] && !facts[c].empty && facts[c].missing > 0.5).length
  const nConst = cols.filter((c) => facts[c]?.constant).length
  return (
    <div className="colpick">
      <div className="row wrap" style={{ gap: 8, marginBottom: 10 }}>
        <div className="input-icon" style={{ width: 240 }}>
          <Search size={13} />
          <input className="input" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find column…" />
        </div>
        <div className="spacer" />
        <Button size="sm" onClick={() => setOff(new Set())}>All</Button>
        <Button size="sm" onClick={() => setOff(new Set(cols))}>None</Button>
        {nMostly > 0 && <Button size="sm" onClick={() => leaveOut((f) => f.missing > 0.5)} title="Leave out columns with more than half of the values missing">Leave out mostly missing ({nMostly})</Button>}
        {nConst > 0 && <Button size="sm" onClick={() => leaveOut((f) => f.constant)} title="Leave out columns with a single value">Leave out constant ({nConst})</Button>}
        {q && shown.length > 0 && (
          <>
            <Button size="sm" onClick={() => setOff(new Set(cols.filter((c) => !included(c) && !shown.includes(c))))} title="Include the columns matching the search">Include matches</Button>
            <Button size="sm" onClick={() => setOff(new Set([...cols.filter((c) => !included(c)), ...shown]))} title="Leave out the columns matching the search">Leave out matches</Button>
          </>
        )}
      </div>
      <div className="well colpick-list">
        {shown.map((c) => {
          const f = facts[c]
          const on = included(c)
          return (
            <button key={c} className={['colpick-row', on ? 'on' : '', f?.empty ? 'disabled' : ''].filter(Boolean).join(' ')} onClick={() => toggle(c)}>
              <span className={['col-check', on && 'on', f?.empty && 'disabled'].filter(Boolean).join(' ')}>{on && <Check size={10} />}</span>
              <span className="nm" title={c}>{c}</span>
              <KindBadge kind={f?.dtype ?? dtypes[c] ?? 'text'} />
              {f ? (
                <>
                  <span className="miss" title={`${f.n_missing.toLocaleString()} missing values`}>
                    <span className="bar"><i style={{ width: `${Math.max(f.missing > 0 ? 3 : 0, 100 * f.missing)}%` }} /></span>
                    <span className="num">{pctText(f.missing)} missing</span>
                  </span>
                  <span className="num uniq">{f.n_unique === null ? '' : `${f.n_unique.toLocaleString()} distinct`}</span>
                  <span className="flags">
                    {f.empty && <span className="chip">empty · not imported</span>}
                    {f.constant && <span className="chip">constant</span>}
                    {!f.empty && f.first_row !== null && f.first_row > 0 && <span className="chip" title="The first rows are empty - e.g. a sensor that started later">data from row {(f.first_row + 1).toLocaleString()}</span>}
                  </span>
                </>
              ) : (
                <span className="dim" style={{ fontSize: 'var(--fs-meta)' }}>…</span>
              )}
            </button>
          )
        })}
        {!shown.length && <div className="dim" style={{ padding: 14, fontSize: 'var(--fs-meta)' }}>No column matches “{q}”.</div>}
      </div>
    </div>
  )
}
