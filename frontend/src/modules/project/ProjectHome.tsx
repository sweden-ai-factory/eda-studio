import { useEffect, useRef, useState } from 'react'
import { ArrowRight, Copy, Database, FileSpreadsheet, Layers, Pencil, Plus, Save, Sparkles, Trash2, X } from 'lucide-react'
import { addDataset, closeDataset, duplicateDataset, goProjectHome, loadDemo, refreshWorkspace, removeDataset, renameDataset, saveProject, switchDataset } from '../../lib/actions'
import { useApp } from '../../lib/store'
import type { DatasetInfo } from '../../lib/types'
import { revealInExplorer } from '../../lib/native'
import { Button, IconButton, Modal } from '../../components/ui'
import './project.css'

const fmt = (n: number) => n.toLocaleString()

/** Inline-editable text (Enter / blur commits, Esc cancels). */
function EditableText({ value, onCommit, className, placeholder, autoEdit, onDone }: { value: string; onCommit: (v: string) => Promise<boolean> | boolean | void; className?: string; placeholder?: string; autoEdit?: boolean; onDone?: () => void }) {
  const [edit, setEdit] = useState(!!autoEdit)
  const [v, setV] = useState(value)
  const ref = useRef<HTMLInputElement>(null)
  useEffect(() => setV(value), [value])
  useEffect(() => {
    if (edit) ref.current?.select()
  }, [edit])
  const commit = async () => {
    const t = v.trim()
    if (t && t !== value) {
      const ok = await onCommit(t)
      if (ok === false) {
        setV(value)
        ref.current?.focus()
        return
      }
    } else setV(value)
    setEdit(false)
    onDone?.()
  }
  if (!edit)
    return (
      <span className={['editable', className].filter(Boolean).join(' ')} onDoubleClick={(e) => { e.stopPropagation(); setEdit(true) }} title="Double-click to rename">
        {value || placeholder}
      </span>
    )
  return (
    <input
      ref={ref}
      className={['input editable-input', className].filter(Boolean).join(' ')}
      value={v}
      maxLength={120}
      onClick={(e) => e.stopPropagation()}
      onChange={(e) => setV(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit()
        if (e.key === 'Escape') {
          setV(value)
          setEdit(false)
          onDone?.()
        }
      }}
    />
  )
}

/** Project start screen: all datasets (sub-projects) of the project - pick one to work on. */
export default function ProjectHome() {
  const ws = useApp((s) => s.workspace)
  const projectName = useApp((s) => s.projectName)
  const setProjectName = useApp((s) => s.setProjectName)
  const activeId = useApp((s) => s.summary?.id)
  const [renaming, setRenaming] = useState<string | null>(null)
  const [removing, setRemoving] = useState<DatasetInfo | null>(null)
  useEffect(() => {
    refreshWorkspace()
  }, [])
  if (!ws) return null
  const total = ws.datasets.reduce((a, d) => a + d.n_rows, 0)

  return (
    <div className="content">
      <div className="page proj-home">
        <div className="card proj-hero">
          <div className="proj-hero-ic"><Layers size={24} /></div>
          <div className="grow" style={{ minWidth: 0 }}>
            <div className="eyebrow">Project</div>
            <EditableText className="proj-title" value={projectName || 'Untitled project'} onCommit={(v) => setProjectName(v)} />
            <div className="muted proj-sub">
              {ws.datasets.length} dataset{ws.datasets.length === 1 ? '' : 's'} · {fmt(total)} observations in total ·{' '}
              {ws.path ? (
                <button className="linkish" onClick={() => revealInExplorer(ws.path!)} title="Show in Explorer">{ws.path}</button>
              ) : (
                <span style={{ color: 'var(--warn)' }}>not saved yet</span>
              )}
            </div>
          </div>
          <div className="row" style={{ gap: 10 }}>
            <Button icon={<X size={14} />} onClick={closeDataset} title="Close the project (all datasets)">Close</Button>
            <Button icon={<Save size={14} />} onClick={() => saveProject(false)} title="Save the project with all datasets (Ctrl+S)">Save project</Button>
            <Button variant="primary" icon={<Plus size={14} />} onClick={addDataset}>Add dataset</Button>
          </div>
        </div>

        <div className="proj-sec-head">
          <div>
            <div className="proj-sec-title">Datasets</div>
            <div className="muted" style={{ fontSize: 'var(--fs-body)' }}>Each dataset has its own roles, pre-processing, groups and analyses. Choose one to work on.</div>
          </div>
        </div>

        <div className="ds-grid">
          {ws.datasets.map((d, i) => {
            const active = d.id === activeId
            return (
              <div key={d.id} className={['ds-tile', active && 'active'].filter(Boolean).join(' ')} onClick={() => renaming !== d.id && switchDataset(d.id)} role="button" tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && renaming !== d.id && switchDataset(d.id)}>
                <div className="row" style={{ gap: 12, alignItems: 'flex-start' }}>
                  <div className="ds-tile-ic">{d.kind === 'demo' ? <Sparkles size={17} /> : <FileSpreadsheet size={17} />}</div>
                  <div className="grow" style={{ minWidth: 0 }}>
                    <div className="ds-tile-title">
                      <EditableText key={renaming === d.id ? 'edit' : 'view'} value={d.title} autoEdit={renaming === d.id} onDone={() => setRenaming(null)} onCommit={(v) => renameDataset(d.id, v)} />
                    </div>
                    <div className="ds-tile-file" title={d.name}>{d.kind === 'demo' ? 'Demo data' : d.name}</div>
                  </div>
                  <span className="ds-tile-num">{i + 1}</span>
                </div>
                <div className="ds-tile-stats">
                  <div><b>{fmt(d.n_active_rows)}</b><span>{d.n_active_rows !== d.n_rows ? `of ${fmt(d.n_rows)} rows` : 'rows'}</span></div>
                  <div><b>{d.n_cols}</b><span>columns</span></div>
                  <div><b>{d.n_features}</b><span>features</span></div>
                  <div className={d.n_targets ? 'acc' : ''}><b>{d.n_targets}</b><span>targets</span></div>
                </div>
                <div className="ds-tile-chips">
                  {active && <span className="chip accent">Last worked on</span>}
                  {d.n_groups > 0 && <span className="chip">{d.n_groups} group{d.n_groups === 1 ? '' : 's'}</span>}
                  {d.n_outlier_rules > 0 && <span className="chip">{d.n_outlier_rules} outlier rule{d.n_outlier_rules === 1 ? '' : 's'}</span>}
                  {d.n_excluded > 0 && <span className="chip">{fmt(d.n_excluded)} excluded</span>}
                </div>
                <div className="ds-tile-foot" onClick={(e) => e.stopPropagation()}>
                  <IconButton icon={<Pencil size={13} />} size="sm" title="Rename" onClick={() => setRenaming(d.id)} />
                  <IconButton icon={<Copy size={13} />} size="sm" title="Duplicate - same data and settings, e.g. to try other pre-processing" onClick={() => duplicateDataset(d.id)} />
                  <IconButton icon={<Trash2 size={13} />} size="sm" title="Remove from the project" onClick={() => setRemoving(d)} />
                  <div className="spacer" />
                  <Button size="sm" variant={active ? 'primary' : undefined} icon={<ArrowRight size={13} />} onClick={() => switchDataset(d.id)}>
                    {active ? 'Continue' : 'Open'}
                  </Button>
                </div>
              </div>
            )
          })}
          <button className="ds-tile ds-add-tile" onClick={addDataset}>
            <div className="ds-add-ic"><Plus size={22} /></div>
            <div style={{ fontWeight: 700, color: 'var(--text)' }}>Add dataset</div>
            <div className="muted" style={{ fontSize: 'var(--fs-meta)' }}>CSV, TSV, TXT or Excel</div>
            <span className="linkish" role="link" onClick={(e) => { e.stopPropagation(); loadDemo('add') }}>or add the demo data</span>
          </button>
        </div>
      </div>
      {removing && (
        <Modal
          title={`Remove “${removing.title}”?`}
          sub={ws.datasets.length === 1 ? 'It is the only dataset - this closes the project.' : undefined}
          onClose={() => setRemoving(null)}
          width={480}
          footer={
            <>
              <div className="spacer" />
              <Button onClick={() => setRemoving(null)}>Cancel</Button>
              <Button variant="danger" icon={<Trash2 size={14} />} onClick={() => { const id = removing.id; setRemoving(null); removeDataset(id) }}>Remove</Button>
            </>
          }
        >
          <div style={{ fontSize: 'var(--fs-body)', lineHeight: 1.6 }}>
            Its roles, pre-processing, groups and analyses are removed from the project. The original data file is not touched. The saved project file changes only when you save again.
          </div>
        </Modal>
      )}
    </div>
  )
}

/** Sidebar: the project and its datasets, for quick switching. */
export function DatasetSwitcher() {
  const ws = useApp((s) => s.workspace)
  const projectName = useApp((s) => s.projectName)
  const activeId = useApp((s) => s.summary?.id)
  const page = useApp((s) => s.page)
  if (!ws) return null
  return (
    <div className="proj-card">
      <div className="row" style={{ gap: 6 }}>
        <button className={['proj-link', page === 'project' && 'on'].filter(Boolean).join(' ')} onClick={goProjectHome} title="Project start screen - all datasets">
          <Layers size={13} />
          <span className="nm">{projectName || 'Project'}</span>
        </button>
        <IconButton icon={<X size={12} />} size="xs" title="Close project" onClick={closeDataset} />
      </div>
      <div className="ds-list">
        {ws.datasets.map((d) => (
          <button key={d.id} className={['ds-item', d.id === activeId && page !== 'project' && 'on'].filter(Boolean).join(' ')} onClick={() => switchDataset(d.id)} title={`${d.title}\n${d.name} · ${fmt(d.n_rows)} × ${d.n_cols}`}>
            <Database size={12} />
            <span className="nm">{d.title}</span>
            <span className="meta">{d.n_rows >= 10000 ? `${Math.round(d.n_rows / 1000)}k` : fmt(d.n_rows)}</span>
          </button>
        ))}
      </div>
      <button className="ds-add" onClick={addDataset}><Plus size={12} /> Add dataset</button>
    </div>
  )
}

