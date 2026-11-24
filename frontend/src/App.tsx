import { Suspense, useEffect, useState } from 'react'
import { Database, Download, FileText, FolderOpen, Info, Keyboard, ListChecks, Moon, Save, Sun, Upload } from 'lucide-react'
import { api } from './lib/api'
import { exportProcessed, goProjectHome, importFile, openData, resumeProject, saveProject } from './lib/actions'
import { desktopReady } from './lib/native'
import { isEnabled, notifyError, useApp } from './lib/store'
import type { RecentItem, Summary, Workspace } from './lib/types'
import { PAGES, SECTIONS, pageById } from './modules/registry'
import { Button, IconButton, MenuButton, Modal, Toasts } from './components/ui'
import Welcome from './modules/dataset/Welcome'
import ImportDialog from './modules/dataset/ImportDialog'
import { BrandMark } from '@theme/Brand'
import ErrorBoundary from './components/ErrorBoundary'
import Wizard from './modules/project/Wizard'
import MethodsDialog from './modules/project/MethodsDialog'
import ReportDialog from './modules/project/ReportDialog'
import AboutDialog from './components/AboutDialog'
import ProjectHome, { DatasetSwitcher } from './modules/project/ProjectHome'
import './modules/project/project.css'

export default function App() {
  const summary = useApp((s) => s.summary)
  const page = useApp((s) => s.page)
  const importing = useApp((s) => s.importing)
  const wizard = useApp((s) => s.wizard)
  const methodsOpen = useApp((s) => s.methodsOpen)
  const reportOpen = useApp((s) => s.reportOpen)
  const aboutOpen = useApp((s) => s.aboutOpen)
  const enabled = useApp((s) => s.enabled)
  const appBusy = useApp((s) => s.busy.app)
  const [drag, setDrag] = useState(false)
  const [keys, setKeys] = useState(false)

  // boot: restore the backend state (e.g. after a UI reload)
  useEffect(() => {
    ;(async () => {
      await desktopReady()
      try {
        const st = await api.get<{ loaded: boolean; summary?: Summary; recent: RecentItem[]; ui?: any; workspace?: Workspace }>('/dataset/state')
        useApp.getState().setRecent(st.recent)
        if (st.loaded && st.summary) resumeProject({ ...st.summary, workspace: st.workspace, ui: st.ui })
      } catch (e) {
        notifyError(e)
      }
      useApp.setState({ booted: true })
    })()
  }, [])

  // mirror UI state to the backend (survives reloads, saved in projects): methods per dataset, name per project
  useEffect(() => {
    let t: any
    let tn: any
    return useApp.subscribe((s, prev) => {
      if (!s.summary) return
      if (s.enabled !== prev.enabled && s.summary.id === prev.summary?.id) {
        clearTimeout(t)
        t = setTimeout(() => api.put('/dataset/ui', { ui: { enabled: s.enabled } }).catch(() => undefined), 400)
      }
      if (s.projectName !== prev.projectName && s.projectName.trim()) {
        clearTimeout(tn)
        tn = setTimeout(() => {
          api.put<Workspace>('/dataset/workspace', { name: s.projectName.trim() }).then((w) => {
            const ws = useApp.getState().workspace
            if (ws) useApp.getState().setWorkspace({ ...ws, name: w.name })
          }).catch(() => undefined)
        }, 400)
      }
    })
  }, [])

  // keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (e.ctrlKey && e.key.toLowerCase() === 'o') {
        e.preventDefault()
        openData()
      } else if (e.ctrlKey && e.key.toLowerCase() === 's') {
        e.preventDefault()
        saveProject(e.shiftKey)
      } else if (e.ctrlKey && /^[1-9]$/.test(e.key) && tag !== 'INPUT') {
        const en = useApp.getState().enabled
        const top = PAGES.filter((p) => (!p.id.includes(':') || p.id === 'explore:stats') && isEnabled(en, p.id))
        const target = top[Number(e.key) - 1]
        if (target && useApp.getState().summary) {
          e.preventDefault()
          useApp.getState().go(target.id)
        }
      } else if (e.key === '?' && tag !== 'INPUT' && tag !== 'TEXTAREA') {
        setKeys(true)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // drag & drop files anywhere
  useEffect(() => {
    let depth = 0
    const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types || []).includes('Files')
    const enter = (e: DragEvent) => {
      if (!hasFiles(e)) return
      depth++
      setDrag(true)
    }
    const leave = () => {
      depth = Math.max(0, depth - 1)
      if (!depth) setDrag(false)
    }
    const over = (e: DragEvent) => hasFiles(e) && e.preventDefault()
    const drop = (e: DragEvent) => {
      if (!hasFiles(e)) return
      e.preventDefault()
      depth = 0
      setDrag(false)
      const f = e.dataTransfer?.files?.[0]
      if (f) importFile(f)
    }
    window.addEventListener('dragenter', enter)
    window.addEventListener('dragleave', leave)
    window.addEventListener('dragover', over)
    window.addEventListener('drop', drop)
    return () => {
      window.removeEventListener('dragenter', enter)
      window.removeEventListener('dragleave', leave)
      window.removeEventListener('dragover', over)
      window.removeEventListener('drop', drop)
    }
  }, [])

  const def = pageById(page)
  const showProject = !!summary && page === 'project'
  const showHome = !showProject && (!summary || page === 'home' || !def || !isEnabled(enabled, page))

  return (
    <div className="app">
      <Sidebar />
      <main className="main">
        {showProject ? (
          <ErrorBoundary resetKey="project">
            <ProjectHome />
          </ErrorBoundary>
        ) : showHome ? (
          <Welcome />
        ) : (
          <>
            {/* the Explore views share one title; the view is picked by the tabs on the page */}
            <TopBar eyebrow={def!.id.startsWith('explore:') ? 'Explore' : def!.eyebrow} title={def!.id.startsWith('explore:') ? 'Univariate EDA' : def!.title} />
            <div className={'content' + (def!.fill ? ' fill' : '')}>
              <ErrorBoundary resetKey={`${summary!.id}:${page}`}>
                <Suspense fallback={<div className="empty-state"><div className="spinner lg" /></div>}>
                  <div key={`${summary!.id}:${def!.id.split(':')[0]}`} className={'page' + (def!.fill ? ' fill' : '')}>
                    {def!.render()}
                  </div>
                </Suspense>
              </ErrorBoundary>
            </div>
          </>
        )}
      </main>
      {summary && wizard && (
        <ErrorBoundary>
          <Wizard />
        </ErrorBoundary>
      )}
      {summary && methodsOpen && <MethodsDialog />}
      {summary && reportOpen && <ReportDialog />}
      {aboutOpen && <AboutDialog />}
      {importing && <ImportDialog />}
      {drag && (
        <div className="dropzone-overlay">
          <div className="box">
            <Upload size={34} color="var(--accent)" />
            <div style={{ fontSize: 'var(--fs-title)', fontWeight: 700, marginTop: 10 }}>Drop to import</div>
            <div className="muted">CSV, TSV, TXT, Excel or .edaproj</div>
          </div>
        </div>
      )}
      {appBusy && (
        <div className="app-busy">
          <div className="box">
            <div className="spinner lg" />
            {appBusy}
          </div>
        </div>
      )}
      {keys && <ShortcutHelp onClose={() => setKeys(false)} />}
      <Toasts />
    </div>
  )
}

function Sidebar() {
  const summary = useApp((s) => s.summary)
  const page = useApp((s) => s.page)
  const go = useApp((s) => s.go)
  const theme = useApp((s) => s.theme)
  const setTheme = useApp((s) => s.setTheme)
  const nTargets = summary?.columns.filter((c) => c.config.role === 'target').length ?? 0
  const enabled = useApp((s) => s.enabled)
  const projectName = useApp((s) => s.projectName)
  const setMethodsOpen = useApp((s) => s.setMethodsOpen)
  return (
    <aside className="sidebar">
      <div className="brand" onClick={() => go('home')} style={{ cursor: 'pointer' }}>
        <BrandMark />
        <div className="brand-text">
          <div className="brand-name">EDA Studio</div>
          <div className="brand-sub">Explore and model data</div>
        </div>
      </div>
      <nav className="nav">
        {/* the pages appear once there is data to work on */}
        {summary && SECTIONS.map((sec) => {
          const items = PAGES.filter((p) => p.section === sec && (!summary || isEnabled(enabled, p.id)))
          if (!items.length) return null
          return (
            <div key={sec} className="nav-group" data-sec={sec.toLowerCase()}>
              <div className="nav-sec">{sec === 'Explore' ? 'Explore' : sec}</div>
              {sec === 'Explore' ? (
                // the Explore views are tabs on the page itself
                <NavItem id="explore" label="Univariate EDA" icon={items[0].icon} on={page.startsWith('explore')} disabled={!summary} onClick={() => go(page.startsWith('explore') ? page : items[0].id)} />
              ) : (
                items.map((p) => (
                  <NavItem
                    key={p.id}
                    id={p.id}
                    label={p.title}
                    icon={p.icon}
                    on={page === p.id}
                    disabled={!summary}
                    badge={p.id === 'pls' && summary ? (nTargets ? `${nTargets} Y` : undefined) : undefined}
                    onClick={() => go(p.id)}
                  />
                ))
              )}
            </div>
          )
        })}
        {summary && (
          <button className="nav-item nav-methods" onClick={() => setMethodsOpen(true)} title="Choose the methods in this project">
            <span className="nav-ic"><ListChecks size={14} /></span>
            <span className="nav-label">Methods…</span>
          </button>
        )}
      </nav>
      {summary && <DatasetSwitcher />}
      <div className="side-foot">
        <IconButton icon={theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />} size="sm" title={theme === 'dark' ? 'Light theme' : 'Dark theme'} onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} />
        <IconButton icon={<Info size={15} />} size="sm" title="About EDA Studio, license and how to cite" onClick={() => useApp.getState().setAboutOpen(true)} />
        <span className="hide-sm"><IconButton icon={<Keyboard size={15} />} size="sm" title="Keyboard shortcuts (?)" onClick={() => window.dispatchEvent(new KeyboardEvent('keydown', { key: '?' }))} /></span>
        <div className="spacer" />
        <span className="dim hide-sm" style={{ fontSize: 'var(--fs-meta)' }}>v1.0</span>
      </div>
    </aside>
  )
}

function NavItem({ label, icon, on, disabled, onClick, badge }: { id: string; label: string; icon: React.ReactNode; on: boolean; disabled?: boolean; onClick: () => void; badge?: string }) {
  return (
    <button className={['nav-item', on && 'on', disabled && 'disabled'].filter(Boolean).join(' ')} onClick={() => !disabled && onClick()} title={disabled ? 'Load a dataset first' : label}>
      <span className="nav-ic">{icon}</span>
      <span className="nav-label">{label}</span>
      {badge && <span className="nav-badge">{badge}</span>}
    </button>
  )
}

function TopBar({ eyebrow, title }: { eyebrow: string; title: string }) {
  const summary = useApp((s) => s.summary)
  const nDatasets = useApp((s) => s.workspace?.datasets.length ?? 0)
  return (
    <header className="topbar">
      <div className="ttl">
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
      </div>
      {summary && (
        <button className="chip ds-chip" onClick={goProjectHome} title={`Dataset “${summary.title}” (${summary.name}) - click for all datasets of the project`}>
          <Database size={12} /> <span className="ds-chip-t">{summary.title}</span>
          {nDatasets > 1 && <span className="dim">· {nDatasets}</span>}
        </button>
      )}
      <MenuButton
        label="File"
        items={[
          { label: 'Open data or project…', icon: <FolderOpen size={14} />, hint: 'Ctrl+O', onClick: openData },
          { label: 'Save project', icon: <Save size={14} />, hint: 'Ctrl+S', onClick: () => saveProject(false) },
          { label: 'Save project as…', icon: <Save size={14} />, hint: 'Ctrl+Shift+S', onClick: () => saveProject(true) },
          null,
          { label: 'Export processed data (CSV)', icon: <Download size={14} />, onClick: exportProcessed, disabled: !summary },
        ]}
      />
      {summary && <Button icon={<FileText size={14} />} onClick={() => useApp.getState().setReportOpen(true)} title="Export a detailed analysis report for an LLM (ChatGPT, Claude, Copilot)">Report</Button>}
    </header>
  )
}

function ShortcutHelp({ onClose }: { onClose: () => void }) {
  const rows: [string, string][] = [
    ['Ctrl + O', 'New project from a data file, or open a project'],
    ['Ctrl + S', 'Save project'],
    ['Ctrl + Shift + S', 'Save project as…'],
    ['Ctrl + 1 … 9', 'Jump to Overview, Setup, Table, Explore, PCA, Clustering, t-SNE, PLS (enabled ones)'],
    ['Drag & drop', 'Import a file anywhere in the window'],
    ['Lasso / box in score plots', 'Create a group of observations'],
    ['Double-click a plot', 'Reset zoom'],
    ['?', 'This help'],
  ]
  return (
    <Modal title="Keyboard & mouse shortcuts" onClose={onClose} width={520} footer={<><div className="spacer" /><Button onClick={onClose}>Close</Button></>}>
      <table className="tbl">
        <tbody>
          {rows.map(([k, d]) => (
            <tr key={k}>
              <td style={{ width: 190 }}><span className="kbd">{k}</span></td>
              <td>{d}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Modal>
  )
}
