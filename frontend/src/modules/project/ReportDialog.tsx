import { useEffect, useMemo, useState } from 'react'
import { Check, ClipboardCopy, FileText, RefreshCw, Save, Sparkles } from 'lucide-react'
import { api } from '../../lib/api'
import { isEnabled, notify, notifyError, useApp } from '../../lib/store'
import { revealInExplorer, saveContent } from '../../lib/native'
import { Button, Modal, Notice, Segmented, Tile, Toggle } from '../../components/ui'
import './project.css'

interface SectionDef { id: string; title: string }
interface Report { markdown: string; n_chars: number; approx_tokens: number; sections: string[]; seconds: number }

/** What each section contributes (shown under the checkbox). */
const HINTS: Record<string, string> = {
  overview: 'Size, variable roles, time span, targets',
  preprocessing: 'Scaling, transforms, one-hot, filters, outlier rules, excluded rows',
  quality: 'Missing values, outage periods, constants, duplicates, extremes',
  univariate: 'Statistics table, distribution shapes, categories, group differences',
  correlation: 'Pearson / Spearman pairs, correlated blocks, feature–target links',
  timeseries: 'Trends, level shifts, autocorrelation, daily / weekly cycles, lead-lag',
  pca: 'Variance explained, component meaning, R² per variable, T² / DModX outliers',
  groups: 'Your lasso groups and the variables that separate them',
  clustering: 'Silhouette scan, cluster profiles, targets per cluster, persistence',
  pls: 'Cross-validated fit, VIP and coefficients per target',
  models: 'TabICLv2 / neural network / boosting models vs PLS, importance, response curves',
  forecasting: 'Chronos-2 / TimeXer forecasts and soft sensors vs baselines, what they rely on',
  caveats: 'Assumptions and limitations the writer must respect',
}
/** Report sections that belong to an optional method of the project. */
const METHOD_OF: Record<string, string> = { pca: 'pca', groups: 'pca', clustering: 'cluster', pls: 'pls', models: 'predict', forecasting: 'forecast', timeseries: 'explore:ts', correlation: 'explore:corr' }

async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text)
    return
  } catch {
    /* the browser may refuse the async clipboard: fall back to a hidden textarea */
  }
  const ta = document.createElement('textarea')
  ta.value = text
  ta.style.cssText = 'position:fixed;left:-9999px;top:0'
  document.body.appendChild(ta)
  ta.select()
  const ok = document.execCommand('copy')
  ta.remove()
  if (!ok) throw new Error('The clipboard is not available - use "Save as .md" instead.')
}

/** "Analysis report for an LLM": a detailed Markdown export of all methods and results. */
export default function ReportDialog() {
  const summary = useApp((s) => s.summary)!
  const enabled = useApp((s) => s.enabled)
  const projectName = useApp((s) => s.projectName)
  const setOpen = useApp((s) => s.setReportOpen)
  const [defs, setDefs] = useState<SectionDef[] | null>(null)
  const [chosen, setChosen] = useState<Set<string>>(new Set())
  const [detail, setDetail] = useState<'standard' | 'detailed'>('detailed')
  const [json, setJson] = useState(true)
  const [busy, setBusy] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [report, setReport] = useState<(Report & { version: number }) | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    api.get<SectionDef[]>('/report/sections').then((d) => {
      setDefs(d)
      setChosen(new Set(d.map((x) => x.id).filter((id) => !METHOD_OF[id] || isEnabled(enabled, METHOD_OF[id]))))
    }).catch(notifyError)
  }, [enabled])

  useEffect(() => {
    if (!busy) return
    const t0 = Date.now()
    const id = setInterval(() => setElapsed(Math.floor((Date.now() - t0) / 1000)), 500)
    return () => clearInterval(id)
  }, [busy])

  const toggle = (id: string, on: boolean) => {
    const next = new Set(chosen)
    if (on) next.add(id)
    else next.delete(id)
    setChosen(next)
  }

  const generate = async () => {
    setBusy(true)
    setElapsed(0)
    setCopied(false)
    try {
      const r = await api.post<Report>('/report/build', { detail, include_json: json, sections: defs ? [...chosen] : null })
      setReport({ ...r, version: summary.version })
    } catch (e) {
      notifyError(e)
    } finally {
      setBusy(false)
    }
  }

  const multi = useApp((s) => (s.workspace?.datasets.length ?? 1) > 1)
  const baseName = `${(multi && projectName ? `${projectName} - ${summary.title}` : summary.title || projectName).replace(/[\\/:*?"<>|]+/g, '_')} - EDA report`
  const save = async () => {
    if (!report) return
    try {
      const path = await saveContent(`${baseName}.md`, report.markdown, 'md')
      if (!path) return
      if (path.includes('\\')) useApp.getState().toast({ kind: 'success', title: 'Report saved', detail: path, action: { label: 'Show in Explorer', run: () => revealInExplorer(path) } })
      else notify('Report downloaded', path)
    } catch (e) {
      notifyError(e)
    }
  }
  const copy = async () => {
    if (!report) return
    try {
      await copyText(report.markdown)
      setCopied(true)
      setTimeout(() => setCopied(false), 2500)
    } catch (e) {
      notifyError(e)
    }
  }

  const preview = useMemo(() => (report ? (report.markdown.length > 60000 ? report.markdown.slice(0, 60000) + '\n\n… (preview truncated - the saved / copied file is complete)' : report.markdown) : ''), [report])
  const outdated = report && report.version !== summary.version
  const nSel = defs ? defs.filter((d) => chosen.has(d.id)).length : 0

  return (
    <Modal
      title="Analysis report for an LLM"
      sub="A detailed, structured Markdown export of all methods and results - paste it into ChatGPT, Claude or Copilot and ask for a written report."
      onClose={() => setOpen(false)}
      width={1180}
      footer={
        <>
          <span className="muted hide-sm" style={{ fontSize: 'var(--fs-meta)', maxWidth: 420 }}>
            Computed locally. The export contains statistics and variable names, not the raw data table.
          </span>
          <div className="spacer" />
          <Button onClick={() => setOpen(false)}>Close</Button>
          <Button variant={report ? undefined : 'primary'} icon={report ? <RefreshCw size={14} /> : <Sparkles size={14} />} onClick={generate} busy={busy} disabled={defs !== null && nSel === 0}>
            {busy ? `Analysing… ${elapsed ? `${elapsed}s` : ''}` : report ? 'Regenerate' : 'Generate report'}
          </Button>
          {report && <Button icon={copied ? <Check size={14} /> : <ClipboardCopy size={14} />} onClick={copy} disabled={busy}>{copied ? 'Copied' : 'Copy'}</Button>}
          {report && <Button variant="primary" icon={<Save size={14} />} onClick={save} disabled={busy}>Save as .md…</Button>}
        </>
      }
    >
      <div className="report-grid">
        <div className="report-opts">
          <div className="report-label">Detail level</div>
          <Segmented
            value={detail}
            onChange={setDetail}
            options={[
              { value: 'standard', label: 'Standard', title: 'Shorter tables - fits small context windows' },
              { value: 'detailed', label: 'Detailed', title: 'All variables, more pairs, outliers and profiles' },
            ]}
          />
          <div className="report-label" style={{ marginTop: 16 }}>
            Sections <span className="dim">({nSel})</span>
            <div className="spacer" />
            {defs && (
              <button className="linkish" onClick={() => setChosen(new Set(nSel === defs.length ? ['caveats'] : defs.map((d) => d.id)))}>
                {nSel === defs.length ? 'None' : 'All'}
              </button>
            )}
          </div>
          <div className="report-secs">
            {!defs && <div className="dim" style={{ fontSize: 'var(--fs-meta)' }}>Loading…</div>}
            {defs?.map((d) => {
              const off = !!METHOD_OF[d.id] && !isEnabled(enabled, METHOD_OF[d.id])
              const locked = d.id === 'caveats'
              const on = locked || chosen.has(d.id)
              return (
                <button key={d.id} className={['report-sec', on && 'on', locked && 'locked'].filter(Boolean).join(' ')} onClick={() => !locked && toggle(d.id, !on)} title={locked ? 'Always included' : undefined}>
                  <span className="mt-check">{on && <Check size={12} />}</span>
                  <span className="mt-body">
                    <span className="mt-title">{d.title}</span>
                    <span className="mt-hint">{HINTS[d.id] ?? ''}{off ? ' · method hidden in this project' : ''}</span>
                  </span>
                </button>
              )
            })}
          </div>
          <div style={{ marginTop: 14 }}>
            <Toggle checked={json} onChange={setJson} label="Append machine-readable JSON" title="All key numbers once more as JSON - useful for follow-up questions and charts" />
          </div>
        </div>

        <div className="report-main">
          {!report && !busy && (
            <div className="report-empty">
              <FileText size={34} />
              <div style={{ fontWeight: 700, fontSize: 'var(--fs-body)', color: 'var(--text)' }}>What you get</div>
              <ul>
                <li>Pre-processing and data-quality audit (missing data, outages, outliers, excluded rows)</li>
                <li>Per-variable statistics with distribution shapes (skew, multi-modality, heavy tails)</li>
                <li>Correlation structure, correlated blocks and feature–target relationships</li>
                <li>Time-series behaviour: trends, shifts, daily and weekly cycles, lead-lag</li>
                <li>PCA interpretation, multivariate outliers with their driving variables, clusters and PLS models</li>
                <li>Interpretation notes and caveats, written for an LLM to turn into a report</li>
              </ul>
              <div className="dim" style={{ fontSize: 'var(--fs-meta)' }}>Models are recomputed with the current settings, so the export is always consistent. Large datasets take a few seconds.</div>
            </div>
          )}
          {busy && !report && (
            <div className="report-empty">
              <div className="spinner lg" />
              <div>Running all analyses… {elapsed ? `${elapsed}s` : ''}</div>
            </div>
          )}
          {report && (
            <>
              <div className="tiles" style={{ gridTemplateColumns: 'repeat(4, minmax(0,1fr))' }}>
                <Tile k="Sections" v={report.sections.length} s="included" />
                <Tile k="Size" v={`${Math.round(report.n_chars / 1000)}k`} s="characters" />
                <Tile k="Tokens" v={`≈ ${Math.round(report.approx_tokens / 1000)}k`} s={report.approx_tokens > 30000 ? 'use a large-context model' : 'fits most chat models'} accent />
                <Tile k="Computed in" v={`${report.seconds}s`} s={detail} />
              </div>
              {outdated && (
                <Notice kind="warn">
                  Dataset settings changed since this report was generated.{' '}
                  <button className="linkish" onClick={generate}>Regenerate</button>
                </Notice>
              )}
              <pre className={['report-preview', busy && 'busy'].filter(Boolean).join(' ')}>{preview}</pre>
              <div className="dim" style={{ fontSize: 'var(--fs-meta)', display: 'flex', gap: 6, alignItems: 'center' }}>
                <Sparkles size={12} /> Tip: ask the LLM, e.g. “Write a detailed technical report from this EDA export, with an executive summary and recommendations.”
              </div>
            </>
          )}
        </div>
      </div>
    </Modal>
  )
}
