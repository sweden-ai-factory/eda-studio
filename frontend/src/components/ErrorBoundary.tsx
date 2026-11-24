import { Component, ReactNode } from 'react'
import { RefreshCw, TriangleAlert } from 'lucide-react'

/** Keeps a crashing page from blanking the whole app. */
export default class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: string }, { error: Error | null }> {
  state = { error: null as Error | null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error) {
    // a stale lazy chunk (UI updated while open) is fixed by one reload
    if (/dynamically imported module|Loading chunk|Importing a module script failed/i.test(error.message)) {
      try {
        if (!sessionStorage.getItem('eda-reloaded')) {
          sessionStorage.setItem('eda-reloaded', '1')
          window.location.reload()
        }
      } catch {
        /* ignore */
      }
    }
    console.error(error)
  }

  componentDidUpdate(prev: { resetKey?: string }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null })
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <div className="empty-state">
        <div className="ic">
          <TriangleAlert size={26} color="var(--warn)" />
        </div>
        <h3>This view ran into a problem</h3>
        <p className="selectable" style={{ fontFamily: 'monospace', fontSize: 'var(--fs-meta)' }}>{this.state.error.message}</p>
        <p>Your data and results are safe. Reload the window or switch to another page.</p>
        <button className="btn primary" style={{ marginTop: 8 }} onClick={() => window.location.reload()}>
          <RefreshCw size={14} /> Reload
        </button>
      </div>
    )
  }
}
