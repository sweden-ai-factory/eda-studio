import { createRoot } from 'react-dom/client'
import '@theme/fonts.css'
import '@theme/theme.css'
import './styles/base.css'
import './styles/ui.css'
import './styles/app.css'
import App from './App'
import ErrorBoundary from './components/ErrorBoundary'

createRoot(document.getElementById('root')!).render(
  <ErrorBoundary>
    <App />
  </ErrorBoundary>,
)
// a successful start clears the one-shot "reload after UI update" guard
setTimeout(() => {
  try {
    sessionStorage.removeItem('eda-reloaded')
  } catch {
    /* ignore */
  }
}, 5000)
