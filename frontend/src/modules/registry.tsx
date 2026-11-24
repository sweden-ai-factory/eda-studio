/* Frontend module registry.
 *
 * To add a module: create a component under src/modules/<name>/ and add a
 * PageDef here (plus a backend file in backend/edastudio/modules/). The
 * sidebar, routing, title bar and "requires data" gating come for free.
 */
import { lazy, ReactNode } from 'react'
import {
  LayoutDashboard, BarChart3, Boxes, Brain, Braces, Clock3, Grid3x3, LineChart, ScatterChart, Shapes, SlidersHorizontal, Sparkles, Table2, Target, TrendingUp, Waypoints, Workflow, Sigma, PieChart,
} from 'lucide-react'

const OverviewPage = lazy(() => import('./project/OverviewPage'))
const SetupPage = lazy(() => import('./dataset/SetupPage'))
const TablePage = lazy(() => import('./dataset/TablePage'))
const ExplorePage = lazy(() => import('./explore/ExplorePage'))
const PCAPage = lazy(() => import('./multivariate/PCAPage'))
const ClusterPage = lazy(() => import('./multivariate/ClusterPage'))
const TSNEPage = lazy(() => import('./multivariate/TSNEPage'))
const PLSPage = lazy(() => import('./multivariate/PLSPage'))
const PredictPage = lazy(() => import('./predict/PredictPage'))
const ForecastPage = lazy(() => import('./predict/ForecastPage'))

export interface PageDef {
  id: string
  section: 'Data' | 'Explore' | 'Multivariate' | 'Prediction'
  title: string
  eyebrow: string
  icon: ReactNode
  render: () => ReactNode
  /** sub-items render indented under the previous top-level item */
  sub?: boolean
  /** page manages its own scrolling (full-height layouts) */
  fill?: boolean
  /** one-line description shown in the method chooser */
  hint?: string
  /** false = always available (cannot be switched off) */
  optional?: boolean
}

const ic = (C: any) => <C size={14} strokeWidth={2.2} />

export const PAGES: PageDef[] = [
  { id: 'overview', hint: 'Project dashboard with all built results', optional: false, section: 'Data', title: 'Overview', eyebrow: 'Project · Overview', icon: ic(LayoutDashboard), render: () => <OverviewPage /> },
  { id: 'setup', hint: 'Roles, encodings, preprocessing and row filters', optional: false, section: 'Data', title: 'Dataset setup', eyebrow: 'Data · Roles & preprocessing', icon: ic(SlidersHorizontal), render: () => <SetupPage /> },
  { id: 'table', hint: 'Browse, sort and search the raw rows', section: 'Data', title: 'Data table', eyebrow: 'Data · Browse rows', icon: ic(Table2), render: () => <TablePage />, fill: true },

  { id: 'explore:stats', hint: 'Descriptive statistics for every variable', section: 'Explore', title: 'Statistics', eyebrow: 'Univariate · Summary statistics', icon: ic(Sigma), render: () => <ExplorePage tab="stats" />, fill: true },
  { id: 'explore:dist', hint: 'Histograms, violins, box plots, ECDF and Q-Q', section: 'Explore', title: 'Distributions', eyebrow: 'Univariate · Histogram, violin, box, ECDF', icon: ic(BarChart3), render: () => <ExplorePage tab="dist" />, fill: true },
  { id: 'explore:ts', hint: 'Trends with rolling windows, split by group', section: 'Explore', title: 'Time series', eyebrow: 'Univariate · Trends & rolling windows', icon: ic(LineChart), render: () => <ExplorePage tab="ts" />, fill: true },
  { id: 'explore:corr', hint: 'Clustered correlation heat map and strongest pairs', section: 'Explore', title: 'Correlation', eyebrow: 'Bivariate · Correlation heat map', icon: ic(Grid3x3), render: () => <ExplorePage tab="corr" />, fill: true },
  { id: 'explore:scatter', hint: 'Two variables: colour by, bubble size, fit lines, density', section: 'Explore', title: 'Scatter & bubbles', eyebrow: 'Bivariate · Scatter and bubble plot', icon: ic(ScatterChart), render: () => <ExplorePage tab="scatter" />, fill: true },
  { id: 'explore:pairs', hint: 'Scatter matrix of up to 10 variables', section: 'Explore', title: 'Pair plot', eyebrow: 'Bivariate · Pairwise relationships', icon: ic(Braces), render: () => <ExplorePage tab="pairs" />, fill: true },
  { id: 'explore:cat', hint: 'Frequencies of categorical columns, cross-tabs', section: 'Explore', title: 'Categories', eyebrow: 'Univariate · Categorical frequencies', icon: ic(PieChart), render: () => <ExplorePage tab="cat" />, fill: true },
  { id: 'explore:missing', hint: 'Where values are missing', section: 'Explore', title: 'Missing values', eyebrow: 'Data quality · Missingness map', icon: ic(Shapes), render: () => <ExplorePage tab="missing" />, fill: true },

  { id: 'pca', hint: 'Scores, loadings, Q², outliers, group contributions', section: 'Multivariate', title: 'PCA', eyebrow: 'Multivariate · Principal components', icon: ic(Workflow), render: () => <PCAPage />, fill: true },
  { id: 'cluster', hint: 'k-means, DBSCAN, HDBSCAN on PCA scores or all variables', section: 'Multivariate', title: 'Clustering', eyebrow: 'Multivariate · k-means, DBSCAN & HDBSCAN · shown in PCA space', icon: ic(Boxes), render: () => <ClusterPage />, fill: true },
  { id: 'tsne', hint: 'Non-linear 2-D map of the observations', section: 'Multivariate', title: 't-SNE', eyebrow: 'Multivariate · Neighbour embedding', icon: ic(Waypoints), render: () => <TSNEPage />, fill: true },
  { id: 'pls', hint: 'Linear prediction of targets: VIP, coefficients, CV predictions', section: 'Prediction', title: 'PLS regression', eyebrow: 'Prediction · Partial least squares', icon: ic(Target), render: () => <PLSPage />, fill: true },
  { id: 'predict', hint: 'Pre-trained AI (TabICLv2), neural network or gradient boosting, compared with PLS', section: 'Prediction', title: 'Predict a target', eyebrow: 'Prediction · Pre-trained AI, neural network or gradient boosting', icon: ic(Brain), render: () => <PredictPage />, fill: true },
  { id: 'forecast', hint: 'Pre-trained Chronos-2 or a trained TimeXer: forecast a target or build a soft sensor', section: 'Prediction', title: 'Time-series forecast', eyebrow: 'Prediction · Chronos-2 or TimeXer · forecast & soft sensor', icon: ic(TrendingUp), render: () => <ForecastPage />, fill: true },
]

export const SECTIONS: PageDef['section'][] = ['Data', 'Explore', 'Multivariate', 'Prediction']
export const pageById = (id: string) => PAGES.find((p) => p.id === id)
export const HOME_ICON = <Sparkles size={14} />
export const CLOCK_ICON = <Clock3 size={14} />
