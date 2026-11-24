export type Kind = 'numeric' | 'categorical' | 'datetime' | 'text'
export type Role = 'feature' | 'target' | 'id' | 'group' | 'time' | 'excluded'
export type Transform = 'none' | 'log10' | 'ln' | 'log1p' | 'sqrt' | 'inverse'

export interface OutlierRule {
  method: 'mad' | 'iqr' | 'percentile' | 'range'
  action: 'remove' | 'clip'
  k: number
  lo: number | null
  hi: number | null
}

export interface ColumnConfig {
  kind: Kind
  role: Role
  onehot: boolean
  transform: Transform
  outliers?: OutlierRule | null
}

export interface ColumnInfo {
  name: string
  detected: Kind
  n: number
  missing: number
  missing_frac: number
  unique: number
  constant: boolean
  min?: number | string
  max?: number | string
  mean?: number
  integer?: boolean
  positive?: boolean
  spark?: number[]
  top?: [string, number][]
  derived: boolean
  config: ColumnConfig
}

export interface FilterRule {
  column: string
  op: '==' | '!=' | '>' | '>=' | '<' | '<=' | 'in' | 'not in' | 'missing' | 'not missing'
  value: any
  enabled: boolean
  /** keep (default) or remove the rows where the condition holds */
  mode?: 'keep' | 'remove'
}

export interface FilterEffect {
  n_removed: number
  n_missing: number
  error?: string
}

export interface GlobalConfig {
  missing: 'median' | 'mean' | 'drop_rows'
  max_missing_col: number
  scaling: 'uv' | 'pareto' | 'center' | 'none'
  include_targets: boolean
  onehot_drop_first: boolean
  filters: FilterRule[]
  excluded_rows: number[]
}

export interface ColorOption {
  value: string
  label: string
  group: string
  type: 'numeric' | 'categorical'
  kind?: Kind
}

export interface SelectionInfo {
  id: string
  name: string
  color: string
  n: number
  source: string
}

export interface Summary {
  id: string
  title: string
  name: string
  source: { path?: string | null; kind: string; project?: string }
  import_options: ImportOptions
  n_rows: number
  n_cols: number
  n_active_rows: number
  filter_effects?: FilterEffect[]
  n_excluded: number
  n_outlier_rules: number
  memory_mb: number
  version: number
  data_version: number
  notes: string[]
  warnings: string[]
  columns: ColumnInfo[]
  config: GlobalConfig
  matrix: { ok: boolean; n_rows?: number; n_features?: number; n_onehot?: number; n_targets?: number; warnings?: string[]; error?: string; hint?: string }
  selections: SelectionInfo[]
  color_options: ColorOption[]
}

export interface ImportOptions {
  sep: string
  decimal: string
  encoding: string
  header: boolean
  skip_rows: number
  sheet: string | null
  parse_dates: boolean
  /** columns to import (null = all non-empty) */
  columns?: string[] | null
}

export interface RecentItem {
  path: string
  name: string
  kind: 'file' | 'project'
  opened: number
  rows?: number
  cols?: number
  title?: string | null
  n_datasets?: number | null
}

export interface DatasetInfo {
  id: string
  title: string
  name: string
  n_rows: number
  n_active_rows: number
  n_cols: number
  kind?: string | null
  n_features: number
  n_targets: number
  n_groups: number
  n_excluded: number
  n_outlier_rules: number
  created?: number
}

export interface Workspace {
  name: string
  path: string | null
  active: string | null
  datasets: DatasetInfo[]
}

export interface ColorEncoding {
  type: 'numeric' | 'categorical'
  name: string
  values: (number | string | null)[]
  levels?: string[]
  counts?: Record<string, number>
  colors?: Record<string, string>
  min?: number
  max?: number
  datetime?: boolean
  note?: string
}
