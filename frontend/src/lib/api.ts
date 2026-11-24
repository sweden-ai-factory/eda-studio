export class ApiError extends Error {
  hint?: string
  status: number
  constructor(message: string, status: number, hint?: string) {
    super(message)
    this.status = status
    this.hint = hint
  }
}

/* The dataset (sub-project) every request works on. A response that arrives after the user switched to another
   dataset is dropped (AbortError), so results can never land in the wrong dataset. */
let datasetId: string | null = null
export const setApiDataset = (id: string | null) => {
  datasetId = id
}
export const apiDataset = () => datasetId
/** Project-level calls (loading, switching, saving) are never dropped. */
const PROJECT_LEVEL = /^\/dataset\/(load|demo|workspace|project|ui|close|state|sniff|upload|recent|preview)\b/

async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  let res: Response
  const ds = datasetId
  const headers: Record<string, string> = body instanceof FormData ? {} : { 'Content-Type': 'application/json' }
  if (ds) headers['X-EDA-Dataset'] = ds
  try {
    res = await fetch(`/api${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body),
      signal,
    })
  } catch (e: any) {
    if (e?.name === 'AbortError') throw e
    throw new ApiError('Cannot reach the analysis engine.', 0, 'Restart EDA Studio if this persists.')
  }
  const text = await res.text()
  if (ds && datasetId !== ds && !PROJECT_LEVEL.test(path)) throw new DOMException('The dataset was switched.', 'AbortError')
  let data: any = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = null
  }
  if (!res.ok) {
    if (data && typeof data.error === 'string') throw new ApiError(data.error, res.status, data.hint ?? undefined)
    if (data && data.detail) {
      const d = Array.isArray(data.detail) ? data.detail.map((x: any) => `${(x.loc || []).slice(1).join('.')}: ${x.msg}`).join('; ') : String(data.detail)
      throw new ApiError(`Invalid request - ${d}`, res.status)
    }
    throw new ApiError(`Request failed (${res.status})`, res.status)
  }
  return data as T
}

export const api = {
  get: <T,>(path: string, signal?: AbortSignal) => request<T>('GET', path, undefined, signal),
  post: <T,>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('POST', path, body ?? {}, signal),
  put: <T,>(path: string, body?: unknown) => request<T>('PUT', path, body ?? {}),
  del: <T,>(path: string) => request<T>('DELETE', path),
  upload: <T,>(path: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<T>('POST', path, fd)
  },
}

export const qs = (params: Record<string, any>) =>
  '?' +
  Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
    .join('&')
