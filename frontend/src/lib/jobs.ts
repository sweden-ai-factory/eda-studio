/* Background model training: start a job, follow its progress, cancel it, and resume following a running job when
   the page is opened again (the job itself keeps running in the engine while you look at other pages). */
import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError } from './api'
import { notify, notifyError } from './store'

export interface JobProgress {
  stage?: string
  pct?: number
  epoch?: number
  epochs?: number
  fold?: number
  folds?: number
  curves?: { train: number[]; val: number[] }[]
}

export interface Job {
  id: string
  kind: string
  key: string
  title: string
  status: 'queued' | 'running' | 'done' | 'error' | 'cancelled'
  progress: JobProgress
  error?: string | null
  hint?: string | null
  seconds: number
  result?: any
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

async function follow(id: string, onUpdate: (j: Job) => void, alive: () => boolean): Promise<Job> {
  for (;;) {
    const j = await api.get<Job>(`/jobs/${id}?result=false`)
    if (!alive()) throw new DOMException('Stopped following', 'AbortError')
    onUpdate(j)
    if (j.status === 'done') return api.get<Job>(`/jobs/${id}`)
    if (j.status === 'error') throw new ApiError(j.error || 'Training failed', 500, j.hint || undefined)
    if (j.status === 'cancelled') return j
    await sleep(700)
  }
}

/** Training state for one page. `onResult` receives the finished result (only while the page is open). */
export function useTraining(kind: string, onResult: (result: any) => void) {
  const [job, setJob] = useState<Job | null>(null)
  const alive = useRef(true)
  const resultRef = useRef(onResult)
  resultRef.current = onResult
  const following = useRef<string | null>(null)

  const track = useCallback(async (j: Job) => {
    if (following.current === j.id) return
    following.current = j.id
    setJob(j)
    try {
      const fin = await follow(j.id, (u) => alive.current && following.current === j.id && setJob(u), () => alive.current && following.current === j.id)
      if (fin.status === 'done') resultRef.current(fin.result)
      else if (fin.status === 'cancelled') notify('Training cancelled', undefined, 'info')
    } catch (e) {
      notifyError(e)
    } finally {
      if (alive.current && following.current === j.id) {
        following.current = null
        setJob(null)
      }
    }
  }, [])

  useEffect(() => {
    alive.current = true
    api.get<{ jobs: Job[] }>(`/jobs/active?kind=${kind}`).then((r) => r.jobs[0] && track(r.jobs[0])).catch(() => undefined)
    return () => {
      alive.current = false
    }
  }, [kind, track])

  const start = useCallback(async (path: string, body: any) => {
    try {
      const r = await api.post<{ job: Job }>(path, body)
      track(r.job)
    } catch (e) {
      notifyError(e)
    }
  }, [track])

  const cancel = useCallback(() => {
    if (job) api.post(`/jobs/${job.id}/cancel`).catch(notifyError)
  }, [job])

  return { job, start, cancel }
}

/** Seconds -> a naive ISO string Plotly shows as-is (the engine's times are local clock times). */
export const isoTime = (sec: number | null | undefined) => (sec === null || sec === undefined ? null : new Date(sec * 1000).toISOString().slice(0, 19).replace('T', ' '))

export function durationText(sec: number): string {
  if (sec < 90) return `${Math.round(sec)} s`
  if (sec < 5400) return `${+(sec / 60).toFixed(1)} min`
  if (sec < 172800) return `${+(sec / 3600).toFixed(1)} h`
  return `${+(sec / 86400).toFixed(1)} d`
}

/** x value for a time axis: dates for clock time, the column's own units for numeric time (elapsed seconds, sample no.). */
export const timeX = (sec: number | null | undefined, kind: string | null | undefined, scale = 1) =>
  sec === null || sec === undefined ? null : kind === 'datetime' ? isoTime(sec) : sec / (scale || 1)
