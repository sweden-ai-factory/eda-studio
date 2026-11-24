import { useState } from 'react'
import { Hammer } from 'lucide-react'
import { BUILD_TASKS, runBuild } from '../../lib/build'
import { isEnabled, notify, saveDefaultEnabled, useApp } from '../../lib/store'
import { Button, Modal, Toggle } from '../../components/ui'
import MethodChooser, { ALL_IDS, normalize } from './MethodChooser'

/** Change the methods of the current project later on; newly added models are built right away. */
export default function MethodsDialog() {
  const enabled = useApp((s) => s.enabled)
  const setOpen = useApp((s) => s.setMethodsOpen)
  const [value, setValue] = useState<string[]>(normalize(enabled ?? ALL_IDS))
  const [remember, setRemember] = useState(false)
  const [build, setBuild] = useState(true)

  const apply = async () => {
    const st = useApp.getState()
    const next = value.length === ALL_IDS.length ? null : value
    const added = value.filter((id) => !isEnabled(enabled, id))
    st.setEnabled(next)
    if (remember) saveDefaultEnabled(next)
    if (!isEnabled(next, st.page)) st.go('overview')
    setOpen(false)
    const toBuild = added.filter((id) => BUILD_TASKS.some((t) => t.id === id) && !st.results[id === 'cluster' ? 'cluster' : id])
    if (build && toBuild.length) {
      st.setBusy('app', 'Building new methods…')
      await runBuild(toBuild, (id, s) => {
        if (s.status === 'running') st.setBusy('app', `Building ${BUILD_TASKS.find((t) => t.id === id)?.label}…`)
        if (s.status === 'error') notify('Build failed', s.detail, 'error')
      })
      st.setBusy('app', null)
      notify('Methods updated', `${toBuild.length} new method${toBuild.length > 1 ? 's' : ''} built.`)
    } else notify('Methods updated')
  }

  return (
    <Modal
      title="Methods in this project"
      sub="Choose which views and models appear in the sidebar. Hidden methods keep their results."
      onClose={() => setOpen(false)}
      width={1080}
      footer={
        <>
          <Toggle checked={remember} onChange={setRemember} label="Use as my default for new projects" />
          <Toggle checked={build} onChange={setBuild} label="Build newly added models now" />
          <div className="spacer" />
          <Button onClick={() => setOpen(false)}>Cancel</Button>
          <Button variant="primary" icon={<Hammer size={14} />} onClick={apply}>Apply</Button>
        </>
      }
    >
      <MethodChooser value={value} onChange={setValue} />
    </Modal>
  )
}
