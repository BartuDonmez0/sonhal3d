import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ChevronDown,
  CircleHelp,
  Clock,
  Columns2,
  Download,
  Eye,
  FileImage,
  FileJson,
  FileText,
  Flame,
  FolderArchive,
  Layers,
  Maximize2,
  Plus,
  Redo2,
  RotateCcw,
  Ruler,
  Sliders,
  SplitSquareHorizontal,
  Undo2,
  UserCheck,
  Users,
  X,
} from 'lucide-react'
import { computeClinicalMeasurements } from './clinicalMath'
import { HeadViewport3D, type HeadViewportHandle } from './components/HeadViewport3D'
import { UploadScreen } from './components/UploadScreen'
import {
  STANDARD_VIEWS,
  type ComparisonMode,
  type NoseToolSpec,
  type SessionSummary,
  type ViewPresetKey,
} from './types'

type PanelTab = 'tools' | 'export'

interface PerSessionEditState {
  sliders: Record<string, number>
  undoStack: Record<string, number>[]
  redoStack: Record<string, number>[]
}

function buildZeroSliders(tools: NoseToolSpec[]): Record<string, number> {
  const z: Record<string, number> = {}
  for (const t of tools) z[t.key] = t.default ?? 0
  return z
}

async function downloadBlobFromEndpoint(
  url: string,
  method: 'GET' | 'POST',
  fallbackName: string,
  bodyObj?: unknown,
) {
  const res = await fetch(url, {
    method,
    headers: bodyObj ? { 'Content-Type': 'application/json' } : undefined,
    body: bodyObj ? JSON.stringify(bodyObj) : undefined,
  })
  if (!res.ok) throw new Error('Dosya indirilemedi.')
  const blob = await res.blob()
  const cd = res.headers.get('Content-Disposition') ?? ''
  const match = cd.match(/filename="?([^"]+)"?/)
  const filename = match?.[1] ?? fallbackName
  const objUrl = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = objUrl
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(objUrl), 2000)
}

export function App() {
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const [screen, setScreen] = useState<'upload' | 'editor'>('upload')

  // Independent slider & undo/redo state per person (Kişi 1, Kişi 2, Kişi 3...)
  const [editMap, setEditMap] = useState<Record<string, PerSessionEditState>>({})
  const preDragSnapshotRef = useRef<Record<string, number> | null>(null)

  // Live wall clock for screen recording rule (Section 10.2: "kayıtta saat görünmelidir")
  const [wallClock, setWallClock] = useState<string>(() => new Date().toLocaleTimeString('tr-TR'))
  useEffect(() => {
    const id = window.setInterval(() => {
      setWallClock(new Date().toLocaleTimeString('tr-TR'))
    }, 1000)
    return () => window.clearInterval(id)
  }, [])

  // Sync any sessions if browser refreshes during active work
  useEffect(() => {
    fetch('/api/sessions')
      .then((r) => (r.ok ? r.json() : []))
      .then((list: SessionSummary[]) => {
        if (Array.isArray(list) && list.length > 0) {
          setSessions(list)
          setEditMap((prev) => {
            const next = { ...prev }
            for (const s of list) {
              if (!next[s.session_id]) {
                next[s.session_id] = {
                  sliders: buildZeroSliders(s.tools),
                  undoStack: [],
                  redoStack: [],
                }
              }
            }
            return next
          })
        }
      })
      .catch(() => {})
  }, [])

  const activeSession = useMemo(
    () => sessions.find((s) => s.session_id === activeSessionId) ?? null,
    [sessions, activeSessionId],
  )

  const currentEditState: PerSessionEditState = useMemo(() => {
    if (!activeSession) return { sliders: {}, undoStack: [], redoStack: [] }
    return (
      editMap[activeSession.session_id] ?? {
        sliders: buildZeroSliders(activeSession.tools),
        undoStack: [],
        redoStack: [],
      }
    )
  }, [activeSession, editMap])

  const sliderValues = currentEditState.sliders
  const undoStack = currentEditState.undoStack
  const redoStack = currentEditState.redoStack

  const [activeToolKey, setActiveToolKey] = useState<string | null>(null)
  const [panelTab, setPanelTab] = useState<PanelTab>('tools')
  const [comparisonMode, setComparisonMode] = useState<ComparisonMode>('side_by_side')
  const [activePreset, setActivePreset] = useState<ViewPresetKey | null>('front')
  const [showHeatmap, setShowHeatmap] = useState(false)
  const [showMeasurements, setShowMeasurements] = useState(false)
  const [holdingBeforePeek, setHoldingBeforePeek] = useState(false)
  const [exportingBusy, setExportingBusy] = useState<string | null>(null)

  const viewportRef = useRef<HeadViewportHandle | null>(null)

  const openSessionInEditor = useCallback((sess: SessionSummary) => {
    setEditMap((prev) => {
      if (prev[sess.session_id]) return prev
      return {
        ...prev,
        [sess.session_id]: {
          sliders: buildZeroSliders(sess.tools),
          undoStack: [],
          redoStack: [],
        },
      }
    })
    setActiveSessionId(sess.session_id)
    setActiveToolKey(null)
    setActivePreset('front')
    setScreen('editor')
  }, [])

  const handleModelsGenerated = useCallback((newSessions: SessionSummary[]) => {
    if (newSessions.length === 0) return
    const newLabels = new Set(newSessions.map((x) => x.person_label.trim().toLowerCase()))
    const newIds = new Set(newSessions.map((x) => x.session_id))
    setSessions((prev) => [
      ...prev.filter(
        (x) => !newIds.has(x.session_id) && !newLabels.has(x.person_label.trim().toLowerCase()),
      ),
      ...newSessions,
    ])
    setEditMap((prev) => {
      const next = { ...prev }
      for (const s of newSessions) {
        next[s.session_id] = {
          sliders: buildZeroSliders(s.tools),
          undoStack: [],
          redoStack: [],
        }
      }
      return next
    })
    setActiveSessionId(newSessions[0].session_id)
    setPanelTab('tools')
    setComparisonMode('side_by_side')
    setActivePreset('front')
    setShowHeatmap(false)
    setScreen('editor')
  }, [])

  const handleDeleteSingleSession = useCallback(
    async (sessionId: string) => {
      await fetch(`/api/sessions/${sessionId}`, { method: 'DELETE' }).catch(() => {})
      setSessions((prev) => {
        const remaining = prev.filter((x) => x.session_id !== sessionId)
        if (activeSessionId === sessionId) {
          if (remaining.length > 0) {
            setActiveSessionId(remaining[remaining.length - 1].session_id)
          } else {
            setActiveSessionId(null)
            setScreen('upload')
          }
        }
        return remaining
      })
      setEditMap((prev) => {
        const cp = { ...prev }
        delete cp[sessionId]
        return cp
      })
    },
    [activeSessionId],
  )

  const handleWipeSessions = useCallback(async () => {
    await fetch('/api/sessions', { method: 'DELETE' })
    setSessions([])
    setEditMap({})
    setActiveSessionId(null)
    setScreen('upload')
  }, [])

  const updateCurrentEdit = useCallback(
    (updater: (st: PerSessionEditState) => PerSessionEditState) => {
      if (!activeSession) return
      const sid = activeSession.session_id
      setEditMap((prev) => {
        const cur = prev[sid] ?? {
          sliders: buildZeroSliders(activeSession.tools),
          undoStack: [],
          redoStack: [],
        }
        return { ...prev, [sid]: updater(cur) }
      })
    },
    [activeSession],
  )

  const handleUndo = useCallback(() => {
    if (undoStack.length === 0) return
    updateCurrentEdit((st) => {
      if (st.undoStack.length === 0) return st
      const prev = st.undoStack[st.undoStack.length - 1]
      return {
        sliders: prev,
        undoStack: st.undoStack.slice(0, -1),
        redoStack: [...st.redoStack, { ...st.sliders }],
      }
    })
  }, [undoStack.length, updateCurrentEdit])

  const handleRedo = useCallback(() => {
    if (redoStack.length === 0) return
    updateCurrentEdit((st) => {
      if (st.redoStack.length === 0) return st
      const next = st.redoStack[st.redoStack.length - 1]
      return {
        sliders: next,
        undoStack: [...st.undoStack, { ...st.sliders }],
        redoStack: st.redoStack.slice(0, -1),
      }
    })
  }, [redoStack.length, updateCurrentEdit])

  // Keyboard shortcuts: Cmd/Ctrl+Z (Undo) & Cmd/Ctrl+Shift+Z / Ctrl+Y (Redo)
  useEffect(() => {
    if (screen !== 'editor') return
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' && (e.target as HTMLInputElement).type === 'text') return
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) handleRedo()
        else handleUndo()
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault()
        handleRedo()
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [screen, handleUndo, handleRedo])

  // Select a tool -> automatically fly camera to its reference view (Mandatory F7!)
  const handleSelectTool = useCallback((tool: NoseToolSpec) => {
    setActiveToolKey(tool.key)
    setActivePreset(tool.reference_view)
    viewportRef.current?.flyToPreset(tool.reference_view)
  }, [])

  const handleSliderPointerDown = () => {
    preDragSnapshotRef.current = { ...sliderValues }
  }

  const handleSliderChange = (tool: NoseToolSpec, newVal: number) => {
    if (activeToolKey !== tool.key) {
      handleSelectTool(tool)
    }
    updateCurrentEdit((st) => ({
      ...st,
      sliders: { ...st.sliders, [tool.key]: newVal },
    }))
  }

  const handleSliderCommit = () => {
    const snap = preDragSnapshotRef.current
    preDragSnapshotRef.current = null
    if (!snap) return
    const changed = Object.keys(sliderValues).some(
      (k) => Math.abs((sliderValues[k] ?? 0) - (snap[k] ?? 0)) > 1e-4,
    )
    if (changed) {
      updateCurrentEdit((st) => ({
        ...st,
        undoStack: [...st.undoStack.slice(-29), snap],
        redoStack: [],
      }))
    }
  }

  const handleResetSingleTool = (toolKey: string) => {
    if (Math.abs(sliderValues[toolKey] ?? 0) < 1e-4) return
    updateCurrentEdit((st) => ({
      sliders: { ...st.sliders, [toolKey]: 0 },
      undoStack: [...st.undoStack.slice(-29), { ...st.sliders }],
      redoStack: [],
    }))
  }

  const handleResetAll = () => {
    if (!activeSession) return
    const hasAny = Object.values(sliderValues).some((v) => Math.abs(v) > 1e-4)
    if (!hasAny) return
    updateCurrentEdit((st) => ({
      sliders: buildZeroSliders(activeSession.tools),
      undoStack: [...st.undoStack.slice(-29), { ...st.sliders }],
      redoStack: [],
    }))
  }

  const handlePresetClick = (presetKey: ViewPresetKey) => {
    setActivePreset(presetKey)
    viewportRef.current?.flyToPreset(presetKey)
  }

  const clinicalMeasurements = useMemo(() => {
    if (!activeSession) return null
    return computeClinicalMeasurements(activeSession.landmarks_3d_mm, sliderValues)
  }, [activeSession, sliderValues])

  const modifiedCount = useMemo(
    () => Object.values(sliderValues).filter((v) => Math.abs(v) > 0.01).length,
    [sliderValues],
  )

  const handleExportAction = async (
    kind:
      | 'all_persons'
      | 'full'
      | 'orig_glb'
      | 'edit_glb'
      | 'obj_zip'
      | 'json'
      | 'pafta_png'
      | 'pafta_pdf',
  ) => {
    if (!activeSession) return
    setExportingBusy(kind)
    const sid = activeSession.session_id
    const safe = activeSession.person_label.toLowerCase().replace(/\s+/g, '_')
    const body = { slider_values: sliderValues, measurements: clinicalMeasurements }
    try {
      if (kind === 'all_persons') {
        const allPayload: Record<string, unknown> = {}
        for (const s of sessions) {
          const sl = editMap[s.session_id]?.sliders ?? buildZeroSliders(s.tools)
          const ms = computeClinicalMeasurements(s.landmarks_3d_mm, sl)
          allPayload[s.session_id] = { slider_values: sl, measurements: ms }
        }
        await downloadBlobFromEndpoint(
          '/api/export/all-packages',
          'POST',
          'tum_kisiler_teslim_paketi.zip',
          { sessions: allPayload },
        )
      } else if (kind === 'pafta_png') {
        await viewportRef.current?.exportClinicalPafta('png')
      } else if (kind === 'pafta_pdf') {
        await viewportRef.current?.exportClinicalPafta('pdf')
      } else if (kind === 'orig_glb') {
        await downloadBlobFromEndpoint(`/api/sessions/${sid}/original.glb`, 'GET', `${safe}_oncesi.glb`)
      } else if (kind === 'edit_glb') {
        await downloadBlobFromEndpoint(
          `/api/sessions/${sid}/export/edited.glb`,
          'POST',
          `${safe}_sonrasi.glb`,
          body,
        )
      } else if (kind === 'obj_zip') {
        await downloadBlobFromEndpoint(
          `/api/sessions/${sid}/export/obj-zip`,
          'POST',
          `${safe}_obj_doku.zip`,
          body,
        )
      } else if (kind === 'json') {
        await downloadBlobFromEndpoint(
          `/api/sessions/${sid}/export/changes.json`,
          'POST',
          `${safe}_degisiklikler.json`,
          body,
        )
      } else if (kind === 'full') {
        await downloadBlobFromEndpoint(
          `/api/sessions/${sid}/export/full-package`,
          'POST',
          `${safe}_tam_teslim_paketi.zip`,
          body,
        )
      }
    } catch (e) {
      alert(e instanceof Error ? e.message : 'Dışa aktarma hatası')
    } finally {
      setExportingBusy(null)
    }
  }

  return (
    <div
      className={`flex flex-col bg-slate-50 text-slate-900 ${
        screen === 'editor' && activeSession
          ? 'min-h-screen lg:h-dvh lg:max-h-dvh lg:overflow-hidden'
          : 'min-h-screen'
      }`}
    >
      {/* Top Clinical Navigation Bar */}
      <header className="bg-slate-900 text-white border-b border-slate-800 px-4 sm:px-6 py-2 flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-teal-500 flex items-center justify-center font-black text-slate-950 text-sm shadow-xs">
            3D
          </div>
          <div className="flex items-center gap-2">
            <span className="font-bold text-sm sm:text-base tracking-tight">
              Pro Sicht • 3D Burun Simülasyonu
            </span>
            <span className="hidden md:inline-block px-2 py-0.5 text-[10px] font-semibold rounded-full bg-teal-500/20 text-teal-300 border border-teal-500/30">
              Lokal KVKK Uyumlu
            </span>
          </div>
        </div>

        {/* Center Session Switcher: Clean chips with (x) delete up to 3 persons; sleek dropdown if >3 */}
        <div className="flex flex-wrap items-center gap-1.5">
          {sessions.length > 0 && sessions.length <= 3 &&
            sessions.map((s) => {
              const isCurrent = screen === 'editor' && activeSession?.session_id === s.session_id
              const personEdits = Object.values(editMap[s.session_id]?.sliders ?? {}).filter(
                (v) => Math.abs(v) > 0.01,
              ).length
              return (
                <div
                  key={s.session_id}
                  onClick={() => openSessionInEditor(s)}
                  className={`inline-flex items-center gap-1.5 pl-2.5 pr-1.5 py-1 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    isCurrent
                      ? 'bg-teal-500 text-slate-950 shadow-xs'
                      : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                  }`}
                >
                  <UserCheck className="w-3.5 h-3.5 shrink-0" />
                  <span>{s.person_label}</span>
                  <span className={isCurrent ? 'text-slate-900/80 font-mono' : 'text-teal-400 font-mono'}>
                    {s.elapsed_seconds}s
                  </span>
                  {personEdits > 0 && (
                    <span
                      className={`px-1.5 rounded-full text-[10px] ${
                        isCurrent ? 'bg-slate-900 text-teal-300' : 'bg-teal-500/25 text-teal-300'
                      }`}
                    >
                      {personEdits}
                    </span>
                  )}
                  <button
                    type="button"
                    title={`${s.person_label} modelini kapat`}
                    onClick={(e) => {
                      e.stopPropagation()
                      void handleDeleteSingleSession(s.session_id)
                    }}
                    className={`p-0.5 rounded transition cursor-pointer ${
                      isCurrent
                        ? 'text-slate-900/65 hover:text-rose-900 hover:bg-black/10'
                        : 'text-slate-400 hover:text-rose-300 hover:bg-slate-600/60'
                    }`}
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              )
            })}

          {sessions.length > 3 && (
            <div className="inline-flex items-center gap-1 bg-slate-800 border border-slate-700 rounded-lg px-2 py-1">
              <Users className="w-3.5 h-3.5 text-teal-400 shrink-0" />
              <div className="relative flex items-center">
                <select
                  value={activeSession?.session_id ?? ''}
                  onChange={(e) => {
                    const found = sessions.find((x) => x.session_id === e.target.value)
                    if (found) openSessionInEditor(found)
                  }}
                  className="appearance-none bg-transparent text-xs font-semibold text-white pr-5 pl-1 py-0.5 focus:outline-none cursor-pointer"
                >
                  {sessions.map((s) => (
                    <option key={s.session_id} value={s.session_id} className="bg-slate-900 text-white">
                      {s.person_label} ({s.elapsed_seconds}s)
                    </option>
                  ))}
                </select>
                <ChevronDown className="w-3.5 h-3.5 text-slate-400 pointer-events-none absolute right-0.5" />
              </div>
              {activeSession && (
                <button
                  type="button"
                  title={`${activeSession.person_label} kaydını sil`}
                  onClick={() => void handleDeleteSingleSession(activeSession.session_id)}
                  className="p-0.5 rounded text-slate-400 hover:text-rose-400 hover:bg-slate-700 cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          )}

          {sessions.length > 0 && (
            <button
              onClick={() => setScreen('upload')}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold transition cursor-pointer ${
                screen === 'upload'
                  ? 'bg-white text-slate-900'
                  : 'bg-slate-800 text-slate-200 hover:bg-slate-700 border border-slate-700'
              }`}
            >
              <Plus className="w-3.5 h-3.5" />
              Yeni Yükle
            </button>
          )}
        </div>

        {/* Right Speed Badge & Screen-Recording Clock (Section 10.2) */}
        <div className="flex items-center gap-2.5 text-xs">
          {activeSession && screen === 'editor' && (
            <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-medium">
              <span>Üretim: {activeSession.elapsed_seconds} sn</span>
              {activeSession.video_frames_used > 0 && (
                <span className="text-indigo-300">• +{activeSession.video_frames_used} video karesi</span>
              )}
            </div>
          )}
          <div
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-800 border border-slate-700 font-mono text-slate-200 font-semibold"
            title="Test üretimi ekran kaydı için canlı sistem saati"
          >
            <Clock className="w-3.5 h-3.5 text-teal-400" />
            {wallClock}
          </div>
        </div>
      </header>

      {/* Main Content */}
      {screen === 'upload' || !activeSession ? (
        <main className="flex-1 overflow-y-auto">
          <UploadScreen
            existingSessions={sessions}
            onSelectExistingSession={openSessionInEditor}
            onDeleteExistingSession={handleDeleteSingleSession}
            onModelsGenerated={handleModelsGenerated}
            onWipeAllSessions={handleWipeSessions}
          />
        </main>
      ) : (
        <main className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
          {/* Left / Center 3D Model & Comparison Area */}
          <section className="flex-1 min-h-0 min-w-0 flex flex-col p-2.5 sm:p-3 gap-2.5 overflow-hidden">
            {/* Top Toolbar: 6 Standard Views + Comparison Modes + Overlays */}
            <div className="bg-white border border-slate-200 rounded-2xl p-2 shadow-xs flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1">
                <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 px-1.5 hidden xl:inline">
                  Görünüm:
                </span>
                {STANDARD_VIEWS.map((v) => (
                  <button
                    key={v.key}
                    type="button"
                    onClick={() => handlePresetClick(v.key)}
                    className={`px-2.5 py-1.5 rounded-xl text-xs font-semibold transition cursor-pointer ${
                      activePreset === v.key
                        ? 'bg-slate-900 text-white shadow-xs'
                        : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                    }`}
                  >
                    {v.label}{' '}
                    <span className={activePreset === v.key ? 'text-teal-300' : 'text-slate-400'}>
                      {v.shortAngle}
                    </span>
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <div className="inline-flex rounded-xl bg-slate-100 p-0.5 border border-slate-200">
                  <button
                    type="button"
                    onClick={() => setComparisonMode('side_by_side')}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                      comparisonMode === 'side_by_side'
                        ? 'bg-white text-teal-800 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <Columns2 className="w-3.5 h-3.5" />
                    Yan Yana
                  </button>
                  <button
                    type="button"
                    onClick={() => setComparisonMode('curtain')}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                      comparisonMode === 'curtain'
                        ? 'bg-white text-teal-800 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <SplitSquareHorizontal className="w-3.5 h-3.5" />
                    Perde
                  </button>
                  <button
                    type="button"
                    onClick={() => setComparisonMode('single')}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                      comparisonMode === 'single'
                        ? 'bg-white text-teal-800 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    <Maximize2 className="w-3.5 h-3.5" />
                    Tekli
                  </button>
                </div>

                {comparisonMode === 'single' && (
                  <button
                    type="button"
                    onPointerDown={() => setHoldingBeforePeek(true)}
                    onPointerUp={() => setHoldingBeforePeek(false)}
                    onPointerLeave={() => setHoldingBeforePeek(false)}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100 cursor-pointer select-none"
                  >
                    <Eye className="w-3.5 h-3.5" />
                    Basılı Tut: Öncesi
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => setShowMeasurements((s) => !s)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                    showMeasurements
                      ? 'bg-sky-50 text-sky-800 border-sky-300'
                      : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <Ruler className="w-3.5 h-3.5" />
                  Ölçümler
                </button>

                <button
                  type="button"
                  onClick={() => setShowHeatmap((s) => !s)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                    showHeatmap
                      ? 'bg-rose-50 text-rose-800 border-rose-300'
                      : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <Flame className="w-3.5 h-3.5" />
                  Fark Haritası
                </button>
              </div>
            </div>

            {/* 3D Canvas Container */}
            <div className="flex-1 min-h-[380px] lg:min-h-0 relative">
              <HeadViewport3D
                ref={viewportRef}
                personLabel={activeSession.person_label}
                elapsedSeconds={activeSession.elapsed_seconds}
                glbUrl={activeSession.original_glb_url}
                morphBinUrl={activeSession.morph_bin_url}
                morphMeta={activeSession.morph_meta}
                baseLandmarksMM={activeSession.landmarks_3d_mm}
                tools={activeSession.tools}
                sliderValues={sliderValues}
                comparisonMode={comparisonMode}
                showHeatmap={showHeatmap}
                showMeasurements={showMeasurements}
                holdingBeforePeek={holdingBeforePeek}
                activePreset={activePreset}
                onPresetChangedByOrbit={() => setActivePreset(null)}
              />
            </div>
          </section>

          {/* Right Control Panel — Unified 12 Nose Editing Tools (No 6+6 Split) */}
          <aside className="w-full lg:w-[400px] xl:w-[515px] 2xl:w-[555px] bg-white border-t lg:border-t-0 lg:border-l border-slate-200 flex flex-col shrink-0 max-h-[85vh] lg:max-h-none lg:min-h-0">
            <div className="px-3.5 py-2 border-b border-slate-200 flex items-center justify-between gap-2 shrink-0">
              <div className="flex items-center gap-2 min-w-0">
                <Sliders className="w-4 h-4 text-teal-600 shrink-0" />
                <span className="font-bold text-sm text-slate-900 truncate">
                  {activeSession.person_label} • Araçlar
                </span>
                {modifiedCount > 0 && (
                  <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-teal-50 text-teal-700 border border-teal-200 shrink-0">
                    {modifiedCount} aktif
                  </span>
                )}
              </div>

              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  disabled={undoStack.length === 0}
                  onClick={handleUndo}
                  title="Geri Al (Ctrl/Cmd+Z)"
                  className="p-1.5 rounded-lg text-slate-600 hover:bg-slate-100 disabled:opacity-35 cursor-pointer"
                >
                  <Undo2 className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  disabled={redoStack.length === 0}
                  onClick={handleRedo}
                  title="İleri Al (Ctrl/Cmd+Shift+Z)"
                  className="p-1.5 rounded-lg text-slate-600 hover:bg-slate-100 disabled:opacity-35 cursor-pointer"
                >
                  <Redo2 className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  disabled={modifiedCount === 0}
                  onClick={handleResetAll}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold text-rose-700 bg-rose-50 hover:bg-rose-100 disabled:opacity-40 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Sıfırla
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-1 p-1.5 bg-slate-50 border-b border-slate-200 shrink-0">
              <button
                type="button"
                onClick={() => setPanelTab('tools')}
                className={`py-1.5 px-2.5 rounded-lg text-xs font-bold transition cursor-pointer flex items-center justify-center gap-1.5 ${
                  panelTab === 'tools'
                    ? 'bg-white text-teal-800 shadow-xs border border-slate-200/80'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Sliders className="w-3.5 h-3.5" />
                Burun Araçları ({activeSession.tools.length})
              </button>
              <button
                type="button"
                onClick={() => setPanelTab('export')}
                className={`py-1.5 px-2.5 rounded-lg text-xs font-bold transition cursor-pointer flex items-center justify-center gap-1.5 ${
                  panelTab === 'export'
                    ? 'bg-white text-slate-900 shadow-xs border border-slate-200/80'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Download className="w-3.5 h-3.5" />
                Pafta & Çıktı
              </button>
            </div>

            <div className="flex-1 min-h-0 overflow-y-auto p-2.5">
              {panelTab === 'tools' && (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2 gap-2 content-start">
                  {activeSession.tools.map((tool, idx) => {
                    const val = sliderValues[tool.key] ?? 0
                    const isSelected = activeToolKey === tool.key
                    const isModified = Math.abs(val) > 0.01
                    const shortUnit = tool.unit === 'derece' ? '°' : tool.unit === '%' ? '%' : ` ${tool.unit}`
                    const formattedVal =
                      tool.unit === '%'
                        ? `${val.toFixed(0)}%`
                        : `${val > 0.01 ? '+' : ''}${val.toFixed(1)}${shortUnit}`

                    // Zero-centered active progress highlight calculation
                    const span = Math.max(tool.max - tool.min, 1e-4)
                    const zeroPct = ((0 - tool.min) / span) * 100
                    const curPct = ((val - tool.min) / span) * 100
                    const fillLeft = Math.min(zeroPct, curPct)
                    const fillWidth = Math.abs(curPct - zeroPct)
                    const isRightCol = idx % 2 === 1
                    const isBottomRows = idx >= activeSession.tools.length - 2

                    return (
                      <div
                        key={tool.key}
                        onClick={() => handleSelectTool(tool)}
                        className={`rounded-xl px-2.5 py-2 border transition cursor-pointer ${
                          isSelected
                            ? 'bg-teal-50/45 border-teal-400 shadow-xs'
                            : isModified
                              ? 'bg-white border-teal-200/90'
                              : 'bg-white border-slate-200/90 hover:border-slate-300'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1.5 mb-1.5">
                          <div className="flex items-center gap-1 min-w-0">
                            <span className="font-semibold text-[12px] text-slate-900 truncate">
                              {tool.label}
                            </span>

                            {/* Compact (?) Hover Tooltip */}
                            <div
                              className="relative group inline-flex items-center shrink-0"
                              onClick={(e) => e.stopPropagation()}
                            >
                              <CircleHelp className="w-3.5 h-3.5 text-slate-400 hover:text-teal-600 transition cursor-help" />
                              <div
                                className={`pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity duration-150 absolute ${
                                  isRightCol ? 'xl:right-0 left-0 xl:left-auto' : 'left-0'
                                } ${
                                  isBottomRows ? 'bottom-full mb-1.5' : 'top-full mt-1.5'
                                } w-56 p-2.5 rounded-xl bg-slate-900 text-slate-100 text-[11px] leading-relaxed shadow-xl border border-slate-700 z-50`}
                              >
                                <p className="font-semibold text-teal-300 mb-0.5">{tool.label}</p>
                                <p>{tool.description}</p>
                                <p className="text-[10px] text-slate-400 mt-1 font-mono">
                                  Görünüm: {tool.reference_views_label} • {tool.min}..+{tool.max}{' '}
                                  {tool.unit}
                                </p>
                              </div>
                            </div>
                          </div>

                          <div className="flex items-center gap-0.5 shrink-0">
                            <span
                              className={`font-mono text-[11px] font-bold px-1.5 py-0.5 rounded-md transition ${
                                isModified ? 'bg-teal-600 text-white' : 'bg-slate-100 text-slate-600'
                              }`}
                            >
                              {formattedVal}
                            </span>
                            {isModified && (
                              <button
                                type="button"
                                title="Sıfırla"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  handleResetSingleTool(tool.key)
                                }}
                                className="text-xs text-slate-400 hover:text-rose-600 px-0.5 cursor-pointer"
                              >
                                ×
                              </button>
                            )}
                          </div>
                        </div>

                        {/* Zero-centered visual slider bar */}
                        <div className="relative flex items-center">
                          <div className="pointer-events-none absolute inset-x-0 h-1.5 rounded-full bg-slate-200 overflow-hidden">
                            {fillWidth > 0.2 && (
                              <div
                                style={{ left: `${fillLeft}%`, width: `${fillWidth}%` }}
                                className="absolute inset-y-0 bg-teal-500 rounded-full"
                              />
                            )}
                          </div>
                          {tool.min < 0 && tool.max > 0 && (
                            <div
                              style={{ left: `${zeroPct}%` }}
                              className="pointer-events-none absolute w-[2px] h-2.5 bg-slate-400/70 -translate-x-1/2 rounded-full"
                            />
                          )}
                          <input
                            type="range"
                            className="relative z-10 w-full surgical-slider !bg-transparent"
                            min={tool.min}
                            max={tool.max}
                            step={tool.step}
                            value={val}
                            title="Sıfırlamak için çift tıklayın"
                            onDoubleClick={() => handleResetSingleTool(tool.key)}
                            onPointerDown={handleSliderPointerDown}
                            onChange={(e) => handleSliderChange(tool, parseFloat(e.target.value))}
                            onPointerUp={handleSliderCommit}
                            onKeyUp={handleSliderCommit}
                          />
                        </div>

                        <div className="flex justify-between text-[10px] font-mono text-slate-400 mt-0.5">
                          <span>
                            {tool.min > 0 ? `+${tool.min}` : tool.min}
                            {shortUnit}
                          </span>
                          {tool.min < 0 && tool.max > 0 && <span>0</span>}
                          <span>
                            +{tool.max}
                            {shortUnit}
                          </span>
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}

              {panelTab === 'export' && (
                <div className="space-y-3.5">
                  {/* Multi-Person All-in-One Export when 2+ persons exist */}
                  {sessions.length > 1 && (
                    <div className="bg-indigo-50/80 border border-indigo-200 rounded-2xl p-3.5 space-y-2">
                      <div className="flex items-center gap-2 text-indigo-950 font-bold text-sm">
                        <Users className="w-4 h-4 text-indigo-600" />
                        Tüm Kişiler ({sessions.length} Kişi) Toplu Teslim Paketi
                      </div>
                      <p className="text-xs text-indigo-900/80 leading-relaxed">
                        Üretilen {sessions.map((s) => s.person_label).join(', ')} modellerinin tamamını kişi
                        klasörlerine ayrılmış tek ZIP olarak indirir.
                      </p>
                      <button
                        type="button"
                        disabled={Boolean(exportingBusy)}
                        onClick={() => void handleExportAction('all_persons')}
                        className="w-full py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white font-bold text-xs sm:text-sm shadow-xs transition cursor-pointer disabled:opacity-50"
                      >
                        {exportingBusy === 'all_persons'
                          ? 'Tüm Kişiler Paketleniyor...'
                          : `Tüm Kişileri Tek Pakette İndir (${sessions.length} Kişi .ZIP)`}
                      </button>
                    </div>
                  )}

                  {/* Single Person Hackathon Deliverable Bundle */}
                  <div className="bg-teal-50/70 border border-teal-200 rounded-2xl p-3.5 space-y-2">
                    <div className="flex items-center gap-2 text-teal-900 font-bold text-sm">
                      <FolderArchive className="w-4 h-4 text-teal-600" />
                      {activeSession.person_label} — Tam Teslim Paketi
                    </div>
                    <p className="text-xs text-teal-800/90 leading-relaxed">
                      Öncesi ve sonrası dokulu GLB, OBJ + MTL + PNG doku dosyaları ve değişiklik JSON listesini tek
                      pakette indirir.
                    </p>
                    <button
                      type="button"
                      disabled={Boolean(exportingBusy)}
                      onClick={() => void handleExportAction('full')}
                      className="w-full py-2.5 px-4 rounded-xl bg-teal-600 hover:bg-teal-700 text-white font-bold text-xs sm:text-sm shadow-xs transition cursor-pointer disabled:opacity-50"
                    >
                      {exportingBusy === 'full'
                        ? 'Paket Hazırlanıyor...'
                        : `${activeSession.person_label} Teslim Paketini İndir (.ZIP)`}
                    </button>
                  </div>

                  {/* 6-View Clinical Pafta Sheet (F17) */}
                  <div className="bg-white border border-slate-200 rounded-2xl p-3.5 space-y-2">
                    <div className="flex items-center gap-2 text-slate-900 font-bold text-sm">
                      <Layers className="w-4 h-4 text-indigo-600" />
                      6 Görünüm Öncesi / Sonrası Pafta (F17)
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        type="button"
                        disabled={Boolean(exportingBusy)}
                        onClick={() => void handleExportAction('pafta_png')}
                        className="inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl text-xs font-bold bg-indigo-50 text-indigo-800 border border-indigo-200 hover:bg-indigo-100 cursor-pointer"
                      >
                        <FileImage className="w-4 h-4" />
                        PNG Pafta İndir
                      </button>
                      <button
                        type="button"
                        disabled={Boolean(exportingBusy)}
                        onClick={() => void handleExportAction('pafta_pdf')}
                        className="inline-flex items-center justify-center gap-1.5 py-2 px-3 rounded-xl text-xs font-bold bg-indigo-600 text-white hover:bg-indigo-700 cursor-pointer"
                      >
                        <FileText className="w-4 h-4" />
                        PDF Pafta İndir
                      </button>
                    </div>
                  </div>

                  {/* Individual Model & JSON Exports (F12) */}
                  <div className="bg-white border border-slate-200 rounded-2xl p-3.5 space-y-1.5">
                    <div className="font-bold text-sm text-slate-900 mb-0.5">Ayrı 3D Model & JSON Çıktıları</div>
                    <p className="text-[11px] text-slate-500 pb-1">
                      3D görüntüleyicilerde (Blender, Three.js, Yarışma Paneli) doğrudan tek dosya olan{' '}
                      <strong>.GLB</strong> formatını açabilirsiniz.
                    </p>
                    <div className="grid grid-cols-1 gap-1.5">
                      <button
                        type="button"
                        onClick={() => void handleExportAction('orig_glb')}
                        className="flex items-center justify-between px-3 py-2 rounded-xl text-xs font-semibold bg-teal-50/50 hover:bg-teal-50 border border-teal-200 text-slate-800 cursor-pointer"
                      >
                        <span>Düzenlenmemiş (Öncesi) Tek Dosya 3D Model</span>
                        <span className="font-mono font-bold text-teal-700">.GLB</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleExportAction('edit_glb')}
                        className="flex items-center justify-between px-3 py-2 rounded-xl text-xs font-semibold bg-teal-50/50 hover:bg-teal-50 border border-teal-200 text-slate-800 cursor-pointer"
                      >
                        <span>Düzenlenmiş (Sonrası) Tek Dosya 3D Model</span>
                        <span className="font-mono font-bold text-teal-700">.GLB</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleExportAction('obj_zip')}
                        className="flex items-center justify-between px-3 py-2 rounded-xl text-xs font-semibold bg-slate-50 hover:bg-slate-100 border border-slate-200 text-slate-800 cursor-pointer"
                      >
                        <span>Alternatif OBJ + MTL + 2B UV Doku Haritası</span>
                        <span className="font-mono text-slate-600">.ZIP</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleExportAction('json')}
                        className="flex items-center justify-between px-3 py-2 rounded-xl text-xs font-semibold bg-slate-50 hover:bg-slate-100 border border-slate-200 text-slate-800 cursor-pointer"
                      >
                        <span className="inline-flex items-center gap-1.5">
                          <FileJson className="w-3.5 h-3.5 text-amber-600" />
                          Uygulanan Değişiklikler Listesi
                        </span>
                        <span className="font-mono text-amber-700">.JSON</span>
                      </button>
                    </div>
                  </div>

                  {/* Live Clinical Angle & Anthropometry Table (F15) */}
                  {clinicalMeasurements && (
                    <div className="bg-white border border-slate-200 rounded-2xl p-3.5">
                      <div className="font-bold text-sm text-slate-900 mb-2">
                        Anatomik Ölçüm Özeti (Öncesi → Sonrası)
                      </div>
                      <div className="divide-y divide-slate-100 text-xs">
                        {Object.values(clinicalMeasurements).map((m) => {
                          const diff = Number((m.after - m.before).toFixed(1))
                          return (
                            <div key={m.label} className="py-1.5 flex items-center justify-between">
                              <span className="text-slate-600">{m.label}</span>
                              <span className="font-mono font-semibold text-slate-900">
                                {m.before}
                                {m.unit} → {m.after}
                                {m.unit}{' '}
                                {Math.abs(diff) > 0.05 && (
                                  <span className="text-teal-600">({diff > 0 ? `+${diff}` : diff})</span>
                                )}
                              </span>
                            </div>
                          )
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </aside>
        </main>
      )}
    </div>
  )
}

export default App
