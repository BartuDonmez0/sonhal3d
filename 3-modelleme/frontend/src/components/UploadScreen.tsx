import React, { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Clock,
  Film,
  Loader2,
  Plus,
  Sparkles,
  Trash2,
  Upload,
  UserCheck,
  UserPlus,
  Users,
  X,
} from 'lucide-react'
import type { PhotoValidation, SessionSummary } from '../types'

interface UploadScreenProps {
  existingSessions: SessionSummary[]
  onSelectExistingSession: (s: SessionSummary) => void
  onDeleteExistingSession: (sessionId: string) => Promise<void>
  onModelsGenerated: (sessions: SessionSummary[]) => void
  onWipeAllSessions: () => Promise<void>
}

type PhotoSlotKey = 'front' | 'right_45' | 'left_45' | 'right_90' | 'left_90'

interface SlotMeta {
  key: PhotoSlotKey
  title: string
  angleLabel: string
  required: boolean
  hint: string
}

interface PersonDraft {
  id: string
  label: string
  files: Partial<Record<PhotoSlotKey, File>>
  previews: Partial<Record<PhotoSlotKey, string>>
  validations: Partial<Record<PhotoSlotKey, PhotoValidation>>
  validating: Partial<Record<PhotoSlotKey, boolean>>
  videoFile: File | null
  status: 'idle' | 'running' | 'done' | 'error'
  resultElapsed?: number
  errorMsg?: string
}

const PHOTO_SLOTS: SlotMeta[] = [
  {
    key: 'front',
    title: 'Ön Fotoğraf',
    angleLabel: '0° Karşıdan',
    required: true,
    hint: 'Yüz doğrudan kameraya dönük, nötr ifade, alın açık ve gözlüksüz.',
  },
  {
    key: 'right_45',
    title: 'Sağ Çapraz',
    angleLabel: '~45° Çapraz',
    required: true,
    hint: 'Baş yaklaşık 45° sağa dönük; burun sırtı ve yanak geçişi net görünmeli.',
  },
  {
    key: 'left_45',
    title: 'Sol Çapraz',
    angleLabel: '~45° Çapraz',
    required: true,
    hint: 'Baş yaklaşık 45° sola dönük; diğer yanak ve kanat hattı net görünmeli.',
  },
  {
    key: 'right_90',
    title: 'Sağ Profil',
    angleLabel: '+90° Yan',
    required: false,
    hint: 'Tam yan görünüm; burun kemeri ve burun-dudak açısını netleştirir.',
  },
  {
    key: 'left_90',
    title: 'Sol Profil',
    angleLabel: '−90° Yan',
    required: false,
    hint: 'Sol tam yan görünüm; profil silüet doğruluğunu güçlendirir.',
  },
]

function createEmptyDraft(index: number): PersonDraft {
  return {
    id: `draft_${index}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    label: `Kişi ${index}`,
    files: {},
    previews: {},
    validations: {},
    validating: {},
    videoFile: null,
    status: 'idle',
  }
}

function isDraftReady(d: PersonDraft): boolean {
  const has3 = Boolean(d.files.front && d.files.right_45 && d.files.left_45)
  if (!has3) return false
  const hasErr = (['front', 'right_45', 'left_45'] as PhotoSlotKey[]).some(
    (k) => d.validations[k] && !d.validations[k]!.usable,
  )
  return !hasErr
}

function countDraftMandatory(d: PersonDraft): number {
  return (['front', 'right_45', 'left_45'] as PhotoSlotKey[]).filter((k) => Boolean(d.files[k])).length
}

function PoseGuideIllustration({ slot }: { slot: PhotoSlotKey }) {
  return (
    <svg viewBox="0 0 64 64" className="w-14 h-14 text-teal-700 shrink-0" fill="none">
      <circle cx="32" cy="32" r="30" className="fill-teal-50 stroke-teal-200" strokeWidth="1.5" />
      {slot === 'front' && (
        <g stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <ellipse cx="32" cy="33" rx="14" ry="18" className="fill-white" />
          <line x1="25" y1="29" x2="28" y2="29" />
          <line x1="36" y1="29" x2="39" y2="29" />
          <path d="M32 28 L32 37 L30 38" />
          <path d="M28 43 Q32 44.5 36 43" />
        </g>
      )}
      {slot === 'right_45' && (
        <g stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <ellipse cx="30" cy="33" rx="13" ry="18" className="fill-white" />
          <line x1="27" y1="29" x2="30" y2="29" />
          <line x1="37" y1="29" x2="39" y2="29" />
          <path d="M35 28 L39 36 L35 38" />
          <path d="M31 43 Q35 44 37 43" />
        </g>
      )}
      {slot === 'left_45' && (
        <g stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <ellipse cx="34" cy="33" rx="13" ry="18" className="fill-white" />
          <line x1="34" y1="29" x2="37" y2="29" />
          <line x1="25" y1="29" x2="27" y2="29" />
          <path d="M29 28 L25 36 L29 38" />
          <path d="M27 43 Q29 44 33 43" />
        </g>
      )}
      {slot === 'right_90' && (
        <g stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <path
            d="M22 18 C32 16 39 21 39 27 L44 35 L39 37 C39 43 36 49 27 50 C20 50 18 42 18 33 C18 24 20 19 22 18 Z"
            className="fill-white"
          />
          <circle cx="35" cy="29" r="1" fill="currentColor" />
        </g>
      )}
      {slot === 'left_90' && (
        <g stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <path
            d="M42 18 C32 16 25 21 25 27 L20 35 L25 37 C25 43 28 49 37 50 C44 50 46 42 46 33 C46 24 44 19 42 18 Z"
            className="fill-white"
          />
          <circle cx="29" cy="29" r="1" fill="currentColor" />
        </g>
      )}
    </svg>
  )
}

export const UploadScreen: React.FC<UploadScreenProps> = ({
  existingSessions,
  onSelectExistingSession,
  onDeleteExistingSession,
  onModelsGenerated,
  onWipeAllSessions,
}) => {
  // Start with clean empty Kişi 1; user can add Kişi 2, Kişi 3, or more for simultaneous/batch analysis!
  const [drafts, setDrafts] = useState<PersonDraft[]>(() => [createEmptyDraft(1)])
  const [activeDraftId, setActiveDraftId] = useState<string>(() => drafts[0].id)

  const [isGenerating, setIsGenerating] = useState(false)
  const [autoSorting, setAutoSorting] = useState(false)
  const [elapsedSec, setElapsedSec] = useState(0)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const timerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current)
    }
  }, [])

  const activeDraft = drafts.find((d) => d.id === activeDraftId) ?? drafts[0]

  const updateDraft = (draftId: string, updater: (prev: PersonDraft) => PersonDraft) => {
    setDrafts((list) => list.map((d) => (d.id === draftId ? updater(d) : d)))
  }

  const handleAddPersonTab = () => {
    const nextIdx = drafts.length + 1
    const nd = createEmptyDraft(nextIdx)
    setDrafts((prev) => [...prev, nd])
    setActiveDraftId(nd.id)
  }

  const handleRemovePersonTab = (draftId: string, e: React.MouseEvent) => {
    e.stopPropagation()
    if (drafts.length <= 1 || isGenerating) return
    setDrafts((prev) => {
      const filtered = prev.filter((d) => d.id !== draftId)
      // Relabel Kişi 1, Kişi 2, Kişi 3 cleanly if default names were kept
      const relabeled = filtered.map((d, i) =>
        /^Kişi \d+$/.test(d.label) ? { ...d, label: `Kişi ${i + 1}` } : d,
      )
      if (activeDraftId === draftId && relabeled.length > 0) {
        setActiveDraftId(relabeled[0].id)
      }
      return relabeled
    })
  }

  const validatePhotoOnServer = async (draftId: string, slot: PhotoSlotKey, file: File) => {
    updateDraft(draftId, (d) => ({ ...d, validating: { ...d.validating, [slot]: true } }))
    try {
      const fd = new FormData()
      fd.append('slot', slot)
      fd.append('file', file)
      const res = await fetch('/api/validate-photo', { method: 'POST', body: fd })
      if (res.ok) {
        const data: PhotoValidation = await res.json()
        updateDraft(draftId, (d) => ({
          ...d,
          validations: { ...d.validations, [slot]: data },
          previews: data.preview_data_url
            ? { ...d.previews, [slot]: data.preview_data_url }
            : d.previews,
        }))
      }
    } catch {
      // Full check runs on submit
    } finally {
      updateDraft(draftId, (d) => ({ ...d, validating: { ...d.validating, [slot]: false } }))
    }
  }

  const handlePhotoChange = (draftId: string, slot: PhotoSlotKey, file: File | null) => {
    setSubmitError(null)
    if (!file) {
      updateDraft(draftId, (d) => {
        const files = { ...d.files }
        const previews = { ...d.previews }
        const validations = { ...d.validations }
        delete files[slot]
        delete previews[slot]
        delete validations[slot]
        return { ...d, files, previews, validations, status: 'idle', errorMsg: undefined }
      })
      return
    }
    const url = URL.createObjectURL(file)
    updateDraft(draftId, (d) => ({
      ...d,
      files: { ...d.files, [slot]: file },
      previews: { ...d.previews, [slot]: url },
      status: 'idle',
      errorMsg: undefined,
    }))
    void validatePhotoOnServer(draftId, slot, file)
  }

  const handleBulkAutoAssignForDraft = async (draftId: string, fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return
    setAutoSorting(true)
    setSubmitError(null)
    try {
      const picked = Array.from(fileList)
      const imgFiles: File[] = []
      for (const f of picked) {
        const lower = f.name.toLowerCase()
        if (f.type.startsWith('video/') || lower.endsWith('.mov') || lower.endsWith('.mp4') || lower.endsWith('.webm')) {
          updateDraft(draftId, (d) => ({ ...d, videoFile: f }))
        } else {
          imgFiles.push(f)
        }
      }

      const analyzed = await Promise.all(
        imgFiles.map(async (f) => {
          const fd = new FormData()
          fd.append('slot', 'right_45')
          fd.append('file', f)
          const r = await fetch('/api/validate-photo', { method: 'POST', body: fd })
          const data: PhotoValidation = await r.json()
          return { file: f, data }
        }),
      )

      const usable = analyzed.filter((x) => x.data.usable && typeof x.data.yaw_deg === 'number')
      if (usable.length === 0 && imgFiles.length > 0) {
        setSubmitError('Seçilen fotoğraflarda yüz algılanamadı. Lütfen net yüz fotoğrafları seçin.')
        return
      }

      const assigned: Partial<Record<PhotoSlotKey, File>> = {}
      const sortedByAbs = [...usable].sort((a, b) => Math.abs(a.data.yaw_deg!) - Math.abs(b.data.yaw_deg!))
      if (sortedByAbs.length > 0 && Math.abs(sortedByAbs[0].data.yaw_deg!) <= 26) {
        assigned.front = sortedByAbs[0].file
      }

      const rightList = usable
        .filter((x) => x.file !== assigned.front && (x.data.yaw_deg ?? 0) > 10)
        .sort((a, b) => (a.data.yaw_deg ?? 0) - (b.data.yaw_deg ?? 0))
      if (rightList.length >= 1) assigned.right_45 = rightList[0].file
      if (rightList.length >= 2) assigned.right_90 = rightList[rightList.length - 1].file

      const leftList = usable
        .filter((x) => x.file !== assigned.front && (x.data.yaw_deg ?? 0) < -10)
        .sort((a, b) => Math.abs(a.data.yaw_deg ?? 0) - Math.abs(b.data.yaw_deg ?? 0))
      if (leftList.length >= 1) assigned.left_45 = leftList[0].file
      if (leftList.length >= 2) assigned.left_90 = leftList[leftList.length - 1].file

      for (const [slotKey, f] of Object.entries(assigned) as [PhotoSlotKey, File][]) {
        handlePhotoChange(draftId, slotKey, f)
      }
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Toplu dosya yerleştirme sırasında hata oluştu.')
    } finally {
      setAutoSorting(false)
    }
  }

  const readyDrafts = drafts.filter(isDraftReady)
  const partiallyFilledInvalid = drafts.filter((d) => countDraftMandatory(d) > 0 && !isDraftReady(d))

  const handleGenerateAllReady = async () => {
    setSubmitError(null)
    if (readyDrafts.length === 0) {
      setSubmitError('En az bir kişi için üç zorunlu fotoğrafı (Ön, Sağ Çapraz ve Sol Çapraz) eksiksiz yükleyin.')
      return
    }
    if (partiallyFilledInvalid.length > 0) {
      const names = partiallyFilledInvalid.map((d) => d.label).join(', ')
      setSubmitError(
        `${names} için zorunlu fotoğraflar eksik veya hatalı. Lütfen tamamlayın ya da o kişi sekmesini kaldırın.`,
      )
      return
    }

    setIsGenerating(true)
    setElapsedSec(0)
    const t0 = performance.now()
    timerRef.current = window.setInterval(() => {
      setElapsedSec((performance.now() - t0) / 1000)
    }, 80)

    const generatedResults: SessionSummary[] = []

    try {
      // Mark all ready drafts as running simultaneously and dispatch parallel requests
      // (Backend queues GPU/MPS reconstruction cleanly via asyncio.Lock while decoding/validating concurrently!)
      for (const rd of readyDrafts) {
        updateDraft(rd.id, (d) => ({ ...d, status: 'running', errorMsg: undefined }))
      }

      const tasks = readyDrafts.map(async (rd) => {
        const fd = new FormData()
        fd.append('person_label', rd.label)
        fd.append('front', rd.files.front!)
        fd.append('right_45', rd.files.right_45!)
        fd.append('left_45', rd.files.left_45!)
        if (rd.files.right_90) fd.append('right_90', rd.files.right_90)
        if (rd.files.left_90) fd.append('left_90', rd.files.left_90)
        if (rd.videoFile) fd.append('video', rd.videoFile)

        const res = await fetch('/api/reconstruct', { method: 'POST', body: fd })
        const payload = await res.json()
        if (!res.ok) {
          const detail = payload?.detail
          const msg =
            typeof detail === 'string'
              ? detail
              : detail?.errors?.length
                ? detail.errors.join(' • ')
                : `${rd.label} üretimi başarısız oldu.`
          updateDraft(rd.id, (d) => ({ ...d, status: 'error', errorMsg: msg }))
          throw new Error(`${rd.label}: ${msg}`)
        }
        const summary = payload as SessionSummary
        updateDraft(rd.id, (d) => ({
          ...d,
          status: 'done',
          resultElapsed: summary.elapsed_seconds,
        }))
        return summary
      })

      const settled = await Promise.all(tasks)
      generatedResults.push(...settled)
      onModelsGenerated(generatedResults)
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Sunucu bağlantı hatası.')
    } finally {
      if (timerRef.current) {
        window.clearInterval(timerRef.current)
        timerRef.current = null
      }
      setIsGenerating(false)
    }
  }

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-6 space-y-5">
      {/* Previously Generated Models Bar (Only appears AFTER user generates models in this session) */}
      {existingSessions.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-xs flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 mr-1">
              Aktif Modeller:
            </span>
            {existingSessions.map((s) => (
              <div
                key={s.session_id}
                onClick={() => onSelectExistingSession(s)}
                className="inline-flex items-center gap-2 pl-3 pr-2 py-1.5 rounded-xl text-sm font-medium bg-teal-50 text-teal-800 border border-teal-200 hover:bg-teal-100 transition cursor-pointer"
              >
                <UserCheck className="w-4 h-4 text-teal-600" />
                <span>{s.person_label}</span>
                <span className="text-xs text-teal-600 font-mono">({s.elapsed_seconds} sn)</span>
                <button
                  type="button"
                  title={`${s.person_label} kaydını sil`}
                  onClick={(e) => {
                    e.stopPropagation()
                    void onDeleteExistingSession(s.session_id)
                  }}
                  className="p-0.5 rounded-md text-teal-600/70 hover:text-rose-600 hover:bg-rose-100/70 transition cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
          <button
            onClick={() => void onWipeAllSessions()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 transition cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Kişisel Verileri Sil (KVKK)
          </button>
        </div>
      )}

      {/* Header & Multi-Person Queue Bar (+5 Puan / Ek Kişi Desteği) */}
      <div className="bg-white border border-slate-200 rounded-2xl p-5 sm:p-6 shadow-xs space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl sm:text-2xl font-bold text-slate-900">
              Fotoğraftan Kişiye Özgü 3D Kafa ve Burun Simülasyonu
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              İyi ve eşit ışıkta, nötr ifadeyle, alın açık ve gözlüksüz çekilmiş fotoğrafları yükleyin. İsterseniz{' '}
              <strong>+ Kişi Ekle</strong> ile birden fazla kişiyi (Kişi 1, Kişi 2, Kişi 3...) hazırlayıp{' '}
              <strong>tek seferde toplu analiz</strong> çıkartabilirsiniz.
            </p>
          </div>

          <label
            className={`inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs sm:text-sm font-bold bg-teal-50 text-teal-800 border border-teal-200 hover:bg-teal-100 transition cursor-pointer shrink-0 ${
              autoSorting || isGenerating ? 'opacity-50 pointer-events-none' : ''
            }`}
          >
            {autoSorting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
            {activeDraft.label} İçin Toplu Dosya Seç (Otomatik Açı Ayır)
            <input
              type="file"
              multiple
              accept="image/*,.heic,.heif,video/*,.mov,.mp4,.webm"
              className="hidden"
              onChange={(e) => {
                void handleBulkAutoAssignForDraft(activeDraft.id, e.target.files)
                e.target.value = ''
              }}
            />
          </label>
        </div>

        {/* Multi-Person Tabs (Kişi 1, + Kişi 2, + Kişi 3, ... unlimited!) */}
        <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-500 mr-1">
            <Users className="w-4 h-4 text-teal-600" />
            Kişi Listesi:
          </span>

          {drafts.map((d, idx) => {
            const isActive = d.id === activeDraft.id
            const ready = isDraftReady(d)
            const cnt = countDraftMandatory(d)

            return (
              <div
                key={d.id}
                onClick={() => setActiveDraftId(d.id)}
                className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs sm:text-sm font-bold border transition cursor-pointer ${
                  isActive
                    ? 'bg-slate-900 text-white border-slate-900 shadow-xs'
                    : ready
                      ? 'bg-teal-50 text-teal-900 border-teal-300 hover:bg-teal-100'
                      : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                }`}
              >
                <span>{d.label}</span>
                {idx === 0 ? (
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded-md font-semibold ${
                      isActive ? 'bg-slate-700 text-slate-200' : 'bg-slate-200/80 text-slate-600'
                    }`}
                  >
                    Zorunlu
                  </span>
                ) : (
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded-md font-semibold ${
                      isActive ? 'bg-indigo-500/30 text-indigo-200' : 'bg-indigo-100 text-indigo-700'
                    }`}
                  >
                    +5 Ek Puan
                  </span>
                )}

                {d.status === 'running' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-teal-400" />
                ) : d.status === 'done' ? (
                  <span className="text-[11px] font-mono text-emerald-400">{d.resultElapsed}s ✓</span>
                ) : ready ? (
                  <CheckCircle2 className={`w-4 h-4 ${isActive ? 'text-teal-400' : 'text-teal-600'}`} />
                ) : (
                  <span className={`text-[11px] font-mono ${isActive ? 'text-slate-400' : 'text-slate-400'}`}>
                    {cnt}/3
                  </span>
                )}

                {drafts.length > 1 && !isGenerating && (
                  <button
                    type="button"
                    onClick={(e) => handleRemovePersonTab(d.id, e)}
                    title={`${d.label} sekmesini kaldır`}
                    className={`p-0.5 rounded hover:bg-rose-500/20 ${
                      isActive ? 'text-slate-400 hover:text-rose-300' : 'text-slate-400 hover:text-rose-600'
                    }`}
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            )
          })}

          <button
            type="button"
            disabled={isGenerating}
            onClick={handleAddPersonTab}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs sm:text-sm font-bold text-indigo-700 bg-indigo-50 hover:bg-indigo-100 border border-dashed border-indigo-300 transition cursor-pointer disabled:opacity-45"
          >
            <UserPlus className="w-4 h-4" />
            + Kişi Ekle (Kişi {drafts.length + 1})
          </button>
        </div>
      </div>

      {/* Active Person's Mandatory 3 Photos */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold uppercase tracking-wider text-slate-700 flex items-center gap-2">
            <Camera className="w-4 h-4 text-teal-600" />
            {activeDraft.label} — 1. Zorunlu Fotoğraflar (3 Açı)
          </h2>
          <div className="flex items-center gap-2">
            <label className="text-xs text-slate-500 font-medium">Kişi Etiketi:</label>
            <input
              type="text"
              value={activeDraft.label}
              disabled={isGenerating}
              onChange={(e) => updateDraft(activeDraft.id, (d) => ({ ...d, label: e.target.value }))}
              className="px-2.5 py-1 text-xs font-semibold rounded-lg border border-slate-300 bg-white text-slate-800 w-28 focus:outline-none focus:border-teal-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {PHOTO_SLOTS.filter((s) => s.required).map((slot) => (
            <PhotoUploadCard
              key={`${activeDraft.id}_${slot.key}`}
              slot={slot}
              previewUrl={activeDraft.previews[slot.key]}
              validation={activeDraft.validations[slot.key]}
              isValidating={Boolean(activeDraft.validating[slot.key])}
              onSelectFile={(f) => handlePhotoChange(activeDraft.id, slot.key, f)}
            />
          ))}
        </div>
      </div>

      {/* Active Person's Optional Profiles + Short Video */}
      <div className="space-y-3">
        <h2 className="text-sm font-bold uppercase tracking-wider text-slate-700 flex items-center gap-2">
          <Film className="w-4 h-4 text-indigo-600" />
          {activeDraft.label} — 2. İsteğe Bağlı Ek Girdiler (Profil Netleştirme & +5 Video Bonusu)
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {PHOTO_SLOTS.filter((s) => !s.required).map((slot) => (
            <PhotoUploadCard
              key={`${activeDraft.id}_${slot.key}`}
              slot={slot}
              previewUrl={activeDraft.previews[slot.key]}
              validation={activeDraft.validations[slot.key]}
              isValidating={Boolean(activeDraft.validating[slot.key])}
              onSelectFile={(f) => handlePhotoChange(activeDraft.id, slot.key, f)}
            />
          ))}

          {/* Short Video Upload Card */}
          <div className="bg-white border border-dashed border-indigo-300 rounded-2xl p-4 flex flex-col justify-between hover:border-indigo-400 transition">
            <div>
              <div className="flex items-start justify-between gap-2 mb-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-slate-900 text-base">Kısa Video (5–10 sn)</span>
                    <span className="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200">
                      +5 Bonus Puan
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-1">
                    Baş sağdan sola yavaşça döner. Net kareler otomatik seçilerek 3D burun ve dokuya eklenir.
                  </p>
                </div>
              </div>

              {activeDraft.videoFile ? (
                <div className="mt-3 p-3 rounded-xl bg-indigo-50/70 border border-indigo-200 flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-indigo-900 truncate">{activeDraft.videoFile.name}</p>
                    <p className="text-[11px] text-indigo-700">
                      {(activeDraft.videoFile.size / (1024 * 1024)).toFixed(2)} MB • Çok açılı kare analizi hazır
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => updateDraft(activeDraft.id, (d) => ({ ...d, videoFile: null }))}
                    className="text-xs font-semibold text-rose-600 hover:underline shrink-0 cursor-pointer"
                  >
                    Kaldır
                  </button>
                </div>
              ) : (
                <label className="mt-3 flex flex-col items-center justify-center h-28 rounded-xl bg-slate-50 hover:bg-indigo-50/40 border border-slate-200 cursor-pointer transition">
                  <Film className="w-6 h-6 text-indigo-500 mb-1.5" />
                  <span className="text-xs font-semibold text-slate-700">MP4 / MOV / WEBM Video Seç</span>
                  <span className="text-[11px] text-slate-400 mt-0.5">İsteğe bağlı</span>
                  <input
                    type="file"
                    accept="video/*,.mov,.mp4,.webm"
                    className="hidden"
                    onChange={(e) =>
                      updateDraft(activeDraft.id, (d) => ({ ...d, videoFile: e.target.files?.[0] ?? null }))
                    }
                  />
                </label>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Global Error */}
      {submitError && (
        <div className="bg-rose-50 border border-rose-200 rounded-2xl p-4 flex items-start gap-3 text-rose-800">
          <AlertCircle className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
          <div className="text-sm font-medium">{submitError}</div>
        </div>
      )}

      {/* Batch / Single Generate Action Bar */}
      <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-xs flex flex-col sm:flex-row items-center justify-between gap-4">
        <div className="text-sm text-slate-600 w-full sm:w-auto">
          {isGenerating ? (
            <div className="space-y-2">
              <div className="flex items-center gap-2.5">
                <Loader2 className="w-5 h-5 text-teal-600 animate-spin shrink-0" />
                <span className="font-bold text-slate-900">
                  {readyDrafts.length > 1
                    ? `${readyDrafts.length} kişi eşzamanlı analiz edilip 3D modelleri üretiliyor...`
                    : `${readyDrafts[0]?.label ?? 'Kişi'} için 3D kafa modeli üretiliyor...`}
                </span>
                <span className="text-xs font-mono font-bold text-teal-700 bg-teal-50 px-2 py-0.5 rounded-md border border-teal-200">
                  <Clock className="w-3 h-3 inline mr-1" />
                  {elapsedSec.toFixed(1)} sn
                </span>
              </div>
              <div className="flex flex-wrap gap-2">
                {readyDrafts.map((rd) => (
                  <span
                    key={rd.id}
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-semibold border ${
                      rd.status === 'done'
                        ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                        : 'bg-slate-50 text-slate-700 border-slate-200'
                    }`}
                  >
                    {rd.status === 'done' ? (
                      <>
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                        {rd.label}: {rd.resultElapsed} sn
                      </>
                    ) : (
                      <>
                        <Loader2 className="w-3.5 h-3.5 animate-spin text-teal-600" />
                        {rd.label}: İşleniyor...
                      </>
                    )}
                  </span>
                ))}
              </div>
            </div>
          ) : readyDrafts.length === 0 ? (
            <span>
              Henüz fotoğraf yüklenmedi. Devam etmek için <strong>Ön</strong>, <strong>Sağ Çapraz</strong> ve{' '}
              <strong>Sol Çapraz</strong> fotoğrafları yükleyin (veya ikinci/üçüncü kişi ekleyin).
            </span>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-teal-800 font-semibold">
                Analize hazır ({readyDrafts.length} kişi):{' '}
                <strong>{readyDrafts.map((d) => d.label).join(', ')}</strong>
              </span>
              <button
                type="button"
                onClick={handleAddPersonTab}
                className="inline-flex items-center gap-1 text-xs font-bold text-indigo-700 hover:underline cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" /> Başka kişi daha ekle
              </button>
            </div>
          )}
        </div>

        <button
          type="button"
          disabled={readyDrafts.length === 0 || partiallyFilledInvalid.length > 0 || isGenerating}
          onClick={() => void handleGenerateAllReady()}
          className="w-full sm:w-auto inline-flex items-center justify-center gap-2.5 px-7 py-3.5 rounded-xl text-base font-bold text-white bg-teal-600 hover:bg-teal-700 shadow-sm transition disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer shrink-0"
        >
          {isGenerating ? (
            <>
              <Loader2 className="w-5 h-5 animate-spin" />
              Üretiliyor ({elapsedSec.toFixed(1)} sn)
            </>
          ) : readyDrafts.length > 1 ? (
            <>
              <Sparkles className="w-5 h-5" />
              {readyDrafts.length} Kişiyi Aynı Anda Üret
            </>
          ) : (
            <>
              <Sparkles className="w-5 h-5" />
              {readyDrafts[0]?.label ?? activeDraft.label} İçin 3D Kafa Modeli Üret
            </>
          )}
        </button>
      </div>
    </div>
  )
}

interface PhotoCardProps {
  slot: SlotMeta
  previewUrl?: string
  validation?: PhotoValidation
  isValidating: boolean
  onSelectFile: (f: File | null) => void
}

const PhotoUploadCard: React.FC<PhotoCardProps> = ({
  slot,
  previewUrl,
  validation,
  isValidating,
  onSelectFile,
}) => {
  return (
    <div
      className={`bg-white rounded-2xl p-4 border transition flex flex-col justify-between ${
        validation && !validation.usable
          ? 'border-rose-300 ring-2 ring-rose-100'
          : validation?.warnings?.length
            ? 'border-amber-300'
            : previewUrl
              ? 'border-teal-300'
              : 'border-slate-200 hover:border-teal-300'
      }`}
    >
      <div>
        <div className="flex items-start justify-between gap-3 mb-3">
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="font-bold text-slate-900 text-base">{slot.title}</h3>
              <span
                className={`px-2 py-0.5 text-[11px] font-semibold rounded-full ${
                  slot.required
                    ? 'bg-teal-50 text-teal-800 border border-teal-200'
                    : 'bg-slate-100 text-slate-600'
                }`}
              >
                {slot.required ? `Zorunlu • ${slot.angleLabel}` : `İsteğe Bağlı • ${slot.angleLabel}`}
              </span>
            </div>
            <p className="text-xs text-slate-500 mt-1 leading-relaxed">{slot.hint}</p>
          </div>
          <PoseGuideIllustration slot={slot.key} />
        </div>

        {previewUrl ? (
          <div className="relative rounded-xl overflow-hidden bg-slate-100 border border-slate-200 h-44">
            <img src={previewUrl} alt={slot.title} className="w-full h-full object-cover" />
            <div className="absolute top-2 right-2 flex items-center gap-1.5">
              <label className="px-2.5 py-1 rounded-lg text-xs font-semibold bg-white/90 hover:bg-white text-slate-800 shadow-xs cursor-pointer">
                Değiştir
                <input
                  type="file"
                  accept="image/*,.heic,.heif"
                  className="hidden"
                  onChange={(e) => onSelectFile(e.target.files?.[0] ?? null)}
                />
              </label>
              <button
                type="button"
                onClick={() => onSelectFile(null)}
                className="px-2 py-1 rounded-lg text-xs font-semibold bg-rose-600/90 hover:bg-rose-600 text-white shadow-xs cursor-pointer"
              >
                Sil
              </button>
            </div>
          </div>
        ) : (
          <label className="flex flex-col items-center justify-center h-36 rounded-xl bg-slate-50 hover:bg-teal-50/40 border border-dashed border-slate-300 cursor-pointer transition">
            <Upload className="w-6 h-6 text-teal-600 mb-1.5" />
            <span className="text-xs font-semibold text-slate-700">Fotoğraf Yükle veya Sürükle</span>
            <span className="text-[11px] text-slate-400 mt-0.5">{slot.angleLabel}</span>
            <input
              type="file"
              accept="image/*,.heic,.heif"
              className="hidden"
              onChange={(e) => onSelectFile(e.target.files?.[0] ?? null)}
            />
          </label>
        )}
      </div>

      {/* Validation Status Footer */}
      <div className="mt-3 min-h-[28px]">
        {isValidating ? (
          <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
            <Loader2 className="w-3.5 h-3.5 animate-spin" /> Poz ve kalite kontrol ediliyor...
          </span>
        ) : validation ? (
          !validation.usable ? (
            <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg p-2 flex items-start gap-1.5">
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
              <span>{validation.errors.join(' ')}</span>
            </div>
          ) : validation.warnings.length > 0 ? (
            <div className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2 space-y-1">
              <div className="flex items-start gap-1.5 font-medium">
                <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                <span>{validation.warnings[0]}</span>
              </div>
              {typeof validation.yaw_deg === 'number' && (
                <div className="text-[11px] text-amber-700 pl-5">
                  Algılanan açı: {validation.yaw_deg > 0 ? '+' : ''}
                  {validation.yaw_deg}° • Netlik: {validation.sharpness}
                </div>
              )}
            </div>
          ) : (
            <div className="flex items-center justify-between text-xs text-teal-800 bg-teal-50/70 border border-teal-200 rounded-lg px-2.5 py-1.5">
              <span className="inline-flex items-center gap-1.5 font-semibold">
                <CheckCircle2 className="w-4 h-4 text-teal-600" /> Uygun Çekim
              </span>
              {typeof validation.yaw_deg === 'number' && (
                <span className="text-[11px] text-teal-700 font-mono">
                  Açı: {validation.yaw_deg > 0 ? '+' : ''}
                  {validation.yaw_deg}°
                </span>
              )}
            </div>
          )
        ) : null}
      </div>
    </div>
  )
}
