"use client";

import {
  AlignCenter,
  AlignLeft,
  AlignRight,
  ArrowLeft,
  ArrowRight,
  Bold,
  BriefcaseBusiness,
  Check,
  CheckCircle2,
  ChevronRight,
  Circle,
  Clock3,
  Download,
  FileText,
  FolderOpen,
  Image as ImageIcon,
  Italic,
  List,
  ListOrdered,
  Loader2,
  MessageSquare,
  MonitorPlay,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Send,
  Trash2,
  Underline,
  UploadCloud,
  Video,
  X
} from "lucide-react";
import { FormEvent, useEffect, useMemo, useRef, useState } from "react";

type Screen = "dashboard" | "create" | "review" | "document" | "success";
type CandidateStatus = "suggested" | "approved" | "approved_with_changes" | "removed";

type DecisionTrace = {
  rationale?: string | null;
  evidence?: string[] | null;
  visual_goal?: string | null;
  visual_evidence?: string | null;
  confidence_label?: string | null;
};

type Candidate = {
  id: string;
  section_id?: string | null;
  feedback?: string | null;
  event_index?: number | null;
  step_index?: number | null;
  timestamp: number;
  confidence: number | null;
  reason: string | null;
  heading: string;
  body: string;
  transcript_excerpt: string | null;
  screenshot_url: string | null;
  status: CandidateStatus;
  source: "ai" | "manual";
  decision_trace?: DecisionTrace | null;
};

type TranscriptEvidence = {
  segment_index: number;
  start: number;
  end: number;
  text: string;
  speaker: string | null;
};

type SessionAttempt = {
  action: string;
  status: string;
  result: string | null;
  evidence: TranscriptEvidence[];
};

type SessionEvent = {
  heading: string;
  event_type: string;
  what_happened: string;
  start_segment_index: number;
  end_segment_index: number;
  start_timestamp: number;
  end_timestamp: number;
  technical_details: string[];
  commands: string[];
  configuration_changes: string[];
  errors: string[];
  issue: string | null;
  attempts: SessionAttempt[];
  outcome: string | null;
  lessons_learned: string[];
  future_guidance: string[];
  unresolved_items: string[];
  transcript_evidence: TranscriptEvidence[];
};

type DraftScreenshot = {
  candidate_id?: string | null;
  timestamp: number;
  heading?: string | null;
  caption?: string | null;
  screenshot_url: string | null;
};

type DraftEvent = SessionEvent & {
  number: number;
  title?: string;
  narrative?: string;
  body?: string;
  timestamp: number;
  screenshot_url?: string | null;
  screenshot_urls?: string[];
  screenshots?: DraftScreenshot[];
};

type DraftSection = {
  section_id: string;
  heading: string;
  content: string;
  marker_ids: string[];
  screenshot_url?: string | null;
  screenshot_urls?: string[];
  screenshots?: DraftScreenshot[];
};

type Draft = {
  schema_version?: string;
  title: string;
  summary: string;
  overview?: string | null;
  workflow_phases?: string[];
  documentation_mode?: string;
  sections?: DraftSection[];
  session_events?: DraftEvent[];
  steps?: Array<{
    number: number;
    heading: string;
    body: string;
    timestamp: number;
    screenshot_url?: string | null;
    screenshot_urls?: string[];
    screenshots?: DraftScreenshot[];
  }>;
  supplemental_screenshots?: DraftScreenshot[];
  complete_transcript?: Array<{
    start_timestamp: number;
    end_timestamp: number;
    speaker: string | null;
    text: string;
  }>;
  transcript_segment_count?: number;
};

type PlanTranscript = {
  segment_index: number;
  start: number;
  end: number;
  text: string;
  speaker: string | null;
};

type DocumentPlan = {
  title: string;
  summary: string;
  intent: {
    purpose: string;
    audience: string;
    document_type: string;
    additional_instructions: string | null;
  };
  sections: Array<{
    section_id: string;
    title: string;
    objective: string;
    key_points: string[];
    source_segment_indices: number[];
  }>;
  screenshot_markers: Array<{
    marker_id: string;
    section_id: string;
    timestamp: number;
    window_start: number;
    window_end: number;
    rationale: string;
    nearby_transcript: PlanTranscript[];
    content_brief: string;
  }>;
  safe_reasoning_summary: string | null;
};

type RevisionHistoryItem = {
  id: string;
  kind: "ai_draft" | "human_edit" | "ai_revision";
  created_at: string;
  summary: string;
  instruction: string | null;
  document: Draft;
};

type Project = {
  id: string;
  name: string;
  purpose: string;
  audience: string | null;
  additional_instructions: string | null;
  created_at: string;
  updated_at: string;
  status: string;
  template: string;
  video_filename: string;
  transcript_filename: string;
  video_url: string | null;
  title: string | null;
  summary: string | null;
  session_events: SessionEvent[];
  document_plan: DocumentPlan | null;
  revision_history: RevisionHistoryItem[];
  draft: Draft | null;
  docx_ready: boolean;
  pdf_ready: boolean;
  error: string | null;
  candidates: Candidate[];
};

type JobMeta = {
  projectId: string;
  name: string;
  purpose: string;
  audience: string;
  additionalInstructions: string;
  createdAt: string;
  updatedAt: string;
};

const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "/api/backend").replace(/\/+$/, "");
const JOBS_STORAGE_KEY = "edh.jobs.v2";
const busyStatuses = new Set(["queued", "planning", "analyzing", "extracting", "drafting", "exporting"]);

export default function Home() {
  const [screen, setScreen] = useState<Screen>("dashboard");
  const [jobs, setJobs] = useState<JobMeta[]>([]);
  const [projectsById, setProjectsById] = useState<Record<string, Project>>({});
  const [project, setProject] = useState<Project | null>(null);
  const [jobMeta, setJobMeta] = useState<JobMeta | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);
  const [localDraft, setLocalDraft] = useState<Draft | null>(null);
  const [documentDirty, setDocumentDirty] = useState(false);
  const [isWorking, setWorking] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const isBusy = Boolean(project && busyStatuses.has(project.status));

  useEffect(() => {
    const localDates = readStoredJobs();
    setWorking(true);
    void api<Project[]>("/projects")
      .then((loaded) => {
        const byId = Object.fromEntries(loaded.map((item) => [item.id, item]));
        const metas = loaded.map((item) =>
          projectMeta(item, localDates.find((meta) => meta.projectId === item.id))
        );
        setProjectsById(byId);
        setJobs(metas);
        writeStoredJobs(metas);
      })
      .catch((error) => setMessage(errorMessage(error, "Could not load documentation jobs.")))
      .finally(() => setWorking(false));
  }, []);

  useEffect(() => {
    if (!project || !busyStatuses.has(project.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const next = await fetchProject(project.id);
        acceptProject(next);
      } catch (error) {
        setMessage(errorMessage(error, "Could not refresh this job."));
      }
    }, 1800);
    return () => window.clearInterval(timer);
  }, [project?.id, project?.status]);

  function acceptProject(next: Project) {
    setProject(next);
    setProjectsById((current) => ({ ...current, [next.id]: next }));
    if (!selectedCandidateId && next.candidates.length) {
      const first = next.candidates.find((candidate) => candidate.status !== "removed") ?? next.candidates[0];
      setSelectedCandidateId(first.id);
    }
    if (next.draft && !documentDirty) setLocalDraft(cloneDraft(next.draft));
    setJobs((current) => {
      const existing = current.find((item) => item.projectId === next.id);
      const meta = projectMeta(next, existing);
      const updated = [meta, ...current.filter((item) => item.projectId !== next.id)];
      writeStoredJobs(updated);
      return updated;
    });
  }

  function rememberJob(meta: JobMeta) {
    setJobs((current) => {
      const next = [meta, ...current.filter((item) => item.projectId !== meta.projectId)];
      writeStoredJobs(next);
      return next;
    });
  }

  async function openJob(meta: JobMeta) {
    setWorking(true);
    setMessage(null);
    try {
      const loaded = await fetchProject(meta.projectId);
      setJobMeta(meta);
      setSelectedCandidateId(
        (loaded.candidates.find((candidate) => candidate.status !== "removed") ?? loaded.candidates[0])?.id ?? null
      );
      setDocumentDirty(false);
      setLocalDraft(loaded.draft ? cloneDraft(loaded.draft) : null);
      acceptProject(loaded);
      setScreen(loaded.draft ? "document" : "review");
    } catch (error) {
      setMessage(errorMessage(error, "This job is no longer available on the server."));
    } finally {
      setWorking(false);
    }
  }

  function returnToDashboard() {
    setScreen("dashboard");
    setProject(null);
    setJobMeta(null);
    setSelectedCandidateId(null);
    setLocalDraft(null);
    setDocumentDirty(false);
    setMessage(null);
  }

  async function createJob(input: {
    name: string;
    purpose: string;
    audience: string;
    additionalInstructions: string;
    video: File;
    transcript: File;
  }) {
    setWorking(true);
    setMessage(null);
    try {
      const form = new FormData();
      form.append("video", input.video);
      form.append("transcript", input.transcript);
      // The free-text purpose is the primary organizing instruction. The model
      // chooses an appropriate section structure instead of forcing every job
      // into a procedure template.
      form.append("template", "purpose_led");
      form.append("name", input.name.trim());
      form.append("purpose", input.purpose.trim());
      form.append("audience", input.audience.trim());
      form.append("additional_instructions", input.additionalInstructions.trim());
      const created = await api<Project>("/projects", { method: "POST", body: form });
      const now = new Date().toISOString();
      const meta: JobMeta = {
        projectId: created.id,
        name: input.name.trim(),
        purpose: input.purpose.trim(),
        audience: input.audience.trim(),
        additionalInstructions: input.additionalInstructions.trim(),
        createdAt: now,
        updatedAt: now
      };
      rememberJob(meta);
      setJobMeta(meta);
      setProject(created);
      setProjectsById((current) => ({ ...current, [created.id]: created }));
      const analyzing = await api<Project>(`/projects/${created.id}/analyze`, { method: "POST" });
      acceptProject(analyzing);
      setScreen("review");
    } catch (error) {
      setMessage(errorMessage(error, "Could not create the documentation job."));
    } finally {
      setWorking(false);
    }
  }

  async function patchCandidates(candidates: Candidate[]) {
    if (!project) throw new Error("No project is open.");
    const updated = await api<Project>(`/projects/${project.id}/candidates`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        candidates: candidates.map((candidate) => ({
          id: candidate.id || null,
          timestamp: candidate.timestamp,
          heading: candidate.heading,
          body: candidate.body,
          status: candidate.status,
          section_id: candidate.section_id ?? null,
          feedback: candidate.feedback ?? ""
        }))
      })
    });
    acceptProject(updated);
    return updated;
  }

  async function savePlan(candidates: Candidate[], preferredTimestamp?: number) {
    if (!project || isBusy || isWorking) return;
    setWorking(true);
    setMessage(null);
    try {
      const updated = await patchCandidates(candidates);
      if (typeof preferredTimestamp === "number") {
        const selected = [...updated.candidates]
          .reverse()
          .find((candidate) => Math.abs(candidate.timestamp - preferredTimestamp) < 0.05);
        if (selected) setSelectedCandidateId(selected.id);
      }
    } catch (error) {
      setMessage(errorMessage(error, "Could not save the screenshot plan."));
    } finally {
      setWorking(false);
    }
  }

  async function retryPlanning() {
    if (!project || isBusy || isWorking) return;
    setWorking(true);
    setMessage(null);
    try {
      setSelectedCandidateId(null);
      const queued = await api<Project>(`/projects/${project.id}/analyze`, { method: "POST" });
      acceptProject(queued);
    } catch (error) {
      setMessage(errorMessage(error, "Could not restart AI marker planning."));
    } finally {
      setWorking(false);
    }
  }

  async function approvePlanAndBuild() {
    if (!project || isBusy || isWorking) return;
    const remaining = project.candidates.filter(
      (candidate) => candidate.status === "suggested"
    ).length;
    if (remaining) {
      setMessage(
        `Review the remaining ${remaining} screenshot marker${remaining === 1 ? "" : "s"} before continuing.`
      );
      return;
    }
    setWorking(true);
    setMessage(null);
    try {
      const reviewed = await patchCandidates(project.candidates);
      const drafted = await api<Project>(`/projects/${reviewed.id}/draft`, { method: "POST" });
      acceptProject(drafted);
      setLocalDraft(drafted.draft ? cloneDraft(drafted.draft) : null);
      setDocumentDirty(false);
      setScreen("document");
    } catch (error) {
      setMessage(errorMessage(error, "Could not build the document."));
    } finally {
      setWorking(false);
    }
  }

  async function exportDocument() {
    if (!project || documentDirty || isBusy || isWorking) return;
    setWorking(true);
    setMessage(null);
    try {
      const exported = await api<Project>(`/projects/${project.id}/export`, { method: "POST" });
      acceptProject(exported);
      if (exported.docx_ready || exported.pdf_ready) setScreen("success");
    } catch (error) {
      setMessage(errorMessage(error, "Could not export the document."));
    } finally {
      setWorking(false);
    }
  }

  async function saveDocumentDraft(draft: Draft) {
    if (!project || isWorking || !draft.sections) return;
    setWorking(true);
    setMessage(null);
    try {
      const updated = await api<Project>(`/projects/${project.id}/draft`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: draft.title,
          summary: draft.summary,
          sections: draft.sections.map((section) => ({
            section_id: section.section_id,
            heading: section.heading,
            content: section.content,
            marker_ids: section.marker_ids
          }))
        })
      });
      acceptProject(updated);
      setLocalDraft(updated.draft ? cloneDraft(updated.draft) : null);
      setDocumentDirty(false);
    } catch (error) {
      setMessage(errorMessage(error, "Could not save document changes."));
    } finally {
      setWorking(false);
    }
  }

  async function reviseDocument(instruction: string) {
    if (!project || isWorking || !instruction.trim()) return;
    setWorking(true);
    setMessage(null);
    try {
      const updated = await api<Project>(`/projects/${project.id}/draft/revise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ instruction: instruction.trim() })
      });
      acceptProject(updated);
      setLocalDraft(updated.draft ? cloneDraft(updated.draft) : null);
      setDocumentDirty(false);
    } catch (error) {
      setMessage(errorMessage(error, "The revision could not be completed."));
    } finally {
      setWorking(false);
    }
  }

  function updateLocalDraft(next: Draft) {
    setLocalDraft(next);
    setDocumentDirty(true);
  }

  const shared = { message, isWorking };

  if (screen === "dashboard") {
    return (
      <DashboardScreen
        {...shared}
        jobs={jobs}
        projectsById={projectsById}
        onCreate={() => { setMessage(null); setScreen("create"); }}
        onOpen={openJob}
      />
    );
  }

  if (screen === "create") {
    return (
      <CreateJobScreen
        {...shared}
        onBack={returnToDashboard}
        onCreate={createJob}
      />
    );
  }

  if (!project || !jobMeta) return null;

  if (screen === "review") {
    return (
      <ReviewPlanScreen
        {...shared}
        project={project}
        meta={jobMeta}
        selectedCandidateId={selectedCandidateId}
        isBusy={isBusy}
        onSelect={setSelectedCandidateId}
        onProjectChange={acceptProject}
        onSavePlan={savePlan}
        onRetryPlanning={retryPlanning}
        onApprovePlan={approvePlanAndBuild}
        onBack={returnToDashboard}
      />
    );
  }

  if (screen === "document") {
    return (
      <DocumentWorkspace
        {...shared}
        project={project}
        meta={jobMeta}
        draft={localDraft ?? project.draft}
        isDirty={documentDirty}
        isBusy={isBusy}
        onDraftChange={updateLocalDraft}
        onRevert={() => {
          setLocalDraft(project.draft ? cloneDraft(project.draft) : null);
          setDocumentDirty(false);
        }}
        onSave={saveDocumentDraft}
        onRevise={reviseDocument}
        onBackToReview={() => setScreen("review")}
        onDashboard={returnToDashboard}
        onExport={exportDocument}
      />
    );
  }

  return (
    <ExportSuccessScreen
      project={project}
      meta={jobMeta}
      onDocument={() => setScreen("document")}
      onDashboard={returnToDashboard}
    />
  );
}

function AppHeader({ compact = false }: { compact?: boolean }) {
  return (
    <header className={`app-header${compact ? " app-header-compact" : ""}`}>
      <div className="brand-mark"><FileText size={20} /></div>
      <div className="brand-copy">
        <strong>Session Docs</strong>
        {!compact ? <span>Turn recorded work into repeatable knowledge</span> : null}
      </div>
    </header>
  );
}

function DashboardScreen({
  jobs,
  projectsById,
  isWorking,
  message,
  onCreate,
  onOpen
}: {
  jobs: JobMeta[];
  projectsById: Record<string, Project>;
  isWorking: boolean;
  message: string | null;
  onCreate: () => void;
  onOpen: (meta: JobMeta) => void;
}) {
  const completed = jobs.filter((job) => projectsById[job.projectId]?.status === "complete").length;
  const reviewing = jobs.filter((job) => ["plan_review", "needs_review"].includes(projectsById[job.projectId]?.status ?? "")).length;
  return (
    <main className="dashboard-shell">
      <div className="dashboard-header-wrap">
        <AppHeader />
        <button className="primary-button" onClick={onCreate}>
          <Plus size={17} /> New documentation job
        </button>
      </div>

      <section className="dashboard-hero">
        <div>
          <p className="eyebrow">Documentation workspace</p>
          <h1>Capture the session.<br />Keep the hard-won context.</h1>
          <p>
            Review the important visual moments, preserve what happened in order,
            then publish a document your team can use next time.
          </p>
        </div>
        <div className="dashboard-stats" aria-label="Job summary">
          <div><strong>{jobs.length}</strong><span>Total jobs</span></div>
          <div><strong>{reviewing}</strong><span>Ready to review</span></div>
          <div><strong>{completed}</strong><span>Exported</span></div>
        </div>
      </section>

      {message ? <InlineMessage message={message} tone="error" /> : null}

      <section className="jobs-section">
        <div className="section-title-row">
          <div>
            <h2>Your jobs</h2>
            <p>Server-backed documentation workspaces, from source upload through export.</p>
          </div>
          <span className="local-data-badge">Server-backed</span>
        </div>

        {jobs.length ? (
          <div className="job-grid">
            {jobs.map((job) => {
              const loaded = projectsById[job.projectId];
              return (
                <article className="job-card" key={job.projectId}>
                  <div className="job-card-top">
                    <div className="job-icon"><BriefcaseBusiness size={20} /></div>
                    <StatusPill status={loaded?.status ?? "unavailable"} />
                  </div>
                  <h3>{job.name}</h3>
                  <p>{job.purpose}</p>
                  <div className="job-meta-row">
                    <span><Video size={14} /> {loaded?.video_filename ?? "Server data unavailable"}</span>
                      <span><Clock3 size={14} /> {job.createdAt ? formatDate(job.createdAt) : "Server job"}</span>
                  </div>
                  <div className="job-card-footer">
                    <span>
                      {loaded
                        ? `${loaded.document_plan?.sections.length ?? loaded.session_events?.length ?? 0} sections - ${includedCandidates(loaded)} images`
                        : "Loading server project"}
                    </span>
                    <button
                      className="text-button"
                      disabled={!loaded || isWorking}
                      onClick={() => onOpen(job)}
                    >
                      Open <ChevronRight size={15} />
                    </button>
                  </div>
                </article>
              );
            })}
            <button className="new-job-card" onClick={onCreate}>
              <span><Plus size={22} /></span>
              <strong>Create another job</strong>
              <small>Upload a recording and timestamped transcript</small>
            </button>
          </div>
        ) : (
          <div className="dashboard-empty">
            <div><FolderOpen size={30} /></div>
            <h3>No documentation jobs yet</h3>
            <p>Your first recording will move through review, editing, and export.</p>
            <button className="primary-button" onClick={onCreate}>
              <Plus size={17} /> Create your first job
            </button>
          </div>
        )}
      </section>
    </main>
  );
}

function CreateJobScreen({
  onBack,
  onCreate,
  isWorking,
  message
}: {
  onBack: () => void;
  onCreate: (input: { name: string; purpose: string; audience: string; additionalInstructions: string; video: File; transcript: File }) => void;
  isWorking: boolean;
  message: string | null;
}) {
  const [name, setName] = useState("");
  const [purpose, setPurpose] = useState("");
  const [audience, setAudience] = useState("");
  const [additionalInstructions, setAdditionalInstructions] = useState("");
  const [video, setVideo] = useState<File | null>(null);
  const [transcript, setTranscript] = useState<File | null>(null);
  const canSubmit = Boolean(name.trim() && purpose.trim() && video && transcript && !isWorking);

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!video || !transcript || !canSubmit) return;
    onCreate({ name, purpose, audience, additionalInstructions, video, transcript });
  }

  return (
    <main className="flow-shell create-shell">
      <FlowTopbar current={0} onExit={onBack} />
      <section className="create-layout">
        <div className="create-intro">
          <button className="back-link" onClick={onBack}><ArrowLeft size={16} /> All jobs</button>
          <p className="eyebrow">New documentation job</p>
          <h1>What should this session help someone do later?</h1>
          <p>
            Give the job enough context to make review easy. The recording and transcript
            become the source material for the final document.
          </p>
          <ol className="expectation-list">
            <li><span>1</span><div><strong>Analyze the full session</strong><small>Actions, issues, outcomes, and guidance stay in order.</small></div></li>
            <li><span>2</span><div><strong>Review visual markers</strong><small>You decide which screenshots belong in the document.</small></div></li>
            <li><span>3</span><div><strong>Edit and export</strong><small>Review the document before producing DOCX and PDF.</small></div></li>
          </ol>
        </div>

        <form className="create-card" onSubmit={submit}>
          <div className="form-heading">
            <h2>Job details</h2>
            <p>Fields marked required must be completed.</p>
          </div>
          {message ? <InlineMessage message={message} tone="error" /> : null}
          <label>
            <span>Job name <b>Required</b></span>
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              placeholder="e.g. Configure the finance reporting agent"
              disabled={isWorking}
              maxLength={100}
            />
          </label>
          <label>
            <span>Purpose and future use <b>Required</b></span>
            <textarea
              value={purpose}
              onChange={(event) => setPurpose(event.target.value)}
              placeholder="What happened in this session, and what should the next person be able to repeat or avoid?"
              disabled={isWorking}
              maxLength={600}
            />
          </label>
          <div className="metadata-grid">
            <label>
              <span>Intended audience</span>
              <input
                value={audience}
                onChange={(event) => setAudience(event.target.value)}
                placeholder="e.g. Platform engineers"
                disabled={isWorking}
                maxLength={200}
              />
            </label>
            <label>
              <span>Additional instructions</span>
              <input
                value={additionalInstructions}
                onChange={(event) => setAdditionalInstructions(event.target.value)}
                placeholder="e.g. Emphasize recovery steps"
                disabled={isWorking}
                maxLength={500}
              />
            </label>
          </div>

          <div className="file-field-grid">
            <FilePicker
              label="Session recording"
              helper="MP4, MOV, WebM, or MKV"
              accept="video/*,.mkv"
              file={video}
              disabled={isWorking}
              icon={<MonitorPlay size={22} />}
              onChange={setVideo}
            />
            <FilePicker
              label="Timestamped transcript"
              helper="VTT, SRT, timestamped TXT, or JSON"
              accept=".vtt,.srt,.txt,.json"
              file={transcript}
              disabled={isWorking}
              icon={<FileText size={22} />}
              onChange={setTranscript}
            />
          </div>

          <div className="create-actions">
            <button type="button" className="secondary-button" onClick={onBack} disabled={isWorking}>Cancel</button>
            <button className="primary-button" disabled={!canSubmit}>
              {isWorking ? <Loader2 className="spin" size={17} /> : <ArrowRight size={17} />}
              {isWorking ? "Uploading..." : "Create and analyze"}
            </button>
          </div>
        </form>
      </section>
    </main>
  );
}

function FilePicker({
  label,
  helper,
  accept,
  file,
  disabled,
  icon,
  onChange
}: {
  label: string;
  helper: string;
  accept: string;
  file: File | null;
  disabled: boolean;
  icon: React.ReactNode;
  onChange: (file: File | null) => void;
}) {
  return (
    <label className={`file-picker${file ? " has-file" : ""}`}>
      <input
        type="file"
        accept={accept}
        disabled={disabled}
        onChange={(event) => onChange(event.target.files?.[0] ?? null)}
      />
      <span className="file-picker-icon">{file ? <Check size={20} /> : icon}</span>
      <strong>{file?.name ?? label}</strong>
      <small>{file ? formatBytes(file.size) : helper}</small>
      <em>{file ? "Choose a different file" : "Browse file"}</em>
    </label>
  );
}

function ReviewPlanScreen({
  project,
  meta,
  selectedCandidateId,
  isBusy,
  isWorking,
  message,
  onSelect,
  onProjectChange,
  onSavePlan,
  onRetryPlanning,
  onApprovePlan,
  onBack
}: {
  project: Project;
  meta: JobMeta;
  selectedCandidateId: string | null;
  isBusy: boolean;
  isWorking: boolean;
  message: string | null;
  onSelect: (id: string) => void;
  onProjectChange: (project: Project) => void;
  onSavePlan: (candidates: Candidate[], preferredTimestamp?: number) => void;
  onRetryPlanning: () => void;
  onApprovePlan: () => void;
  onBack: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [adding, setAdding] = useState(false);
  const [newTitle, setNewTitle] = useState("");
  const [newCaption, setNewCaption] = useState("");
  const [planDirty, setPlanDirty] = useState(false);
  const [changedCandidateIds, setChangedCandidateIds] = useState<Set<string>>(
    () => new Set()
  );
  const selected =
    project.candidates.find((candidate) => candidate.id === selectedCandidateId) ??
    project.candidates[0] ?? null;
  const selectedEvent =
    selected && typeof selected.event_index === "number"
      ? project.session_events?.[selected.event_index] ?? null
      : null;
  const selectedPlanSection = selected
    ? project.document_plan?.sections.find(
        (section) => section.section_id === selected.section_id
      ) ?? null
    : null;
  const selectedPlanMarker = selected
    ? project.document_plan?.screenshot_markers.find(
        (marker) => marker.marker_id === selected.id
      ) ?? null
    : null;

  function editCandidate(patch: Partial<Candidate>) {
    if (!selected || isBusy || isWorking) return;
    const recordsReviewerChange = ["heading", "body", "feedback"].some(
      (field) => Object.prototype.hasOwnProperty.call(patch, field)
    );
    const nextPatch = { ...patch };
    if (
      recordsReviewerChange &&
      (selected.status === "approved" || selected.status === "approved_with_changes")
    ) {
      nextPatch.status = "approved_with_changes";
    }
    onProjectChange({
      ...project,
      candidates: project.candidates.map((candidate) =>
        candidate.id === selected.id ? { ...candidate, ...nextPatch } : candidate
      )
    });
    if (recordsReviewerChange) {
      setChangedCandidateIds((current) => new Set(current).add(selected.id));
    }
    setPlanDirty(true);
  }

  function setCandidateStatus(status: CandidateStatus, advance = false) {
    if (!selected || isBusy || isWorking) return;
    const next = project.candidates.map((candidate) =>
      candidate.id === selected.id ? { ...candidate, status } : candidate
    );
    onProjectChange({ ...project, candidates: next });
    setPlanDirty(false);
    if (advance && next.length > 1) {
      const currentIndex = next.findIndex((candidate) => candidate.id === selected.id);
      for (let offset = 1; offset <= next.length; offset += 1) {
        const candidate = next[(currentIndex + offset) % next.length];
        if (candidate.status === "suggested") {
          onSelect(candidate.id);
          seek(candidate.timestamp);
          break;
        }
      }
    }
    void onSavePlan(next);
  }

  function hasReviewerChanges(candidate: Candidate) {
    return (
      candidate.status === "approved_with_changes" ||
      changedCandidateIds.has(candidate.id) ||
      Boolean(candidate.feedback?.trim())
    );
  }

  function approveSelected() {
    if (!selected) return;
    setCandidateStatus(
      hasReviewerChanges(selected) ? "approved_with_changes" : "approved",
      true
    );
  }

  function approveAllRemaining() {
    if (isBusy || isWorking) return;
    const next = project.candidates.map((candidate) =>
      candidate.status === "suggested"
        ? {
            ...candidate,
            status: hasReviewerChanges(candidate)
              ? ("approved_with_changes" as CandidateStatus)
              : ("approved" as CandidateStatus)
          }
        : candidate
    );
    onProjectChange({ ...project, candidates: next });
    setPlanDirty(false);
    void onSavePlan(next);
  }

  function saveEdits() {
    setPlanDirty(false);
    void onSavePlan(project.candidates);
  }

  function addMarker() {
    if (isBusy || isWorking) return;
    const timestamp = Number(currentTime.toFixed(3));
    const marker: Candidate = {
      id: "",
      event_index: null,
      step_index: null,
      timestamp,
      confidence: 1,
      reason: "Reviewer-added screenshot marker.",
      heading: newTitle.trim() || `Screenshot at ${formatTimestamp(timestamp)}`,
      body: newCaption.trim() || "Reviewer-selected visual reference for this point in the session.",
      transcript_excerpt: "",
      screenshot_url: null,
      status: "approved",
      source: "manual",
      decision_trace: null
    };
    setAdding(false);
    setNewTitle("");
    setNewCaption("");
    void onSavePlan([...project.candidates, marker], timestamp);
  }

  function seek(timestamp: number) {
    if (!videoRef.current) return;
    videoRef.current.currentTime = timestamp;
    videoRef.current.pause();
    setCurrentTime(timestamp);
  }

  const aiMarkerCount = project.candidates.filter(
    (candidate) => candidate.source === "ai"
  ).length;
  const remainingCount = project.candidates.filter(
    (candidate) => candidate.status === "suggested"
  ).length;

  return (
    <main className="flow-shell review-shell">
      <FlowTopbar current={1} onExit={onBack} jobName={meta.name} />
      <div className="review-page-header">
        <div>
          <p className="eyebrow">Screenshot plan</p>
          <h1>Review the moments that support the story</h1>
          <p>
            AI proposed {aiMarkerCount} screenshot moment{aiMarkerCount === 1 ? "" : "s"} across {project.document_plan?.sections.length ?? project.session_events?.length ?? 0} planned sections. Your job is to validate or adjust them; adding a new marker is optional.
            {remainingCount > 0 ? ` ${remainingCount} marker${remainingCount === 1 ? " still needs" : "s still need"} an explicit approve or remove decision.` : " Every marker has been reviewed."}
          </p>
        </div>
        <div className="review-header-actions">
          <button className="secondary-button" onClick={() => setAdding(true)} disabled={isBusy || isWorking}>
            <Plus size={16} /> Add a missed marker (optional)
          </button>
          <button className="secondary-button" onClick={approveAllRemaining} disabled={isBusy || isWorking || remainingCount === 0}>
            <CheckCircle2 size={16} /> Approve all remaining{remainingCount ? ` (${remainingCount})` : ""}
          </button>
          <button className="primary-button" onClick={onApprovePlan} disabled={isBusy || isWorking || remainingCount > 0}>
            {isWorking ? <Loader2 className="spin" size={16} /> : <Check size={16} />}
            {remainingCount > 0
              ? `${remainingCount} decision${remainingCount === 1 ? "" : "s"} remaining`
              : "Continue to document"}
          </button>
        </div>
      </div>

      {message ? <InlineMessage message={message} tone="error" /> : null}
      {isBusy ? <ProcessingBanner status={project.status} /> : null}

      <section className="review-workspace">
        <div className="review-media-column">
          <div className="video-stage">
            {project.video_url ? (
              <video
                ref={videoRef}
                src={asset(project.video_url)}
                controls
                onLoadedMetadata={(event) => setDuration(event.currentTarget.duration || 0)}
                onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
              />
            ) : (
              <div className="video-empty"><Video size={30} /> Recording unavailable</div>
            )}
          </div>

          <div className="timeline-card">
            <div className="timeline-heading">
              <div><strong>Session timeline</strong><span>{formatTimestamp(currentTime)} / {formatTimestamp(duration)}</span></div>
              <small>Select a marker to inspect its rationale and content.</small>
            </div>
            <div className="timeline-track" aria-label="Screenshot marker timeline">
              <div className="timeline-progress" style={{ width: duration ? `${Math.min(100, (currentTime / duration) * 100)}%` : "0%" }} />
              {project.candidates.map((candidate) => (
                <button
                  key={candidate.id}
                  className={`timeline-marker marker-${candidate.status}${candidate.id === selected?.id ? " is-selected" : ""}`}
                  style={{ left: duration ? `${Math.min(100, (candidate.timestamp / duration) * 100)}%` : "0%" }}
                  title={`${candidate.heading} - ${formatTimestamp(candidate.timestamp)}`}
                  onClick={() => { onSelect(candidate.id); seek(candidate.timestamp); }}
                  disabled={isBusy}
                ><span /></button>
              ))}
              <span className="timeline-playhead" style={{ left: duration ? `${Math.min(100, (currentTime / duration) * 100)}%` : "0%" }} />
            </div>
            <div className="timeline-legend">
              <span><i className="legend-approved" /> Included</span>
              <span><i className="legend-suggested" /> Suggested</span>
              <span><i className="legend-removed" /> Removed</span>
            </div>
          </div>

          <div className="marker-strip" aria-label="Screenshot markers">
            {project.candidates.map((candidate, index) => (
              <button
                className={`marker-thumb${candidate.id === selected?.id ? " is-selected" : ""}${candidate.status === "removed" ? " is-removed" : ""}`}
                key={candidate.id}
                onClick={() => { onSelect(candidate.id); seek(candidate.timestamp); }}
              >
                <span className="marker-thumb-image">
                  {candidate.screenshot_url ? <img src={asset(candidate.screenshot_url)} alt="" /> : <ImageIcon size={19} />}
                  <em>{index + 1}</em>
                </span>
                <span><strong>{formatTimestamp(candidate.timestamp)}</strong><small>{candidate.heading}</small></span>
              </button>
            ))}
          </div>
        </div>

        <aside className="marker-inspector">
          {adding ? (
            <div className="inspector-content add-marker-panel">
              <div className="inspector-title-row">
                <div><p className="eyebrow">Optional correction</p><h2>Add a moment AI missed</h2></div>
                <button className="icon-button" onClick={() => setAdding(false)}><X size={17} /></button>
              </div>
              <p className="inspector-lead">Use this only when the AI suggestions missed an important visual. The server will capture the current video time ({formatTimestamp(currentTime)}) and link it to the nearest planned section.</p>
              <label><span>Screenshot title</span><input value={newTitle} onChange={(event) => setNewTitle(event.target.value)} placeholder="What does this image show?" /></label>
              <label><span>Screenshot caption</span><textarea value={newCaption} onChange={(event) => setNewCaption(event.target.value)} placeholder="Why will this visual help the reader?" /></label>
              <div className="inspector-actions"><button className="secondary-button" onClick={() => setAdding(false)}>Cancel</button><button className="primary-button" onClick={addMarker} disabled={isWorking}><Plus size={16} /> Add marker</button></div>
            </div>
          ) : selected ? (
            <div className="inspector-content">
              <div className="inspector-title-row">
                <div>
                  <div className="marker-number">Marker {project.candidates.indexOf(selected) + 1} - {formatTimestamp(selected.timestamp)}</div>
                  <h2>{selected.heading}</h2>
                </div>
                <StatusPill status={selected.status} />
              </div>

              {selected.screenshot_url ? (
                <button className="inspector-image" onClick={() => seek(selected.timestamp)}>
                  <img src={asset(selected.screenshot_url)} alt={selected.heading} />
                  <span><Video size={14} /> Jump to {formatTimestamp(selected.timestamp)}</span>
                </button>
              ) : null}

              <InspectorSection title="Why this frame" icon={<CheckCircle2 size={15} />}>
                <p>{selectedPlanMarker?.rationale || selected.decision_trace?.rationale || selected.reason || "Reviewer-selected visual reference."}</p>
                {selected.decision_trace?.visual_evidence ? <small>Visible: {selected.decision_trace.visual_evidence}</small> : null}
              </InspectorSection>

              <InspectorSection title="Nearby transcript" icon={<MessageSquare size={15} />}>
                {selectedPlanMarker?.nearby_transcript.length ? (
                  selectedPlanMarker.nearby_transcript.slice(0, 3).map((excerpt) => (
                    <blockquote key={excerpt.segment_index}>
                      <b>[{formatTimestamp(excerpt.start)}]</b>{" "}
                      {excerpt.speaker ? `${excerpt.speaker}: ` : ""}{excerpt.text}
                    </blockquote>
                  ))
                ) : (
                  <blockquote>{selected.transcript_excerpt || selected.decision_trace?.evidence?.[0] || "No nearby transcript excerpt is available for this marker."}</blockquote>
                )}
              </InspectorSection>

              <InspectorSection title="Proposed document content" icon={<FileText size={15} />}>
                {selectedPlanSection ? (
                  <div className="proposed-content">
                    <strong>{selectedPlanSection.title}</strong>
                    <p>{selectedPlanSection.objective}</p>
                    {selectedPlanMarker?.content_brief ? <span><b>Image role:</b> {selectedPlanMarker.content_brief}</span> : null}
                    {selectedPlanSection.key_points.slice(0, 3).map((point, index) => <span key={index}><b>Key point:</b> {point}</span>)}
                  </div>
                ) : selectedEvent ? (
                  <div className="proposed-content">
                    <strong>{selectedEvent.heading}</strong>
                    <p>{selectedEvent.what_happened}</p>
                    {selectedEvent.issue ? <span><b>Issue:</b> {selectedEvent.issue}</span> : null}
                    {selectedEvent.outcome ? <span><b>Outcome:</b> {selectedEvent.outcome}</span> : null}
                  </div>
                ) : <p>This image will appear as an additional visual reference.</p>}
              </InspectorSection>

              <div className="caption-editor">
                <label><span>Screenshot title</span><input value={selected.heading} disabled={isBusy || isWorking} onChange={(event) => editCandidate({ heading: event.target.value })} /></label>
                <label><span>Screenshot caption</span><textarea value={selected.body} disabled={isBusy || isWorking} onChange={(event) => editCandidate({ body: event.target.value })} /></label>
                <small>These fields describe the image. They do not edit the authored document section.</small>
                {planDirty ? <button className="small-save-button" onClick={saveEdits} disabled={isWorking}><Save size={14} /> Save caption changes</button> : null}
              </div>

              <label className="reviewer-note">
                <span>Marker feedback <em>Saved with this marker</em></span>
                <textarea
                  value={selected.feedback ?? ""}
                  disabled={isBusy || isWorking}
                  onChange={(event) => editCandidate({ feedback: event.target.value })}
                  placeholder="Explain what should be changed or preserved about this marker."
                />
              </label>

              <div className="inspector-actions sticky-actions">
                {selected.status === "removed" ? (
                  <button className="primary-button" onClick={approveSelected} disabled={isBusy || isWorking}><Check size={16} /> {hasReviewerChanges(selected) ? "Include with changes" : "Include marker"}</button>
                ) : (
                  <>
                    <button className="secondary-button danger-button" onClick={() => setCandidateStatus("removed")} disabled={isBusy || isWorking}><Trash2 size={16} /> Remove</button>
                    <button className="primary-button" onClick={approveSelected} disabled={isBusy || isWorking}><Check size={16} /> {hasReviewerChanges(selected) ? "Approve with changes" : "Approve"}</button>
                  </>
                )}
              </div>
            </div>
          ) : (
            <div className="inspector-empty"><ImageIcon size={28} /><h2>{isBusy ? "AI is proposing markers" : "AI marker plan unavailable"}</h2><p>{isBusy ? "The initial screenshot moments will appear here automatically." : "Retry AI planning instead of creating the complete marker set manually."}</p>{!isBusy ? <><button className="primary-button" onClick={onRetryPlanning} disabled={isWorking}><RefreshCw size={16} /> Retry AI planning</button><button className="secondary-button" onClick={() => setAdding(true)} disabled={isWorking}><Plus size={16} /> Add one manually</button></> : null}</div>
          )}
        </aside>
      </section>
    </main>
  );
}

function InspectorSection({ title, icon, children }: { title: string; icon: React.ReactNode; children: React.ReactNode }) {
  return <section className="inspector-section"><h3>{icon}{title}</h3>{children}</section>;
}

function AutoGrowTextarea({
  value,
  onValueChange,
  className,
  disabled,
  ariaLabel
}: {
  value: string;
  onValueChange: (value: string) => void;
  className: string;
  disabled: boolean;
  ariaLabel: string;
}) {
  const ref = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    ref.current.style.height = "auto";
    ref.current.style.height = `${Math.max(ref.current.scrollHeight, 42)}px`;
  }, [value]);

  return (
    <textarea
      ref={ref}
      className={className}
      value={value}
      disabled={disabled}
      rows={1}
      onChange={(event) => onValueChange(event.target.value)}
      aria-label={ariaLabel}
    />
  );
}

function RichTextEditor({
  value,
  disabled,
  ariaLabel,
  onChange,
  onActivate
}: {
  value: string;
  disabled: boolean;
  ariaLabel: string;
  onChange: (value: string) => void;
  onActivate: (element: HTMLDivElement) => void;
}) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const editor = ref.current;
    if (!editor || document.activeElement === editor) return;
    const next = editorHtmlFromValue(value);
    if (editor.innerHTML !== next) editor.innerHTML = next;
  }, [value]);

  function emitValue() {
    if (!ref.current) return;
    onChange(sanitizeEditorHtml(ref.current.innerHTML));
  }

  function keyboardFormat(event: React.KeyboardEvent<HTMLDivElement>) {
    if (disabled) return;
    const modifier = event.ctrlKey || event.metaKey;
    const command = modifier && event.key.toLowerCase();
    if (command === "b" || command === "i" || command === "u") {
      event.preventDefault();
      document.execCommand(
        command === "b" ? "bold" : command === "i" ? "italic" : "underline"
      );
      emitValue();
    } else if (event.key === "Tab") {
      event.preventDefault();
      document.execCommand("insertText", false, "    ");
      emitValue();
    }
  }

  return (
    <div
      ref={ref}
      className="rich-document-editor"
      contentEditable={!disabled}
      suppressContentEditableWarning
      role="textbox"
      aria-multiline="true"
      aria-disabled={disabled}
      aria-label={ariaLabel}
      data-placeholder="Write this section..."
      spellCheck
      onFocus={(event) => onActivate(event.currentTarget)}
      onInput={emitValue}
      onBlur={(event) => {
        const safe = sanitizeEditorHtml(event.currentTarget.innerHTML);
        if (safe !== event.currentTarget.innerHTML) event.currentTarget.innerHTML = safe;
        onChange(safe);
      }}
      onKeyDown={keyboardFormat}
      onPaste={(event) => {
        event.preventDefault();
        document.execCommand("insertText", false, event.clipboardData.getData("text/plain"));
        emitValue();
      }}
    />
  );
}

function editorHtmlFromValue(value: string) {
  if (/<\/?(?:p|div|ul|ol|li|strong|b|em|i|u|h[1-6]|blockquote|pre|br)\b/i.test(value)) {
    return sanitizeEditorHtml(value);
  }
  return markdownToEditorHtml(value);
}

function markdownToEditorHtml(value: string) {
  const lines = value.replace(/\r\n?/g, "\n").split("\n");
  let output = "";
  let list: "ul" | "ol" | null = null;
  let inCode = false;

  const closeList = () => {
    if (list) output += `</${list}>`;
    list = null;
  };

  for (const source of lines) {
    if (source.trim().startsWith("```")) {
      closeList();
      output += inCode ? "</code></pre>" : "<pre><code>";
      inCode = !inCode;
      continue;
    }
    if (inCode) {
      output += `${escapeEditorText(source)}\n`;
      continue;
    }

    const bullet = source.match(/^\s*[-*]\s+(.+)$/);
    const numbered = source.match(/^\s*\d+[.)]\s+(.+)$/);
    const nextList = bullet ? "ul" : numbered ? "ol" : null;
    if (nextList) {
      if (list !== nextList) {
        closeList();
        list = nextList;
        output += `<${list}>`;
      }
      output += `<li>${inlineEditorMarkup((bullet ?? numbered)?.[1] ?? "")}</li>`;
      continue;
    }
    closeList();

    if (!source.trim()) {
      output += "<p><br></p>";
    } else if (source.startsWith("### ")) {
      output += `<h3>${inlineEditorMarkup(source.slice(4))}</h3>`;
    } else if (source.startsWith("## ")) {
      output += `<h2>${inlineEditorMarkup(source.slice(3))}</h2>`;
    } else if (source.startsWith("> ")) {
      output += `<blockquote>${inlineEditorMarkup(source.slice(2))}</blockquote>`;
    } else {
      output += `<p>${inlineEditorMarkup(source)}</p>`;
    }
  }
  closeList();
  if (inCode) output += "</code></pre>";
  return sanitizeEditorHtml(output || "<p><br></p>");
}

function inlineEditorMarkup(value: string) {
  return escapeEditorText(value)
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/__([^_]+)__/g, "<u>$1</u>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function escapeEditorText(value: string) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function sanitizeEditorHtml(value: string) {
  if (typeof document === "undefined") return value;
  const template = document.createElement("template");
  template.innerHTML = value;
  const allowed = new Set([
    "P", "DIV", "BR", "STRONG", "B", "EM", "I", "U", "CODE", "PRE",
    "UL", "OL", "LI", "BLOCKQUOTE", "H2", "H3"
  ]);
  const forbidden = new Set(["SCRIPT", "STYLE", "IFRAME", "OBJECT", "EMBED", "LINK", "META"]);

  for (const element of Array.from(template.content.querySelectorAll("*"))) {
    if (forbidden.has(element.tagName)) {
      element.remove();
      continue;
    }
    if (!allowed.has(element.tagName)) {
      element.replaceWith(...Array.from(element.childNodes));
      continue;
    }
    const htmlElement = element as HTMLElement;
    const alignment = htmlElement.dataset.align || htmlElement.style.textAlign;
    for (const attribute of Array.from(element.attributes)) element.removeAttribute(attribute.name);
    if (["left", "center", "right"].includes(alignment)) {
      element.setAttribute("data-align", alignment);
    }
  }
  return template.innerHTML;
}

function DocumentWorkspace({
  project,
  meta,
  draft,
  isDirty,
  isBusy,
  isWorking,
  message,
  onDraftChange,
  onRevert,
  onSave,
  onRevise,
  onBackToReview,
  onDashboard,
  onExport
}: {
  project: Project;
  meta: JobMeta;
  draft: Draft | null;
  isDirty: boolean;
  isBusy: boolean;
  isWorking: boolean;
  message: string | null;
  onDraftChange: (draft: Draft) => void;
  onRevert: () => void;
  onSave: (draft: Draft) => void;
  onRevise: (instruction: string) => void;
  onBackToReview: () => void;
  onDashboard: () => void;
  onExport: () => void;
}) {
  const [revisionInstruction, setRevisionInstruction] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [hasActiveEditor, setHasActiveEditor] = useState(false);
  const activeEditor = useRef<HTMLDivElement | null>(null);
  const activeSectionIndex = useRef<number | null>(null);
  const sections = draft?.sections ?? [];

  function updateDraft(patch: Partial<Draft>) {
    if (!draft) return;
    onDraftChange({ ...draft, ...patch });
  }

  function updateSection(index: number, patch: Partial<DraftSection>) {
    if (!draft) return;
    const nextSections = [...sections];
    nextSections[index] = { ...nextSections[index], ...patch };
    onDraftChange({ ...draft, sections: nextSections });
  }

  function submitRevision() {
    if (!revisionInstruction.trim() || isWorking || isBusy) return;
    onRevise(revisionInstruction);
    setRevisionInstruction("");
  }

  function activateEditor(element: HTMLDivElement, sectionIndex: number) {
    activeEditor.current = element;
    activeSectionIndex.current = sectionIndex;
    setHasActiveEditor(true);
  }

  function applyEditorCommand(command: string, value?: string) {
    const editor = activeEditor.current;
    const sectionIndex = activeSectionIndex.current;
    if (!editor || sectionIndex === null || isBusy || isWorking) return;
    editor.focus();
    document.execCommand(command, false, value);
    updateSection(sectionIndex, { content: sanitizeEditorHtml(editor.innerHTML) });
  }

  const formatButtonProps = {
    disabled: !hasActiveEditor || isBusy || isWorking,
    onMouseDown: (event: React.MouseEvent<HTMLButtonElement>) => event.preventDefault()
  };

  return (
    <main className="flow-shell document-shell">
      <FlowTopbar current={2} onExit={onDashboard} jobName={meta.name} />
      <div className="document-toolbar">
        <div>
          <button className="back-link" onClick={onBackToReview}><ArrowLeft size={16} /> Back to screenshot plan</button>
          <span className="toolbar-divider" />
          <strong>{draft?.title ?? meta.name}</strong>
        </div>
        <div>
          {isDirty ? <span className="unsaved-state"><Circle size={9} fill="currentColor" /> Local changes</span> : <span className="saved-state"><Check size={14} /> Generated draft</span>}
          <button className="secondary-button" onClick={onRevert} disabled={!isDirty || isWorking || isBusy}><RotateCcw size={15} /> Revert</button>
          <button className="secondary-button" onClick={() => draft && onSave(draft)} disabled={!isDirty || isWorking || isBusy || !draft}><Save size={15} /> Save changes</button>
          <button className="secondary-button" onClick={() => setSidebarOpen((open) => !open)} title={sidebarOpen ? "Hide revision assistant" : "Show revision assistant"}><MessageSquare size={15} /> {sidebarOpen ? "Focus mode" : "Writing assistant"}</button>
          <button className="primary-button" onClick={onExport} disabled={isDirty || isWorking || isBusy || !draft} title={isDirty ? "Save document changes before exporting." : "Export DOCX and PDF"}>
            {isWorking ? <Loader2 className="spin" size={16} /> : <Download size={16} />} Export
          </button>
        </div>
      </div>

      {message ? <InlineMessage message={message} tone="error" /> : null}
      {isBusy ? <ProcessingBanner status={project.status} /> : null}
      {isDirty ? (
        <div className="local-edit-warning">
          <strong>You have unsaved document changes.</strong>
          <span>Save them to the server before exporting or requesting an AI revision.</span>
        </div>
      ) : null}

      <section className={`document-workspace${sidebarOpen ? "" : " is-focus-mode"}`}>
        <div className="canvas-area">
          <div className="canvas-controls">
            <span>Document preview</span><span>100%</span>
          </div>
          <div className="word-format-toolbar" aria-label="Document formatting controls">
            <button {...formatButtonProps} onClick={() => applyEditorCommand("formatBlock", "p")} title="Normal paragraph">P</button>
            <button {...formatButtonProps} onClick={() => applyEditorCommand("formatBlock", "h3")} title="Heading">H</button>
            <span />
            <button {...formatButtonProps} onClick={() => applyEditorCommand("bold")} title="Bold (Ctrl+B)"><Bold size={15} /></button>
            <button {...formatButtonProps} onClick={() => applyEditorCommand("italic")} title="Italic (Ctrl+I)"><Italic size={15} /></button>
            <button {...formatButtonProps} onClick={() => applyEditorCommand("underline")} title="Underline (Ctrl+U)"><Underline size={15} /></button>
            <span />
            <button {...formatButtonProps} onClick={() => applyEditorCommand("insertUnorderedList")} title="Bulleted list"><List size={16} /></button>
            <button {...formatButtonProps} onClick={() => applyEditorCommand("insertOrderedList")} title="Numbered list"><ListOrdered size={16} /></button>
            <span />
            <button {...formatButtonProps} onClick={() => applyEditorCommand("justifyLeft")} title="Align left"><AlignLeft size={16} /></button>
            <button {...formatButtonProps} onClick={() => applyEditorCommand("justifyCenter")} title="Align center"><AlignCenter size={16} /></button>
            <button {...formatButtonProps} onClick={() => applyEditorCommand("justifyRight")} title="Align right"><AlignRight size={16} /></button>
            <small>{hasActiveEditor ? "Enter adds a paragraph · Ctrl+B/I/U formats text · Tab indents" : "Click inside a section to start editing"}</small>
          </div>
          {draft ? (
            <article className="document-page">
              <AutoGrowTextarea className="document-title-input" value={draft.title} disabled={isBusy || isWorking} onValueChange={(value) => updateDraft({ title: value })} ariaLabel="Document title" />
              <AutoGrowTextarea className="document-summary-input" value={draft.summary} disabled={isBusy || isWorking} onValueChange={(value) => updateDraft({ summary: value })} ariaLabel="Document summary" />
              {draft.overview ? <p className="document-overview">{draft.overview}</p> : null}

              <div className="document-rule" />
              <h2>Purpose-organized document</h2>
              <p className="document-section-intro">Sections follow the approved document plan and are organized around what the intended reader needs to understand and do.</p>

              {sections.length ? sections.map((section, index) => (
                <section className="document-event" key={section.section_id}>
                  <div className="document-event-meta"><span>Section {index + 1}</span><span>{section.marker_ids.length} linked marker{section.marker_ids.length === 1 ? "" : "s"}</span></div>
                  <AutoGrowTextarea className="document-event-heading" value={section.heading} disabled={isBusy || isWorking} onValueChange={(value) => updateSection(index, { heading: value })} ariaLabel={`Section ${index + 1} heading`} />
                  <RichTextEditor value={section.content} disabled={isBusy || isWorking} onChange={(value) => updateSection(index, { content: value })} onActivate={(element) => activateEditor(element, index)} ariaLabel={`Section ${index + 1} content`} />
                  <DraftSectionGallery section={section} />
                </section>
              )) : (
                <div className="document-empty-section">No authored document sections are available in this draft.</div>
              )}

              <div className="transcript-appendix-note">
                <FileText size={18} />
                <div><strong>Source-grounded document</strong><span>This draft was authored from the full transcript and approved screenshot plan.</span></div>
              </div>
            </article>
          ) : (
            <div className="document-canvas-empty"><FileText size={30} /><h2>{isBusy ? "Authoring your document..." : "Draft unavailable"}</h2><p>{isBusy ? "The approved plan is being turned into an editable draft. This page updates automatically." : "Return to screenshot review and build the document."}</p></div>
          )}
        </div>

        {sidebarOpen ? <aside className="revision-sidebar">
          <div className="revision-heading"><MessageSquare size={18} /><div><strong>Revision assistant</strong><span>Revise the saved document with an instruction</span></div></div>
          <div className="revision-api-note revision-ready-note"><strong>Grounded document revisions</strong><p>The assistant revises the authored draft while retaining the project source record. Save manual edits first.</p></div>
          <div className="disabled-chat">
            <button disabled={isBusy || isWorking || isDirty} onClick={() => setRevisionInstruction("Make the troubleshooting and recovery guidance clearer without removing technical detail.")}>Clarify troubleshooting guidance</button>
            <button disabled={isBusy || isWorking || isDirty} onClick={() => setRevisionInstruction("Condense repetition while preserving every important action, issue, outcome, and warning.")}>Condense repeated details</button>
          </div>
          <div className="revision-notes-section">
            <div className="revision-section-title"><strong>Revision history</strong><span>Server-backed</span></div>
            <div className="revision-note-list">
              {project.revision_history?.length ? [...project.revision_history].reverse().map((item) => (
                <article key={item.id}><div className="revision-kind">{humanRevisionKind(item.kind)}</div><p>{item.summary}</p>{item.instruction ? <blockquote>{item.instruction}</blockquote> : null}<span>{formatDate(item.created_at)}</span></article>
              )) : <p className="no-notes">No saved revisions yet.</p>}
            </div>
          </div>
          <div className="chat-composer-disabled chat-composer-active">
            <textarea value={revisionInstruction} onChange={(event) => setRevisionInstruction(event.target.value)} disabled={isWorking || isBusy || isDirty} placeholder={isDirty ? "Save manual edits before requesting a revision" : "Describe the document revision you want..."} />
            <button onClick={submitRevision} disabled={isWorking || isBusy || isDirty || !revisionInstruction.trim()} title="Revise document"><Send size={16} /></button>
          </div>
        </aside> : null}
      </section>
    </main>
  );
}

function DraftSectionGallery({ section }: { section: DraftSection }) {
  const screenshots = section.screenshots?.filter((item) => item.screenshot_url) ?? [];
  const fallback = screenshots.length ? screenshots : (section.screenshot_urls ?? []).map((url) => ({ timestamp: 0, screenshot_url: url, caption: null }));
  if (!fallback.length && section.screenshot_url) fallback.push({ timestamp: 0, screenshot_url: section.screenshot_url, caption: null });
  if (!fallback.length) return null;
  return <div className="document-image-grid">{fallback.map((screenshot, index) => <figure key={`${screenshot.timestamp}-${index}`}><img src={asset(screenshot.screenshot_url)} alt={section.heading} /><figcaption>{screenshot.caption || "Section visual"}</figcaption></figure>)}</div>;
}

function ExportSuccessScreen({ project, meta, onDocument, onDashboard }: { project: Project; meta: JobMeta; onDocument: () => void; onDashboard: () => void }) {
  return (
    <main className="success-shell">
      <AppHeader compact />
      <section className="success-card">
        <div className="success-icon"><Check size={34} /></div>
        <p className="eyebrow">Export complete</p>
        <h1>Your session documentation is ready.</h1>
        <p>{meta.name} now has a source-grounded document with {project.draft?.sections?.length ?? 0} authored sections and {includedCandidates(project)} reviewed screenshots.</p>
        <div className="success-downloads">
          {project.docx_ready ? <a className="primary-button" href={apiAsset(`/projects/${project.id}/exports/docx`)}><Download size={17} /> Download DOCX</a> : null}
          {project.pdf_ready ? <a className="secondary-button" href={apiAsset(`/projects/${project.id}/exports/pdf`)}><Download size={17} /> Download PDF</a> : null}
        </div>
        <div className="success-summary">
          <div><strong>{project.draft?.sections?.length ?? 0}</strong><span>Document sections</span></div>
          <div><strong>{includedCandidates(project)}</strong><span>Screenshots</span></div>
          <div><strong>{sourceSegmentCount(project)}</strong><span>Source segments cited</span></div>
        </div>
        <div className="success-footer"><button className="text-button" onClick={onDocument}><ArrowLeft size={15} /> Return to document</button><button className="text-button" onClick={onDashboard}>All jobs <ArrowRight size={15} /></button></div>
      </section>
    </main>
  );
}

function FlowTopbar({ current, onExit, jobName }: { current: number; onExit: () => void; jobName?: string }) {
  const steps = ["Create job", "Review markers", "Edit document", "Export"];
  return (
    <div className="flow-topbar">
      <button className="flow-brand" onClick={onExit}><span><FileText size={17} /></span><strong>Session Docs</strong></button>
      <nav aria-label="Documentation progress">
        {steps.map((step, index) => <div className={`${index === current ? "is-current" : ""}${index < current ? " is-complete" : ""}`} key={step}><span>{index < current ? <Check size={12} /> : index + 1}</span><strong>{step}</strong>{index < steps.length - 1 ? <i /> : null}</div>)}
      </nav>
      <div className="flow-job-name">{jobName ?? "New job"}</div>
    </div>
  );
}

function ProcessingBanner({ status }: { status: string }) {
  const copy: Record<string, string> = {
    queued: "Analysis is queued...",
    planning: "Designing the document plan from the full transcript...",
    analyzing: "Reading the full transcript and building the session record...",
    extracting: "Extracting and checking screenshot moments...",
    drafting: "Authoring the document from the approved plan...",
    exporting: "Generating DOCX and PDF..."
  };
  return <div className="processing-banner"><Loader2 className="spin" size={18} /><div><strong>{copy[status] ?? "Processing this job..."}</strong><span>This screen will update automatically. Review controls are paused until processing finishes.</span></div><div className="processing-line"><i /></div></div>;
}

function InlineMessage({ message, tone }: { message: string; tone: "error" | "info" }) {
  return <div className={`inline-message message-${tone}`}>{tone === "error" ? <X size={17} /> : <Circle size={12} />}{message}</div>;
}

function StatusPill({ status }: { status: string }) {
  return <span className={`status-pill status-${status}`}>{humanStatus(status)}</span>;
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const payload = await response.json();
      detail = payload.detail ?? detail;
    } catch {
      // Preserve status text for non-JSON responses.
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

function fetchProject(projectId: string) {
  return api<Project>(`/projects/${projectId}`);
}

function apiAsset(path: string) {
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

function asset(path: string | null | undefined) {
  return path ? apiAsset(path) : "";
}

function includedCandidates(project: Project) {
  return project.candidates.filter(
    (candidate) => candidate.status === "approved" || candidate.status === "approved_with_changes"
  ).length;
}

function humanStatus(status: string) {
  const labels: Record<string, string> = {
    uploaded: "Uploaded",
    queued: "Queued",
    planning: "Planning document",
    analyzing: "Analyzing",
    extracting: "Choosing images",
    plan_review: "Ready to review",
    needs_review: "Ready to review",
    drafting: "Authoring draft",
    draft_review: "Draft ready",
    draft_ready: "Draft ready",
    exporting: "Exporting",
    complete: "Exported",
    failed: "Needs attention",
    suggested: "Suggested",
    approved: "Included",
    approved_with_changes: "Approved with changes",
    removed: "Removed",
    unavailable: "Unavailable"
  };
  return labels[status] ?? status.replaceAll("_", " ");
}

function formatTimestamp(seconds: number) {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00";
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  return hours
    ? `${hours.toString().padStart(2, "0")}:${minutes.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`
    : `${minutes.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
}

function formatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Unknown date";
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" }).format(date);
}

function formatBytes(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function errorMessage(error: unknown, fallback: string) {
  return error instanceof Error && error.message ? error.message : fallback;
}

function cloneDraft(draft: Draft): Draft {
  return JSON.parse(JSON.stringify(draft)) as Draft;
}

function projectMeta(project: Project, existing?: JobMeta): JobMeta {
  return {
    projectId: project.id,
    name: project.name || project.title || project.video_filename,
    purpose: project.purpose || project.summary || "Documentation job",
    audience: project.audience ?? "",
    additionalInstructions: project.additional_instructions ?? "",
    createdAt: project.created_at ?? existing?.createdAt ?? "",
    updatedAt: project.updated_at ?? existing?.updatedAt ?? new Date().toISOString()
  };
}

function sourceSegmentCount(project: Project) {
  const indices = new Set<number>();
  project.document_plan?.sections.forEach((section) =>
    section.source_segment_indices.forEach((index) => indices.add(index))
  );
  if (!indices.size) {
    project.session_events?.forEach((event) =>
      event.transcript_evidence?.forEach((evidence) => indices.add(evidence.segment_index))
    );
  }
  return indices.size;
}

function humanRevisionKind(kind: RevisionHistoryItem["kind"]) {
  const labels = {
    ai_draft: "Initial AI draft",
    human_edit: "Human edit",
    ai_revision: "AI revision"
  };
  return labels[kind];
}

function readStoredJobs(): JobMeta[] {
  if (typeof window === "undefined") return [];
  try {
    const parsed = JSON.parse(window.localStorage.getItem(JOBS_STORAGE_KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter((item) => item?.projectId && item?.name) : [];
  } catch {
    return [];
  }
}

function writeStoredJobs(jobs: JobMeta[]) {
  if (typeof window !== "undefined") window.localStorage.setItem(JOBS_STORAGE_KEY, JSON.stringify(jobs));
}
