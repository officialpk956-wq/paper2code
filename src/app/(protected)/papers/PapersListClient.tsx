'use client';

import Link from 'next/link';
import { useState, useEffect, useRef, Suspense } from 'react';
import { useRouter, useSearchParams } from 'next/navigation';
import { apiGet, apiPostForm, isLoggedIn } from '@/lib/api';
import { PAPERS, PaperEntry } from '@/data/content/papers';
import { findArchLoose, dojoSlugFor, LIBRARY_TO_WORKSPACE_ID } from '@/lib/crosslinks';
import { METHODOLOGY_TRACK_SLUGS } from '@/data/content/methodologyTracks';
import { SlidingPill } from '@/components/anim/SlidingPill';
import { PaperProcessingProgress } from '@/components/paper/PaperProcessingProgress';
import { paperFailure } from '@/lib/paper-processing';

type Paper = {
  id: string | number;
  title: string;
  authors: string;
  topics?: string[];
  status?: string;
  color?: string;
  created_at?: string;
  visibility?: 'public' | 'private';
};

type PapersResponse = { papers?: Paper[] };

type PaperUploadResponse = {
  task_id: string;
  status: 'pending';
  poll_url: string;
  paper_id: null;
  message: string;
};

type PaperTaskResponse = {
  id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  result?: {
    stage?: string;
    paper_id?: number;
    code_source?: string;
    generation_status?: string;
  } | null;
  error?: string | null;
};

const MAX_PDF_BYTES = 20 * 1024 * 1024;
const POLL_INTERVAL_MS = 1000;
const POLL_TIMEOUT_MS = 10 * 60 * 1000;

const getDifficultyColor = (diff: string) => {
  switch(diff) {
    case 'Beginner': return '#7DB37D';
    case 'Intermediate': return '#D2A64A';
    case 'Advanced': return '#CF6F66';
    case 'Expert': return '#D4825E';
    default: return '#787269';
  }
};

import { motion } from 'framer-motion';
import { Icon } from '@/components/ui/Icon';

function PaperRow({ paper }: { paper: PaperEntry }) {
  const [expanded, setExpanded] = useState(false);
  const workspaceId = LIBRARY_TO_WORKSPACE_ID[paper.slug];

  // Flagship papers open their interactive workspace; every other library paper
  // has a public reading page at its own slug (all 195 have MDX content).
  const href = workspaceId ? `/papers/${workspaceId}` : `/papers/${paper.slug}`;
  const hasTrack = METHODOLOGY_TRACK_SLUGS.has(paper.slug);

  return (
    <motion.div 
      className="border border-[#383530] rounded-xl bg-[#262421] mb-3 overflow-hidden"
      transition={{ type: 'spring', stiffness: 400, damping: 25 }}
    >
      <div 
        className="p-4 flex gap-4 cursor-pointer hover:bg-[#262421] transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        <div className="w-8 text-[#B3AEA8] font-mono text-[12px] font-medium pt-0.5">#{paper.rank}</div>
        <div className="flex-1">
          <div className="flex items-start justify-between">
            {href ? (
              <Link href={href} className="text-[15px] font-bold text-white hover:text-[#D4825E] transition-colors" onClick={(e) => e.stopPropagation()}>
                {paper.title}
              </Link>
            ) : (
              <div className="text-[15px] font-bold text-white">{paper.title}</div>
            )}
            <div className="flex items-center gap-2 flex-shrink-0 ml-4">
              {hasTrack && (
                <Link
                  href={`/papers/${paper.slug}`}
                  onClick={(e) => e.stopPropagation()}
                  title="Rebuild this paper step by step: 3 concept checks + 2 graded code capstones"
                  className="flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-md font-medium bg-[#D4825E]/15 text-[#D4825E] hover:bg-[#D4825E]/25 transition-colors"
                >
                  
                  Reconstruct
                </Link>
              )}
              {paper.year && <span className="text-[11px] text-[#787269]">{paper.year}</span>}
              {paper.difficulty && (
                <span className="text-[10px] px-2 py-0.5 rounded-md font-medium" style={{ backgroundColor: `${getDifficultyColor(paper.difficulty)}20`, color: getDifficultyColor(paper.difficulty) }}>
                  {paper.difficulty}
                </span>
              )}
              {expanded ? <Icon name="chevron-down" size={14} className="text-[#B3AEA8]" /> : <Icon name="chevron-right" size={14} className="text-[#B3AEA8]" />}
            </div>
          </div>
          {paper.authors && <div className="text-[12px] text-[#B3AEA8] mt-1">{paper.authors}</div>}
          {paper.whyImportant && (
            <div className="text-[12px] text-[#B3AEA8] mt-2 line-clamp-2 leading-relaxed">
              {paper.whyImportant}
            </div>
          )}
        </div>
      </div>
      
      {expanded && (
        <div className="border-t border-[#383530] bg-transparent p-4 text-[12px] space-y-3">
          {paper.conceptsIntroduced && (
            <div>
              <span className="text-[#D4825E] font-medium">Concepts:</span> <span className="text-[#B3AEA8]">{paper.conceptsIntroduced}</span>
            </div>
          )}
          {paper.architecturesIntroduced && (
            <div>
              <span className="text-[#D4825E] font-medium">Architectures:</span> <span className="text-[#B3AEA8]">{paper.architecturesIntroduced}</span>
            </div>
          )}
          {paper.industryImpact && (
            <div>
              <span className="text-[#D4825E] font-medium">Industry Impact:</span> <span className="text-[#B3AEA8]">{paper.industryImpact}</span>
            </div>
          )}
          {paper.builtUponBy && (
            <div>
              <span className="text-[#D4825E] font-medium">Built Upon By:</span> <span className="text-[#B3AEA8]">{paper.builtUponBy}</span>
            </div>
          )}
          {(() => {
            const chips = [];
            if (paper.architecturesIntroduced) {
               const tokens = paper.architecturesIntroduced.split(',');
               const seen = new Set<string>();
               let count = 0;
               for (const t of tokens) {
                 if (count >= 2) break;
                 const a = findArchLoose(t);
                 if (a && !seen.has(a.slug)) {
                   seen.add(a.slug);
                   chips.push(
                     <Link key={a.slug} href={`/architectures/${a.slug}`} className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-[#2D2B28] border border-[#38523E] rounded-md text-[11px] text-[#D4825E] font-medium hover:bg-[#383530]">
                       Architecture: {a.name} →
                     </Link>
                   );
                   count++;
                 }
               }
            }
            const dojoSlug = dojoSlugFor(paper.conceptsIntroduced ?? '');
            if (dojoSlug) {
              chips.push(
                <Link key="dojo" href={`/dojo/${dojoSlug}`} className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-[#2D2B28] border border-[#38523E] rounded-md text-[11px] text-[#D4825E] font-medium hover:bg-[#383530]">
                  Solve related problem →
                </Link>
              );
            }
            return chips.length > 0 ? (
              <div className="flex gap-2 pt-3 border-t border-[#2D2B28] mt-2">
                {chips}
              </div>
            ) : null;
          })()}
        </div>
      )}
    </motion.div>
  );
}

function PapersContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  // The curated library is the public catalog, so it is the default tab;
  // "My Workspace" (uploads) is opted into with ?tab=workspace.
  const initTab = searchParams.get('tab') === 'workspace' ? 'Workspace' : 'Library';
  const [activeTab, setActiveTab] = useState<'Library' | 'Workspace'>(initTab);
  const [search, setSearch] = useState('');
  const [uploading, setUploading] = useState(false);
  const [papers, setPapers] = useState<Paper[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [termsAccepted, setTermsAccepted] = useState(false);
  const [uploadStage, setUploadStage] = useState('Uploading PDF');
  const [retryFile, setRetryFile] = useState<File | null>(null);
  const [uploadFailure, setUploadFailure] = useState<ReturnType<typeof paperFailure> | null>(null);
  const [reviewPaperId, setReviewPaperId] = useState<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pollCancelledRef = useRef(false);
  const pollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Set after mount: this page is server-rendered now, and the server has no
  // access token, so reading it during render would mismatch on hydration.
  const [isUserLoggedIn, setIsUserLoggedIn] = useState(false);

  useEffect(() => {
    setIsUserLoggedIn(isLoggedIn());
    fetchPapers();
    return () => {
      pollCancelledRef.current = true;
      if (pollTimerRef.current) clearTimeout(pollTimerRef.current);
    };
  }, []);

  const fetchPapers = async () => {
    setLoading(true);
    setError('');
    try {
      // GET /api/papers already handles the public/authenticated visibility
      // split server-side via get_optional_user (backend/routers/papers.py) —
      // there is no separate /public endpoint.
      const data = await apiGet<PapersResponse>('/api/papers');
      setPapers(Array.isArray(data?.papers) ? data.papers : []);
    } catch (err: unknown) {
      setError((err as Error).message || 'Failed to load papers');
    } finally {
      setLoading(false);
    }
  };

  const handleUploadClick = () => {
    if (!isLoggedIn()) {
      setError('Please sign in to upload papers.');
      return;
    }
    if (!termsAccepted) {
      setError('You must accept the Terms of Service before uploading.');
      return;
    }
    fileInputRef.current?.click();
  };

  const waitForNextPoll = () => new Promise<void>((resolve) => {
    pollTimerRef.current = setTimeout(resolve, POLL_INTERVAL_MS);
  });

  const pollPaperTask = async (pollUrl: string) => {
    const startedAt = Date.now();
    while (!pollCancelledRef.current && Date.now() - startedAt < POLL_TIMEOUT_MS) {
      if (!isLoggedIn()) throw new Error('Your session ended while processing the paper. Please sign in and retry.');
      const task = await apiGet<PaperTaskResponse>(pollUrl);
      if (task.result?.stage) setUploadStage(task.result.stage);
      if (task.status === 'failed') throw new Error(task.error || 'Paper processing failed.');
      if (task.status === 'completed') {
        const paperId = task.result?.paper_id;
        if (!paperId) throw new Error('Processing completed without a paper ID.');
        setUploadStage('complete');
        if (task.result?.generation_status === 'needs_review') {
          setReviewPaperId(paperId);
          return;
        }
        router.push(`/papers/${paperId}`);
        return;
      }
      await waitForNextPoll();
    }
    if (!pollCancelledRef.current) {
      throw new Error('Paper processing timed out after 10 minutes. You can retry the upload.');
    }
  };

  const startUpload = async (file: File) => {
    if (!isLoggedIn()) { setError('Please sign in to upload papers.'); return; }
    if (!termsAccepted) { setError('You must accept the Terms of Service before uploading.'); return; }
    setUploadFailure(null);
    setReviewPaperId(null);
    if (!file.name.toLowerCase().endsWith('.pdf') || (file.type && file.type !== 'application/pdf')) {
      setError('Only PDF files are supported.');
      return;
    }
    if (file.size > MAX_PDF_BYTES) {
      setError('PDF files must be 20 MB or smaller.');
      return;
    }

    pollCancelledRef.current = false;
    setRetryFile(file);
    setUploading(true);
    setUploadStage('uploading');
    setError('');

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('title', file.name.replace('.pdf', ''));
      formData.append('visibility', 'private');
      formData.append('terms_accepted', 'true');

      const task = await apiPostForm<PaperUploadResponse>('/api/papers/upload', formData);
      setUploadStage('pending');
      await pollPaperTask(task.poll_url);
    } catch (err: unknown) {
      const message = (err as Error).message || 'Upload failed';
      setError(message);
      setUploadFailure(paperFailure(message));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) await startUpload(file);
  };

  // Group papers by section in file order
  const query = search.trim().toLowerCase();
  const matchesSearch = (...fields: (string | undefined)[]) => fields.some(field => field?.toLowerCase().includes(query));
  const visiblePapers = papers.filter(p => matchesSearch(p.title, p.authors, ...(p.topics ?? [])));
  const sectionMap = new Map<string, PaperEntry[]>();
  for (const p of PAPERS) {
    if (!matchesSearch(p.title, p.authors, p.section, p.conceptsIntroduced, p.architecturesIntroduced)) continue;
    if (!sectionMap.has(p.section)) sectionMap.set(p.section, []);
    sectionMap.get(p.section)!.push(p);
  }
  const groupedPapers = Array.from(sectionMap.entries());

  return (
    <div className="flex flex-col overflow-hidden bg-transparent text-white" style={{ height: 'calc(100vh - 56px)' }}>
      {/* HEADER */}
      <div className="min-h-[68px] bg-[#211F1C] border-b border-[#2D2B28] flex flex-wrap items-center px-4 py-3 sm:px-8 gap-3 flex-shrink-0">
        <div className="flex items-center gap-4">
          <div className="text-[20px] font-bold text-white">Research Hub</div>
          <div className="bg-[#262421] border border-[#383530] rounded-lg p-1">
            <div className="relative grid grid-cols-2">
              <SlidingPill index={activeTab === 'Library' ? 0 : 1} count={2} className="rounded-md bg-[#D4825E]" />
              <button
                onClick={() => setActiveTab('Library')}
                className={`relative z-10 px-4 py-1.5 text-[12px] font-medium rounded-md transition-colors ${activeTab === 'Library' ? 'text-black' : 'text-[#B3AEA8] hover:text-white'}`}
              >
                Golden Library
              </button>
              <button
                onClick={() => setActiveTab('Workspace')}
                className={`relative z-10 px-4 py-1.5 text-[12px] font-medium rounded-md transition-colors ${activeTab === 'Workspace' ? 'text-black' : 'text-[#B3AEA8] hover:text-white'}`}
              >
                My Workspace
              </button>
            </div>
          </div>
        </div>
        <div className="flex-1" />
        <div aria-label="Paper tools" className="flex gap-3 text-xs text-[#B3AEA8]">
          <Link href="/extract-code" className="hover:text-white">Extract code</Link>
          <Link href="/model-viz" className="hover:text-white">Visualize a model</Link>
        </div>
        <input type="search" aria-label="Search papers" placeholder="Search papers..." value={search} onChange={e => setSearch(e.target.value)}
          className="w-[240px] bg-[#262421] border border-[#383530] rounded-lg px-3 py-2 text-[13px] text-white placeholder:text-[#787269] focus:outline-none focus:border-[#D4825E]/40" />
      </div>

      {error && !uploadFailure && activeTab === 'Workspace' && (
        <div className="bg-[#CF6F66]/10 border-b border-[#CF6F66]/20 px-8 py-2 text-xs text-[#CF6F66] flex justify-center">
          {error}
        </div>
      )}

      {/* BODY */}
      <div className="flex flex-1 overflow-hidden">
        {activeTab === 'Library' ? (
          <div className="flex-1 overflow-y-auto p-8 max-w-4xl mx-auto w-full">
            {groupedPapers.length === 0 && <p role="status" className="py-12 text-center text-[#B3AEA8]">No papers match “{search}”. Try another title, author or topic.</p>}
            {groupedPapers.map(([sectionName, sectionPapers]) => (
              <div key={sectionName} className="mb-10">
                <div className="flex items-baseline justify-between border-b border-[#383530] pb-2 mb-4">
                  <h2 className="text-[18px] font-bold text-[#D4825E]">{sectionName}</h2>
                  <span className="text-[12px] font-medium text-[#787269]">{sectionPapers.length} papers</span>
                </div>
                <div>
                  {sectionPapers.map(p => (
                    <PaperRow key={p.slug} paper={p} />
                  ))}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="flex flex-1 gap-8 p-8 overflow-hidden w-full">
            {/* UPLOAD */}
            <div className="w-[400px] flex-shrink-0">
              <input type="file" accept=".pdf" ref={fileInputRef} className="hidden" onChange={handleFileChange} />
              
              <div onClick={handleUploadClick} role="button" tabIndex={0}
                onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') handleUploadClick(); }}
                aria-disabled={!termsAccepted || uploading}
                className="border-2 border-dashed border-[#D4825E]/35 rounded-2xl bg-[#211F1C] min-h-[220px] flex flex-col items-center justify-center gap-4 p-8 cursor-pointer hover:border-[#D4825E]/30 hover:bg-[#D4825E]/3 transition-all">
                <Icon name="upload" className="text-[#D4825E]" size={28} />
                <div className="text-[15px] font-semibold text-white">Drop your PDF here</div>
                <div className="text-[12px] text-[#787269] -mt-2">or click to browse (arXiv PDFs supported)</div>
                <button type="button" disabled={!termsAccepted || uploading} className="bg-[#D4825E] disabled:opacity-40 disabled:cursor-not-allowed text-black rounded-lg px-5 py-2.5 text-[13px] font-semibold mt-2 hover:bg-[#E8A98C]">
                  Browse Files
                </button>
                <div className="text-[11px] text-[#787269] mt-1">PDF files up to 20 MB</div>
              </div>

              <label className="flex items-start gap-2 mt-4 text-xs text-[#B3AEA8] cursor-pointer">
                <input
                  type="checkbox"
                  checked={termsAccepted}
                  onChange={(event) => { setTermsAccepted(event.target.checked); if (event.target.checked) setError(''); }}
                  className="mt-0.5 accent-[#D4825E]"
                />
                <span>I accept the <Link href="/terms" className="text-[#D4825E] hover:underline">Terms of Service</Link>.</span>
              </label>

              {!uploading && uploadFailure && (
                <div role="alert" className="mt-4 rounded-xl border border-[#CF6F66]/30 bg-[#CF6F66]/10 p-4 text-sm">
                  <h3 className="font-semibold text-[#CF6F66]">{uploadFailure.title}</h3>
                  <p className="mt-2 text-[#B3AEA8]">{uploadFailure.advice}</p>
                  <details className="mt-3 text-xs text-[#8D877C]"><summary>Technical details</summary><p className="mt-2 break-words">{error}</p></details>
                  <div className="mt-4 flex flex-wrap gap-3">
                    {retryFile && <button type="button" onClick={() => startUpload(retryFile)} className="rounded-lg border border-[#D4825E]/40 px-3 py-2 text-[#D4825E]">Retry upload</button>}
                    <button type="button" onClick={handleUploadClick} className="rounded-lg border border-[#383530] px-3 py-2 text-white">Choose another PDF</button>
                  </div>
                </div>
              )}
            </div>

            {/* PAPERS GRID */}
            <div className="flex-1 overflow-y-auto">
              <div className="text-[14px] font-semibold text-white mb-4">
                {isUserLoggedIn ? 'Your Papers' : 'Public Papers'}
              </div>
              
              {loading ? (
                <div className="grid grid-cols-2 lg:grid-cols-3 gap-4">
                  {[1, 2, 3].map(i => (
                    <div key={i} className="bg-[#262421] border border-[#383530] rounded-xl p-4 h-[140px] animate-pulse">
                      <div className="h-1 bg-[#383530] rounded-full mb-3 w-1/4" />
                      <div className="h-4 bg-[#383530] rounded mb-2" />
                      <div className="h-4 bg-[#383530] rounded mb-4 w-3/4" />
                      <div className="h-3 bg-[#383530] rounded w-1/2" />
                    </div>
                  ))}
                </div>
              ) : visiblePapers.length === 0 ? (
                <div className="flex flex-col items-center justify-center h-[300px] border border-dashed border-[#383530] rounded-xl bg-[#262421]">
                  <div className="text-[#787269] text-sm mb-2">{query ? `No papers match “${search}”.` : 'No papers yet'}</div>
                  {!isUserLoggedIn && (
                    <button className="text-[#D4825E] hover:underline text-sm font-semibold" onClick={() => (window as Window & typeof globalThis & { showAuthModal?: () => void }).showAuthModal?.()}>
                      Sign up to upload your first paper
                    </button>
                  )}
                </div>
              ) : (
                <div className="grid grid-cols-2 lg:grid-cols-3 gap-4">
                  {visiblePapers.map(p => (
                    <Link key={p.id} href={`/papers/${p.id}`}
                      className="bg-[#262421] border border-[#383530] rounded-xl p-4 cursor-pointer hover:border-[#D4825E]/30 transition-colors flex flex-col h-full">
                      <div className="h-1 rounded-full mb-3" style={{ backgroundColor: p.color || '#D4825E' }} />
                      <div className="text-[12px] font-semibold text-white leading-snug line-clamp-2">{p.title}</div>
                      <div className="text-[10px] text-[#787269] mt-1">{p.authors || 'Unknown Author'}</div>
                      <div className="flex gap-2 mt-3 flex-wrap">
                        {(p.topics || []).map(t => (
                          <span key={t} className="bg-[#2D2B28] text-[#B3AEA8] text-[10px] px-2 py-0.5 rounded-md">{t}</span>
                        ))}
                      </div>
                      <div className="mt-auto pt-4 flex justify-between items-center">
                        <span className={p.status?.toLowerCase() === 'ready'
                          ? 'text-[10px] font-semibold px-2 py-0.5 rounded bg-[#7DB37D]/12 text-[#7DB37D]'
                          : 'text-[10px] font-semibold px-2 py-0.5 rounded bg-[#D2A64A]/12 text-[#D2A64A]'}>
                          {p.status}
                        </span>
                        <span className="text-[#D4825E] text-[11px] font-semibold hover:underline">Open →</span>
                      </div>
                    </Link>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {(uploading || reviewPaperId !== null) && (
        <div role="dialog" aria-modal="true" aria-label="Paper upload progress" className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-md rounded-2xl border border-[#383530] bg-[#262421] p-6 shadow-2xl">
            <div className="text-base font-semibold text-white">Preparing your paper workspace</div>
            <PaperProcessingProgress stage={uploadStage} />
            {reviewPaperId !== null ? (
              <div role="alert" className="mt-5 rounded-lg border border-[#D2A64A]/30 bg-[#D2A64A]/10 p-4 text-sm text-[#B3AEA8]">
                <h3 className="font-semibold text-[#D2A64A]">Your workspace needs a review</h3>
                <p className="mt-2">We saved the extracted content, but could not verify the generated code. Check the evidence and validation report before using it. A full, text-readable PDF may give better results.</p>
                <Link href={`/papers/${reviewPaperId}`} className="mt-4 inline-block rounded bg-[#D4825E] px-3 py-2 font-semibold text-black">Review workspace</Link>
                <button type="button" onClick={() => setReviewPaperId(null)} className="mt-3 block text-xs underline">Back to uploads</button>
              </div>
            ) : <p className="mt-4 text-xs text-[#8D877C]">Keep this page open. Steps advance when the processing service reports progress; published paper exercises appear in the workspace.</p>}
          </div>
        </div>
      )}
    </div>
  );
}

export default function PapersListClient() {
  return (
    <Suspense fallback={<div className="bg-transparent min-h-screen text-white p-8">Loading...</div>}>
      <PapersContent />
    </Suspense>
  );
}
