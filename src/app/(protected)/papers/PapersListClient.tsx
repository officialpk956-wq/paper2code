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

type PapersResponse = { papers?: Paper[]; pagination?: { next_skip: number | null } };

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
    case 'Expert': return '#DC9674';
    default: return '#BDB7AE';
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
      className="border border-[#45413A] rounded-xl bg-[#282622] mb-3 overflow-hidden"
      transition={{ type: 'spring', stiffness: 400, damping: 25 }}
    >
      <div 
        className="p-4 flex gap-2 sm:gap-4 cursor-pointer hover:bg-[#282622] transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        <div className="hidden sm:block w-8 text-[#BDB7AE] font-mono text-[12px] font-medium pt-0.5">#{paper.rank}</div>
        <div className="flex-1 min-w-0">
          <div className="flex flex-col sm:flex-row items-start justify-between gap-2">
            {href ? (
              <Link href={href} className="text-[15px] font-bold text-white hover:text-[#DC9674] transition-colors" onClick={(e) => e.stopPropagation()}>
                {paper.title}
              </Link>
            ) : (
              <div className="text-[15px] font-bold text-white">{paper.title}</div>
            )}
            <div className="flex flex-wrap items-center gap-2 sm:flex-shrink-0 sm:ml-4">
              {hasTrack && (
                <Link
                  href={`/papers/${paper.slug}#paper-questions`}
                  onClick={(e) => e.stopPropagation()}
                  title={paper.rank <= 20 ? "Five graded Python coding exercises" : "Practice paper-specific exercises"}
                  className="flex items-center gap-1 text-xs px-2 py-0.5 rounded-md font-medium bg-[#DC9674]/15 text-[#DC9674] hover:bg-[#DC9674]/25 transition-colors"
                >
                  
                  Reconstruct
                </Link>
              )}
              {paper.year && <span className="text-xs text-[#BDB7AE]">{paper.year}</span>}
              {paper.difficulty && (
                <span className="text-xs px-2 py-0.5 rounded-md font-medium" style={{ backgroundColor: `${getDifficultyColor(paper.difficulty)}20`, color: getDifficultyColor(paper.difficulty) }}>
                  {paper.difficulty}
                </span>
              )}
              <button type="button" aria-label={expanded ? "Collapse paper details" : "Expand paper details"} aria-expanded={expanded} onClick={e => { e.stopPropagation(); setExpanded(v => !v); }} className="p-2 text-[#BDB7AE]"><Icon name={expanded ? "chevron-down" : "chevron-right"} size={16} /></button>
            </div>
          </div>
          {paper.authors && <div className="text-[12px] text-[#BDB7AE] mt-1">{paper.authors}</div>}
          {paper.whyImportant && (
            <div className="text-[12px] text-[#BDB7AE] mt-2 line-clamp-2 leading-relaxed">
              {paper.whyImportant}
            </div>
          )}
        </div>
      </div>
      
      {expanded && (
        <div className="border-t border-[#45413A] bg-transparent p-4 text-[12px] space-y-3">
          {paper.conceptsIntroduced && (
            <div>
              <span className="text-[#DC9674] font-medium">Concepts:</span> <span className="text-[#BDB7AE]">{paper.conceptsIntroduced}</span>
            </div>
          )}
          {paper.architecturesIntroduced && (
            <div>
              <span className="text-[#DC9674] font-medium">Architectures:</span> <span className="text-[#BDB7AE]">{paper.architecturesIntroduced}</span>
            </div>
          )}
          {paper.industryImpact && (
            <div>
              <span className="text-[#DC9674] font-medium">Industry Impact:</span> <span className="text-[#BDB7AE]">{paper.industryImpact}</span>
            </div>
          )}
          {paper.builtUponBy && (
            <div>
              <span className="text-[#DC9674] font-medium">Built Upon By:</span> <span className="text-[#BDB7AE]">{paper.builtUponBy}</span>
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
                     <Link key={a.slug} href={`/architectures/${a.slug}`} className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-[#2D2B28] border border-[#38523E] rounded-md text-xs text-[#DC9674] font-medium hover:bg-[#45413A]">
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
                <Link key="dojo" href={`/dojo/${dojoSlug}`} className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-[#2D2B28] border border-[#38523E] rounded-md text-xs text-[#DC9674] font-medium hover:bg-[#45413A]">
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
  useEffect(() => { setActiveTab(initTab); }, [initTab]);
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
      const all = Array.isArray(data?.papers) ? [...data.papers] : [];
      let next = data?.pagination?.next_skip;
      let previous = 0;
      while (typeof next === 'number' && next > previous) {
        previous = next;
        const page = await apiGet<PapersResponse>(`/api/papers?skip=${next}`);
        if (Array.isArray(page?.papers)) all.push(...page.papers);
        next = page?.pagination?.next_skip;
      }
      setPapers([...new Map(all.map(paper => [paper.id, paper])).values()]);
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
        <div className="flex flex-wrap items-center gap-4">
          <div className="text-[20px] font-bold text-white">Research Hub</div>
          <div className="bg-[#282622] border border-[#45413A] rounded-lg p-1">
            <div className="relative grid grid-cols-2">
              <SlidingPill index={activeTab === 'Library' ? 0 : 1} count={2} className="rounded-md bg-[#DC9674]" />
              <button
                onClick={() => setActiveTab('Library')}
                className={`relative z-10 px-4 py-1.5 text-[12px] font-medium rounded-md transition-colors ${activeTab === 'Library' ? 'text-black' : 'text-[#BDB7AE] hover:text-white'}`}
              >
                Golden Library
              </button>
              <button
                onClick={() => setActiveTab('Workspace')}
                className={`relative z-10 px-4 py-1.5 text-[12px] font-medium rounded-md transition-colors ${activeTab === 'Workspace' ? 'text-black' : 'text-[#BDB7AE] hover:text-white'}`}
              >
                My Workspace
              </button>
            </div>
          </div>
        </div>
        <div className="flex-1" />
        <div aria-label="Paper tools" className="flex gap-3 text-xs text-[#BDB7AE]">
          <Link href="/extract-code" className="hover:text-white">Extract code</Link>
          <Link href="/model-viz" className="hover:text-white">Visualize a model</Link>
        </div>
        <input type="search" aria-label="Search papers" placeholder="Search papers..." value={search} onChange={e => setSearch(e.target.value)}
          className="w-full sm:w-[240px] bg-[#282622] border border-[#45413A] rounded-lg px-3 py-2 text-sm text-white placeholder:text-[#BDB7AE] focus:outline-none focus:border-[#DC9674]/40" />
      </div>

      {error && !uploadFailure && activeTab === 'Workspace' && (
        <div className="bg-[#CF6F66]/10 border-b border-[#CF6F66]/20 px-8 py-2 text-xs text-[#CF6F66] flex justify-center">
          {error}
        </div>
      )}

      {/* BODY */}
      <div className="flex flex-1 overflow-hidden">
        {activeTab === 'Library' ? (
          <div className="flex-1 overflow-y-auto p-4 sm:p-6 max-w-4xl mx-auto w-full">
            {groupedPapers.length === 0 && <p role="status" className="py-12 text-center text-[#BDB7AE]">No papers match “{search}”. Try another title, author or topic.</p>}
            {groupedPapers.map(([sectionName, sectionPapers]) => (
              <div key={sectionName} className="mb-10">
                <div className="flex items-baseline justify-between border-b border-[#45413A] pb-2 mb-4">
                  <h2 className="text-[18px] font-bold text-[#DC9674]">{sectionName}</h2>
                  <span className="text-[12px] font-medium text-[#BDB7AE]">{sectionPapers.length} papers</span>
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
          <div className="flex flex-1 flex-col lg:flex-row gap-6 p-4 sm:p-6 overflow-auto w-full">
            {/* UPLOAD */}
            <div className="w-full lg:w-[340px] flex-shrink-0">
              <input type="file" accept=".pdf" ref={fileInputRef} className="hidden" onChange={handleFileChange} />
              
              <div onClick={handleUploadClick} role="button" tabIndex={0}
                onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') handleUploadClick(); }}
                aria-disabled={!termsAccepted || uploading}
                className="border-2 border-dashed border-[#DC9674]/35 rounded-2xl bg-[#211F1C] min-h-[220px] flex flex-col items-center justify-center gap-4 p-8 cursor-pointer hover:border-[#DC9674]/30 hover:bg-[#DC9674]/3 transition-all">
                <Icon name="upload" className="text-[#DC9674]" size={28} />
                <div className="text-[15px] font-semibold text-white">Drop your PDF here</div>
                <div className="text-[12px] text-[#BDB7AE] -mt-2">or click to browse (arXiv PDFs supported)</div>
                <button type="button" disabled={!termsAccepted || uploading} className="bg-[#DC9674] disabled:opacity-40 disabled:cursor-not-allowed text-black rounded-lg px-5 py-2.5 text-sm font-semibold mt-2 hover:bg-[#E8A98C]">
                  Browse Files
                </button>
                <div className="text-xs text-[#BDB7AE] mt-1">PDF files up to 20 MB</div>
              </div>

              <label className="flex items-start gap-2 mt-4 text-xs text-[#BDB7AE] cursor-pointer">
                <input
                  type="checkbox"
                  checked={termsAccepted}
                  onChange={(event) => { setTermsAccepted(event.target.checked); if (event.target.checked) setError(''); }}
                  className="mt-0.5 accent-[#DC9674]"
                />
                <span>I accept the <Link href="/terms" className="text-[#DC9674] hover:underline">Terms of Service</Link>.</span>
              </label>

              {!uploading && uploadFailure && (
                <div role="alert" className="mt-4 rounded-xl border border-[#CF6F66]/30 bg-[#CF6F66]/10 p-4 text-sm">
                  <h3 className="font-semibold text-[#CF6F66]">{uploadFailure.title}</h3>
                  <p className="mt-2 text-[#BDB7AE]">{uploadFailure.advice}</p>
                  <details className="mt-3 text-xs text-[#8D877C]"><summary>Technical details</summary><p className="mt-2 break-words">{error}</p></details>
                  <div className="mt-4 flex flex-wrap gap-3">
                    {retryFile && <button type="button" onClick={() => startUpload(retryFile)} className="rounded-lg border border-[#DC9674]/40 px-3 py-2 text-[#DC9674]">Retry upload</button>}
                    <button type="button" onClick={handleUploadClick} className="rounded-lg border border-[#45413A] px-3 py-2 text-white">Choose another PDF</button>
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
                <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
                  {[1, 2, 3].map(i => (
                    <div key={i} className="bg-[#282622] border border-[#45413A] rounded-xl p-4 h-[140px] animate-pulse">
                      <div className="h-1 bg-[#45413A] rounded-full mb-3 w-1/4" />
                      <div className="h-4 bg-[#45413A] rounded mb-2" />
                      <div className="h-4 bg-[#45413A] rounded mb-4 w-3/4" />
                      <div className="h-3 bg-[#45413A] rounded w-1/2" />
                    </div>
                  ))}
                </div>
              ) : visiblePapers.length === 0 ? (
                <div className="flex flex-col items-center justify-center h-[300px] border border-dashed border-[#45413A] rounded-xl bg-[#282622]">
                  <div className="text-[#BDB7AE] text-sm mb-2">{error ? 'Unable to load your papers' : query ? `No papers match “${search}”.` : 'No papers yet'}</div>
                  {error && <button type="button" onClick={fetchPapers} className="p2c-button p2c-button-secondary">Try again</button>}
                  {!error && !isUserLoggedIn && (
                    <button className="text-[#DC9674] hover:underline text-sm font-semibold" onClick={() => (window as Window & typeof globalThis & { showAuthModal?: () => void }).showAuthModal?.()}>
                      Sign up to upload your first paper
                    </button>
                  )}
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
                  {visiblePapers.map(p => (
                    <Link key={p.id} href={`/papers/${p.id}`}
                      className="bg-[#282622] border border-[#45413A] rounded-xl p-4 cursor-pointer hover:border-[#DC9674]/30 transition-colors flex flex-col h-full">
                      <div className="h-1 rounded-full mb-3" style={{ backgroundColor: p.color || '#DC9674' }} />
                      <div className="text-[12px] font-semibold text-white leading-snug line-clamp-2">{p.title}</div>
                      <div className="text-xs text-[#BDB7AE] mt-1">{p.authors || 'Unknown Author'}</div>
                      <div className="flex gap-2 mt-3 flex-wrap">
                        {(p.topics || []).map(t => (
                          <span key={t} className="bg-[#2D2B28] text-[#BDB7AE] text-xs px-2 py-0.5 rounded-md">{t}</span>
                        ))}
                      </div>
                      <div className="mt-auto pt-4 flex justify-between items-center">
                        <span className={p.status?.toLowerCase() === 'ready'
                          ? 'text-xs font-semibold px-2 py-0.5 rounded bg-[#7DB37D]/12 text-[#7DB37D]'
                          : 'text-xs font-semibold px-2 py-0.5 rounded bg-[#D2A64A]/12 text-[#D2A64A]'}>
                          {p.status}
                        </span>
                        <span className="text-[#DC9674] text-xs font-semibold hover:underline">Open →</span>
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
          <div className="w-full max-w-md rounded-2xl border border-[#45413A] bg-[#282622] p-6 shadow-2xl">
            <div className="text-base font-semibold text-white">Preparing your paper workspace</div>
            <PaperProcessingProgress stage={uploadStage} />
            {reviewPaperId !== null ? (
              <div role="alert" className="mt-5 rounded-lg border border-[#D2A64A]/30 bg-[#D2A64A]/10 p-4 text-sm text-[#BDB7AE]">
                <h3 className="font-semibold text-[#D2A64A]">Your workspace needs a review</h3>
                <p className="mt-2">We saved the extracted content, but could not verify the generated code. Check the evidence and validation report before using it. A full, text-readable PDF may give better results.</p>
                <Link href={`/papers/${reviewPaperId}`} className="mt-4 inline-block rounded bg-[#DC9674] px-3 py-2 font-semibold text-black">Review workspace</Link>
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
