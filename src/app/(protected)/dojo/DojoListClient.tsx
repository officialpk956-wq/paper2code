'use client';

import Link from 'next/link';
import { useEffect, useMemo, useState } from 'react';
import { apiGet, isLoggedIn } from '@/lib/api';
import { PROBLEMS } from '@/data/problems';
import { motion } from 'framer-motion';
import StaggerList from '@/components/StaggerList';
import { SlidingPill } from '@/components/anim/SlidingPill';

type ProblemRow = {
  id: number; slug: string; title: string;
  difficulty: 'Easy' | 'Medium' | 'Hard';
  topics: string[]; acceptance: string; solved: boolean;
};

// Matches GET /api/leaderboard's real response: {leaders: [{rank, user_id,
// name, points, xp_level, streak, problems_solved, avatar_url}]}
type LeaderboardEntry = {
  rank: number; user_id: number; name: string;
  points: number; xp_level: number; streak: number; problems_solved: number;
  avatar_url?: string | null;
};

// Matches GET /api/dojo/submissions rows: {problem_id, passed, created_at, ...}
type SubmissionRow = {
  problem_id: string; passed: boolean;
  [key: string]: unknown;
};

// Derived from the single source of truth in src/data/problems.ts —
// every listed row is a real, solvable problem by construction.
const INITIAL_PROBLEMS: ProblemRow[] = PROBLEMS.map((p, i) => ({
  id: i + 1,
  slug: p.slug,
  title: p.title,
  difficulty: p.difficulty,
  topics: p.topics,
  acceptance: p.acceptance,
  solved: false,
}));

const topicKey = (value: string) => value.toLowerCase().replace(/-/g, ' ').replace(/^transformer$/, 'transformers').replace(/^paper capstone$/, 'paper implementation');
const TOPIC_CHIPS = ['All', ...Array.from(new Map(PROBLEMS.flatMap(p => p.topics).map(t => [topicKey(t), t.replace(/-/g,' ')])).values())];
const QUICK_TOPICS = ['All','NumPy','Transformers','Computer Vision','Paper Implementation'];

const DIFF_TEXT: Record<ProblemRow['difficulty'], string> = {
  Easy: 'text-[#7DB37D]', Medium: 'text-[#D2A64A]', Hard: 'text-[#CF6F66]',
};


function useCountdown() {
  const [now, setNow] = useState<Date | null>(null);
  useEffect(() => {
    setNow(new Date());
    const t = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(t);
  }, []);
  if (!now) return '--:--:--';
  const end  = new Date(now); end.setHours(24, 0, 0, 0);
  const diff = Math.max(0, end.getTime() - now.getTime());
  const h = Math.floor(diff / 3_600_000);
  const m = Math.floor((diff % 3_600_000) / 60_000);
  const s = Math.floor((diff % 60_000) / 1000);
  return [h, m, s].map(n => String(n).padStart(2, '0')).join(':');
}

function fmtId(id: number) { return '#' + String(id).padStart(3, '0'); }

export default function DojoListClient() {
  const [tab,        setTab]        = useState<'problems' | 'leaderboard'>('problems');
  const [showFilters, setShowFilters] = useState(false);
  const [topic,      setTopic]      = useState('All');
  const [search,     setSearch]     = useState('');
  const [status,     setStatus]     = useState('All');
  const [difficulty, setDifficulty] = useState('All');
  const [board,      setBoard]      = useState<'Weekly' | 'All-time'>('Weekly');
  const countdown = useCountdown();

  const [problems, setProblems] = useState<ProblemRow[]>(INITIAL_PROBLEMS);
  const [leaderboard, setLeaderboard] = useState<LeaderboardEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  
  const [userProfile, setUserProfile] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (typeof window !== 'undefined') {
      const p = localStorage.getItem('user_profile');
      if (p) {
        try { setUserProfile(JSON.parse(p)); } catch (e) {}
      }
    }
    
    const fetchData = async () => {
      setError('');
      setLoading(true);
      try {
        // NOTE: leaderboard returns an OBJECT {leaders: [...]}, not an array,
        // and `category=all` would ILIKE-filter for the literal string "all".
        const [lbData, subData] = await Promise.all([
          apiGet<{ leaders: LeaderboardEntry[] }>('/api/leaderboard?limit=10').catch(() => null),
          isLoggedIn()
            ? apiGet<{ submissions: SubmissionRow[] }>('/api/dojo/submissions?limit=100').catch(() => null)
            : Promise.resolve(null),
        ]);

        setLeaderboard(lbData?.leaders ?? []);

        const rows = subData?.submissions ?? [];
        if (rows.length > 0) {
          const solvedSlugs = new Set(
            rows.filter(s => s.passed).map(s => s.problem_id)
          );

          setProblems(INITIAL_PROBLEMS.map(p => ({
            ...p,
            solved: solvedSlugs.has(p.slug),
          })));
        }
      } catch (err: unknown) {
        setError((err as Error).message || 'Failed to load data');
      } finally {
        setLoading(false);
      }
    };
    
    fetchData();
  }, []);

  const filtered = useMemo(() => problems.filter(p => {
    if (topic !== 'All' && !p.topics.some(t => topicKey(t) === topicKey(topic))) return false;
    if (search && ![p.title, ...p.topics].join(" ").toLowerCase().includes(search.toLowerCase())) return false;
    if (status === 'Solved'   && !p.solved) return false;
    if (status === 'Unsolved' &&  p.solved) return false;
    if (difficulty !== 'All'  && p.difficulty !== difficulty) return false;
    return true;
  }), [problems, topic, search, status, difficulty]);

  return (
    <div className="flex flex-col md:flex-row min-h-[calc(100dvh-56px)] md:h-[calc(100dvh-56px)] overflow-hidden bg-transparent text-white">
      {/* LEFT SIDEBAR */}
      <aside className="order-2 md:order-none flex w-full md:w-[240px] flex-shrink-0 flex-col gap-3 overflow-y-auto border-r border-[#2D2B28] bg-[#211F1C] p-4">
        {/* POTD */}
        <Link href="/dojo/ml-attention" className="block">
          <motion.div 
            className="rounded-xl border border-[#DC9674]/25 bg-[#2D2B27] p-4 hover:border-[#DC9674]/30 transition-colors h-full"
            transition={{ type: 'spring', stiffness: 400, damping: 25 }}
          >
            <div className="text-xs font-bold uppercase tracking-[0.12em] text-[#DC9674]">Problem of the Day</div>
            <div className="mt-1 text-sm font-semibold text-white">Scaled Dot-Product Attention</div>
            <div className="mt-3 flex items-center justify-between">
              <span className="rounded-md bg-[#CF6F66]/12 px-2 py-0.5 text-xs font-semibold text-[#CF6F66]">Hard</span>
              <span className="font-mono text-xs text-[#DC9674]">{countdown}</span>
            </div>
          </motion.div>
        </Link>

        {/* PROGRESS — real counts derived from submission history */}
        <div className="rounded-xl border border-[#45413A] bg-[#282622] p-4">
          <div className="mb-3 text-[12px] font-semibold text-white">Your Progress</div>
          <div className="grid grid-cols-3 gap-2">
            {(['Easy', 'Medium', 'Hard'] as const).map(level => {
              const color = level === 'Easy' ? 'text-[#7DB37D]' : level === 'Medium' ? 'text-[#D2A64A]' : 'text-[#CF6F66]';
              const n = problems.filter(p => p.difficulty === level && p.solved).length;
              return (
                <div key={level} className="rounded-lg border border-[#2D2B28] bg-transparent p-2 text-center">
                  <div className={'text-xl font-bold ' + color}>{n}</div>
                  <div className="mt-0.5 text-xs text-[#BDB7AE]">{level}</div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="mt-auto flex gap-2 pt-4">
          {(['problems', 'leaderboard'] as const).map(t => (
            <button key={t} type="button" onClick={() => setTab(t)}
              className={'flex-1 rounded-lg px-4 py-2 text-xs ' +
                (tab === t
                  ? 'bg-[#DC9674] font-semibold text-black'
                  : 'border border-[#45413A] bg-[#282622] text-[#BDB7AE] hover:text-white')}>
              {t === 'problems' ? 'Problems' : 'Leaderboard'}
            </button>
          ))}
        </div>
      </aside>

      {/* MAIN */}
      <main className="order-1 md:order-none flex flex-1 min-w-0 min-h-[600px] md:min-h-0 flex-col overflow-hidden relative">
        {error && (
          <div className="bg-[#CF6F66]/10 border-b border-[#CF6F66]/20 px-8 py-2 text-xs text-[#CF6F66] flex justify-center">
            Could not load data, retrying… ({error})
          </div>
        )}
        {tab === 'problems' ? (
          <>
            {/* Topic chips */}
            <div className="order-2 flex flex-wrap shrink-0 gap-2 border-b border-[#2D2B28] px-5 py-3">
              {QUICK_TOPICS.map(t => (
                <button key={t} type="button" onClick={() => setTopic(t)}
                  className={'rounded min-h-10 px-3 py-1 text-xs transition-colors ' +
                    (topicKey(topic) === topicKey(t)
                      ? 'bg-[#DC9674] font-semibold text-black'
                      : 'border border-[#45413A] bg-[#282622] text-[#BDB7AE] hover:text-white')}>
                  {t}
                </button>
              ))}
              <button type="button" aria-expanded={showFilters} onClick={()=>setShowFilters(v=>!v)} className="rounded border border-[#45413A] px-3 min-h-10 text-sm">{showFilters?'Fewer filters':'All topics'}</button>
              {showFilters && <label className="flex items-center gap-2 text-sm">Topic<select aria-label="Topic" value={topicKey(topic)} onChange={e=>setTopic(e.target.value)} className="rounded bg-[#282622] border border-[#45413A] p-2">{TOPIC_CHIPS.map(t=><option key={topicKey(t)} value={topicKey(t)}>{t}</option>)}</select></label>}
              <button type="button" onClick={()=>{setTopic('All');setSearch('');setStatus('All');setDifficulty('All');}} className="px-3 min-h-10 text-sm">Clear filters</button>
            </div>

            {/* Filter bar */}
            <div className="order-1 flex flex-wrap shrink-0 items-center gap-3 border-b border-[#2D2B28] px-5 py-3">
              <input value={search} onChange={e => setSearch(e.target.value)} aria-label="Search problems" placeholder="Search problems..."
                className="w-full sm:w-[220px] rounded-lg border border-[#45413A] bg-[#282622] px-3 py-2 text-sm text-white placeholder:text-[#BDB7AE] outline-none focus:border-[#DC9674]" />
              <select aria-label="Completion status" value={status} onChange={e => setStatus(e.target.value)}
                className="w-[120px] rounded-lg border border-[#45413A] bg-[#282622] px-3 py-2 text-sm text-white outline-none">
                <option value="All">All Status</option>
                <option>Solved</option><option>Unsolved</option>
              </select>
              <select aria-label="Difficulty" value={difficulty} onChange={e => setDifficulty(e.target.value)}
                className="w-[120px] rounded-lg border border-[#45413A] bg-[#282622] px-3 py-2 text-sm text-white outline-none">
                <option value="All">All</option>
                <option>Easy</option><option>Medium</option><option>Hard</option>
              </select>
              <div className="ml-auto text-[12px] text-[#BDB7AE]">{filtered.length} problems</div>
            </div>

            {/* Table */}
            <div className="order-3 flex-1 overflow-y-auto">
              <div className="sticky top-0 z-10 flex h-10 items-center border-b border-[#2D2B28] bg-[#211F1C] px-4 text-xs font-semibold uppercase tracking-[0.08em] text-[#BDB7AE]">
                <div className="w-7 flex-shrink-0"></div>
                <div className="min-w-0 flex-1"># Title</div>
                <div className="w-[68px] flex-shrink-0 text-right">Difficulty</div>
                <div className="hidden sm:block w-[60px] flex-shrink-0 text-right">Accept.</div>
              </div>
              {/* Filtered rows change after the list has entered the viewport.
                  A one-shot StaggerList leaves replacement rows at opacity 0. */}
              <div>
                {filtered.map((p) => {
                  const Row = (
                    <motion.div 
                      className="flex items-center border-b border-[#2D2B28]/60 px-4 py-2.5 hover:bg-[#282622] cursor-pointer min-h-[52px]"
                      transition={{ type: 'spring', stiffness: 400, damping: 25 }}
                    >
                      <div className="w-7 flex-shrink-0">
                        <span className="inline-block h-2 w-2 rounded-full"
                          style={{ background: p.solved ? '#7DB37D' : '#45413A' }} />
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="flex-shrink-0 text-xs text-[#BDB7AE]">{fmtId(p.id)}</span>
                          <span className="break-words text-sm font-semibold text-white">{p.title}</span>
                        </div>
                        <div className="mt-1 flex flex-wrap gap-1">
                          {p.topics.slice(0, 2).map(t => (
                            <span key={t} className="rounded bg-[#2D2B28] px-1.5 py-px text-xs text-[#BDB7AE]">{t}</span>
                          ))}
                        </div>
                      </div>
                      <div className={'w-[68px] flex-shrink-0 text-right text-[12px] font-semibold ' + DIFF_TEXT[p.difficulty]}>{p.difficulty}</div>
                      <div className="hidden sm:block w-[60px] flex-shrink-0 text-right text-xs text-[#BDB7AE]">{p.acceptance}</div>
                    </motion.div>
                  );
                  // Entrance runs on mount (not in-view), so rows that appear after a filter change still show.
                  return (
                    <motion.div key={p.slug} initial={false}>
                      <Link href={`/dojo/${p.slug}`} className="block">{Row}</Link>
                    </motion.div>
                  );
                })}
                {filtered.length === 0 && (
                  <div className="py-20 text-center text-[#BDB7AE] border border-[#45413A] border-dashed rounded-xl mx-4 mt-4">
                    No problems match your filters.
                  </div>
                )}
              </div>
            </div>
          </>
        ) : (
          <div className="flex flex-1 flex-col overflow-hidden">
            <div className="flex items-center justify-between border-b border-[#2D2B28] px-5 py-4">
              <h2 className="text-[18px] font-bold text-white">Leaderboard</h2>
              <div className="rounded-lg border border-[#45413A] bg-[#282622] p-1">
                <div className="relative grid grid-cols-2">
                  <SlidingPill index={board === 'Weekly' ? 0 : 1} count={2} className="rounded-md bg-[#DC9674]" />
                  {(['Weekly', 'All-time'] as const).map(b => (
                    <button key={b} type="button" onClick={() => setBoard(b)}
                      className={'relative z-10 rounded-md px-3 py-1 text-xs ' +
                        (board === b ? 'font-semibold text-black' : 'text-[#BDB7AE] hover:text-white')}>
                      {b}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            <div className="flex-1 overflow-y-auto">
              <div className="sticky top-0 z-10 flex h-10 items-center border-b border-[#2D2B28] bg-[#211F1C] px-5 text-xs font-semibold uppercase tracking-[0.08em] text-[#BDB7AE]">
                <div className="w-16">Rank</div><div className="flex-1">User</div>
                <div className="w-24">Solved</div><div className="w-24">XP</div><div className="w-24">Streak</div>
              </div>
              
              {loading && leaderboard.length === 0 ? (
                <div className="p-4 space-y-4">
                  {[1, 2, 3, 4, 5].map(i => (
                    <div key={i} className="flex h-[40px] items-center border border-[#2D2B28] bg-[#282622] animate-pulse rounded px-5">
                      <div className="w-16 h-4 bg-[#45413A] rounded"></div>
                      <div className="flex flex-1 items-center gap-3">
                        <div className="w-8 h-8 bg-[#45413A] rounded-full"></div>
                        <div className="w-32 h-4 bg-[#45413A] rounded"></div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : leaderboard.length === 0 ? (
                <div className="p-8 text-center text-[#BDB7AE] text-sm">
                  No leaderboard data available.
                </div>
              ) : (
              <StaggerList delay={0}>
                {leaderboard.map(row => {
                  const isYou = typeof userProfile?.name === 'string' && row.name === userProfile.name;
                  return (
                    <div key={row.rank}
                      className={'flex h-[56px] items-center border-b border-[#2D2B28]/60 px-5 ' +
                        (isYou ? 'bg-[#DC9674]/10' : 'hover:bg-[#282622]')}>
                      <div className="w-16 text-sm font-semibold text-white">#{row.rank}</div>
                      <div className="flex flex-1 items-center gap-3">
                        <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#2D2B28] text-xs font-bold text-white">
                          {row.name ? row.name.charAt(0).toUpperCase() : '?'}
                        </div>
                        <span className={'text-sm ' + (isYou ? 'font-semibold text-[#DC9674]' : 'text-white')}>
                          {isYou ? 'You' : row.name}
                        </span>
                      </div>
                      <div className="w-24 text-sm text-white">{row.problems_solved}</div>
                      <div className="w-24 text-sm text-[#DC9674]">{row.points?.toLocaleString()}</div>
                      <div className="w-24 text-sm text-[#D2A64A]">{row.streak}</div>
                    </div>
                  );
                })}
              </StaggerList>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
