'use client';

import { useState, useEffect } from 'react';
import { apiGet, apiPost } from '@/lib/api';
import { FadeIn } from '@/components/FadeIn';
import { z } from 'zod';
import { Icon } from '@/components/ui/Icon';
import { Spinner } from '@/components/ui/Spinner';

type MutationDef = {
  label: string;
  icon: string;
  description: string;
  category: string;
};

type Metrics = {
  flops_score: number;
  params: number;
  depth: number;
  memory_mb: number;
};

type LabResponse = {
  before: { graph: string; metrics: Metrics };
  after: { graph: string; metrics: Metrics };
  diff: Record<string, string>;
};

// Keep the backend's units: wall-clock hours, USD, estimated total GB, and steps.
const trainingEstimateSchema = z.object({
  training_hours: z.number().finite().nonnegative(),
  compute_cost_usd: z.number().finite().nonnegative(),
  gpu_memory_gb: z.number().finite().nonnegative(),
  steps_total: z.number().int().positive(),
});
type TrainingEstimate = z.infer<typeof trainingEstimateSchema>;

const ARCHITECTURES = ['ResNet', 'Transformer', 'ViT', 'U-Net'];
const GPU_TYPES = ['A100', 'H100', 'V100', 'T4', 'RTX4090'];

export default function LabsClient() {
  // Global state
  const [architecture, setArchitecture] = useState('ResNet');
  const [error, setError] = useState('');

  // Mutations state
  const [mutationsDef, setMutationsDef] = useState<Record<string, MutationDef>>({});
  const [selectedMutations, setSelectedMutations] = useState<string[]>([]);
  const [labLoading, setLabLoading] = useState(false);
  const [labResult, setLabResult] = useState<LabResponse | null>(null);

  // Estimator state
  const [datasetSize, setDatasetSize] = useState(1000000);
  const [batchSize, setBatchSize] = useState(256);
  const [gpuType, setGpuType] = useState('A100');
  const [mixedPrecision, setMixedPrecision] = useState(true);
  const [gradientCheckpointing, setGradientCheckpointing] = useState(false);
  const [estimatorLoading, setEstimatorLoading] = useState(false);
  const [estimateResult, setEstimateResult] = useState<TrainingEstimate | null>(null);

  useEffect(() => {
    const fetchMutations = async () => {
      try {
        const res = await apiGet<{ mutations: Record<string, MutationDef> }>('/api/lab/mutations');
        setMutationsDef(res.mutations || {});
      } catch (err) {
        setError(err instanceof Error && err.message ? err.message : 'Failed to load mutations');
      }
    };
    fetchMutations();
  }, []);

  const toggleMutation = (key: string) => {
    setSelectedMutations(prev =>
      prev.includes(key) ? prev.filter(k => k !== key) : [...prev, key]
    );
  };

  const applyMutations = async () => {
    if (selectedMutations.length === 0) return;
    setLabLoading(true);
    setError('');
    setLabResult(null);
    try {
      const res = await apiPost<LabResponse>('/api/lab/mutations', {
        architecture,
        mutations: selectedMutations.map(type => ({ type })),
        config: {},
      });
      setLabResult(res);
    } catch (err) {
      setError(err instanceof Error && err.message ? err.message : 'Failed to apply mutations');
    } finally {
      setLabLoading(false);
    }
  };

  const runEstimator = async () => {
    setEstimateResult(null);
    if (!Number.isSafeInteger(datasetSize) || datasetSize <= 0 ||
        !Number.isSafeInteger(batchSize) || batchSize <= 0) {
      setError('Dataset size and batch size must be positive whole numbers.');
      return;
    }
    setEstimatorLoading(true);
    setError('');
    try {
      const res = await apiPost<unknown>('/api/training-estimator', {
        architecture,
        dataset_size: datasetSize,
        batch_size: batchSize,
        gpu_type: gpuType,
        epochs: 10,
        mixed_precision: mixedPrecision,
        gradient_checkpointing: gradientCheckpointing,
      });
      const parsed = trainingEstimateSchema.safeParse(res);
      if (!parsed.success) throw new Error('The estimator returned an invalid response. Please try again.');
      setEstimateResult(parsed.data);
    } catch (err) {
      setError(err instanceof Error && err.message ? err.message : 'Failed to run estimator');
    } finally {
      setEstimatorLoading(false);
    }
  };

  const renderMetricDelta = (before: number, after: number, isLowerBetter = false) => {
    if (before === after) return <div className="flex items-center gap-1 text-[#787269]">0%</div>;
    const diff = after - before;
    const pct = (diff / before) * 100;
    const isImprovement = isLowerBetter ? diff < 0 : diff > 0;
    const colorClass = isImprovement ? 'text-[#7DB37D]' : 'text-[#CF6F66]';
    return (
      <div className={`flex items-center gap-1 ${colorClass}`}>
        <Icon name={diff > 0 ? 'arrow-up' : 'arrow-down'} size={14} />
        {Math.abs(pct).toFixed(1)}%
      </div>
    );
  };

  const groupedMutations = Object.entries(mutationsDef).reduce((acc, [key, def]) => {
    if (!acc[def.category]) acc[def.category] = [];
    acc[def.category].push({ key, ...def });
    return acc;
  }, {} as Record<string, ({ key: string } & MutationDef)[]>);

  const inp = "w-full bg-[#262421] border border-[#383530] rounded-lg px-3 py-2 text-sm text-white outline-none focus:border-[#D4825E] transition-colors";
  const selectInp = "bg-[#262421] border border-[#383530] rounded-lg px-3 py-2 text-sm text-white outline-none focus:border-[#D4825E] transition-colors appearance-none";

  return (
    <div className="min-h-screen bg-transparent text-white pb-24">
      {/* HEADER */}
      <div className="border-b border-[#2D2B28] bg-[#211F1C] px-8 py-6">
        <h1 className="text-[26px] font-bold text-white">Interactive Architecture Labs</h1>
        <p className="mt-1 text-[13px] text-[#787269]">
          Mutate architectures and see the impact on compute, memory, and training costs in real-time.
        </p>
      </div>

      <div className="mx-auto max-w-6xl px-8 py-8 space-y-12">
        {error && (
          <div className="flex items-center gap-3 rounded-xl border border-[#CF6F66]/20 bg-[#CF6F66]/10 p-4 text-sm text-[#CF6F66]">
            
            {error}
          </div>
        )}

        {/* Global Architecture Selector */}
        <div className="flex items-center gap-4">
          <span className="text-sm font-semibold text-[#B3AEA8]">Base Architecture:</span>
          <div className="flex gap-2">
            {ARCHITECTURES.map(arch => (
              <button key={arch} onClick={() => { setArchitecture(arch); setLabResult(null); setEstimateResult(null); }}
                className={`rounded-lg px-4 py-2 text-sm transition-colors ${
                  architecture === arch ? 'bg-[#D4825E] text-black font-semibold' : 'bg-[#262421] border border-[#383530] text-[#B3AEA8] hover:border-[#D4825E]/40 hover:text-white'
                }`}>
                {arch}
              </button>
            ))}
          </div>
        </div>

        {/* SECTION: ARCHITECTURE MUTATOR */}
        <section className="space-y-6">
          <div className="border-b border-[#2D2B28] pb-4">
            <h2 className="text-xl font-bold flex items-center gap-2">Architecture Mutator</h2>
            <p className="text-sm text-[#B3AEA8] mt-1">Select structural changes to apply to {architecture}.</p>
          </div>

          {Object.keys(mutationsDef).length === 0 ? (
            <div className="py-8 flex justify-center"><Spinner className="text-[#787269]" /></div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {Object.entries(groupedMutations).map(([category, items]) => (
                <div key={category} className="space-y-3">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#787269]">{category}</div>
                  <div className="flex flex-col gap-2">
                    {items.map(item => {
                      const active = selectedMutations.includes(item.key);
                      return (
                        <button key={item.key} onClick={() => toggleMutation(item.key)}
                          className={`flex flex-col items-start p-3 rounded-xl border text-left transition-all ${
                            active ? 'bg-[#D4825E]/10 border-[#D4825E]/50' : 'bg-[#262421] border-[#383530] hover:border-[#433F3A]'
                          }`}>
                          <div className={`text-sm font-semibold ${active ? 'text-[#D4825E]' : 'text-white'}`}>
                            {item.label}
                          </div>
                          <div className={`text-xs mt-1 ${active ? 'text-[#D4825E]/70' : 'text-[#787269]'}`}>
                            {item.description}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="flex justify-end">
            <button onClick={applyMutations} disabled={labLoading || selectedMutations.length === 0}
              className="flex items-center gap-2 rounded-xl bg-[#D4825E] px-6 py-2.5 text-sm font-bold text-black transition-colors hover:bg-[#E8A98C] disabled:opacity-50">
              {labLoading ? <Spinner size={16} /> : null}
              Apply Mutations & Analyze
            </button>
          </div>

          {labResult && (
            <FadeIn>
              <div className="mt-8 rounded-2xl border border-[#383530] bg-[#211F1C] overflow-hidden">
                <table className="w-full text-sm text-left">
                  <thead className="bg-[#262421] text-[#B3AEA8] text-xs uppercase tracking-wider">
                    <tr>
                      <th className="px-6 py-4 font-semibold border-b border-[#383530]">Metric</th>
                      <th className="px-6 py-4 font-semibold border-b border-[#383530]">Baseline</th>
                      <th className="px-6 py-4 font-semibold border-b border-[#383530]">Mutated</th>
                      <th className="px-6 py-4 font-semibold border-b border-[#383530]">Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#2D2B28]">
                    <tr className="hover:bg-[#262421]/50 transition-colors">
                      <td className="px-6 py-4 text-white font-medium">Parameters</td>
                      <td className="px-6 py-4 text-[#B3AEA8]">{(labResult.before.metrics.params / 1e6).toFixed(1)}M</td>
                      <td className="px-6 py-4 text-white">{(labResult.after.metrics.params / 1e6).toFixed(1)}M</td>
                      <td className="px-6 py-4">{renderMetricDelta(labResult.before.metrics.params, labResult.after.metrics.params, true)}</td>
                    </tr>
                    <tr className="hover:bg-[#262421]/50 transition-colors">
                      <td className="px-6 py-4 text-white font-medium">FLOPs Score</td>
                      <td className="px-6 py-4 text-[#B3AEA8]">{labResult.before.metrics.flops_score.toFixed(1)}</td>
                      <td className="px-6 py-4 text-white">{labResult.after.metrics.flops_score.toFixed(1)}</td>
                      <td className="px-6 py-4">{renderMetricDelta(labResult.before.metrics.flops_score, labResult.after.metrics.flops_score, true)}</td>
                    </tr>
                    {/* The backend reports 0 when it has no activation-memory estimate for a graph; a "0 MB" row would be a made-up number. */}
                    {(labResult.before.metrics.memory_mb > 0 || labResult.after.metrics.memory_mb > 0) && (
                      <tr className="hover:bg-[#262421]/50 transition-colors">
                        <td className="px-6 py-4 text-white font-medium">Activation Memory</td>
                        <td className="px-6 py-4 text-[#B3AEA8]">{labResult.before.metrics.memory_mb.toFixed(1)} MB</td>
                        <td className="px-6 py-4 text-white">{labResult.after.metrics.memory_mb.toFixed(1)} MB</td>
                        <td className="px-6 py-4">{renderMetricDelta(labResult.before.metrics.memory_mb, labResult.after.metrics.memory_mb, true)}</td>
                      </tr>
                    )}
                    <tr className="hover:bg-[#262421]/50 transition-colors">
                      <td className="px-6 py-4 text-white font-medium">Network Depth</td>
                      <td className="px-6 py-4 text-[#B3AEA8]">{labResult.before.metrics.depth}</td>
                      <td className="px-6 py-4 text-white">{labResult.after.metrics.depth}</td>
                      <td className="px-6 py-4">{renderMetricDelta(labResult.before.metrics.depth, labResult.after.metrics.depth, false)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </FadeIn>
          )}
        </section>

        {/* SECTION: TRAINING COST ESTIMATOR */}
        <section className="space-y-6 pt-12 border-t border-[#2D2B28]">
          <div className="border-b border-[#2D2B28] pb-4">
            <h2 className="text-xl font-bold flex items-center gap-2">Training Cost Estimator</h2>
            <p className="text-sm text-[#B3AEA8] mt-1">Estimate wall-clock time and cost for training {architecture} for 10 epochs. Planning estimates, not measured performance; allow ±30–50% uncertainty. VRAM includes weights, Adam state, and activations.</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            <div className="space-y-2">
              <label className="text-xs font-semibold text-[#B3AEA8] uppercase tracking-wider">Dataset Size</label>
              <input type="number" className={inp} value={datasetSize} onChange={e => setDatasetSize(Number(e.target.value))} min={1} />
            </div>
            <div className="space-y-2">
              <label className="text-xs font-semibold text-[#B3AEA8] uppercase tracking-wider">Batch Size</label>
              <input type="number" className={inp} value={batchSize} onChange={e => setBatchSize(Number(e.target.value))} min={1} />
            </div>
            <div className="space-y-2">
              <label className="text-xs font-semibold text-[#B3AEA8] uppercase tracking-wider">GPU Instance</label>
              <div className="relative">
                <select className={`${selectInp} w-full`} value={gpuType} onChange={e => setGpuType(e.target.value)}>
                  {GPU_TYPES.map(g => <option key={g} value={g}>{g}</option>)}
                </select>
                <div className="pointer-events-none absolute inset-y-0 right-0 flex items-center px-3 text-[#787269]">▼</div>
              </div>
            </div>
            <div className="space-y-3 pt-6">
              <label className="flex items-center gap-2 text-sm text-white cursor-pointer">
                <input type="checkbox" checked={mixedPrecision} onChange={e => setMixedPrecision(e.target.checked)} className="accent-[#D4825E] w-4 h-4" />
                Mixed Precision (fp16)
              </label>
              <label className="flex items-center gap-2 text-sm text-white cursor-pointer">
                <input type="checkbox" checked={gradientCheckpointing} onChange={e => setGradientCheckpointing(e.target.checked)} className="accent-[#D4825E] w-4 h-4" />
                Gradient Checkpointing
              </label>
            </div>
          </div>

          <div className="flex justify-end">
            <button onClick={runEstimator} disabled={estimatorLoading}
              className="flex items-center gap-2 rounded-xl border border-[#383530] bg-[#262421] px-6 py-2.5 text-sm font-bold text-white transition-colors hover:border-[#D4825E]/50 hover:bg-[#2D2B28] disabled:opacity-50">
              {estimatorLoading ? <Spinner size={16} /> : null}
              Estimate Training Cost
            </button>
          </div>

          {estimateResult && (
            <FadeIn>
              <div className="mt-8 grid grid-cols-1 md:grid-cols-4 gap-4">
                <div className="rounded-xl border border-[#383530] bg-[#211F1C] p-5">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#B3AEA8]">Est. Time</div>
                  <div className="mt-2 flex items-baseline gap-1">
                    <span className="text-2xl font-bold text-white">{estimateResult.training_hours.toFixed(1)}</span>
                    <span className="text-sm text-[#787269]">hours</span>
                  </div>
                </div>
                <div className="rounded-xl border border-[#D4825E]/30 bg-[#D4825E]/5 p-5 relative overflow-hidden">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#D4825E]">Est. Cost</div>
                  <div className="mt-2 flex items-baseline gap-1">
                    <span className="text-2xl font-bold text-white">${estimateResult.compute_cost_usd.toFixed(2)}</span>
                    <span className="text-sm text-[#D4825E]/70">USD</span>
                  </div>
                </div>
                <div className="rounded-xl border border-[#383530] bg-[#211F1C] p-5">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#B3AEA8]">Training Steps</div>
                  <div className="mt-2 flex items-baseline gap-1">
                    <span className="text-2xl font-bold text-white">{estimateResult.steps_total}</span>
                    <span className="text-sm text-[#787269]">steps</span>
                  </div>
                </div>
                <div className="rounded-xl border border-[#383530] bg-[#211F1C] p-5">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#B3AEA8]">VRAM Required</div>
                  <div className="mt-2 flex items-baseline gap-1">
                    <span className="text-2xl font-bold text-white">{estimateResult.gpu_memory_gb.toFixed(1)}</span>
                    <span className="text-sm text-[#787269]">GB</span>
                  </div>
                </div>
              </div>
            </FadeIn>
          )}
        </section>
      </div>
    </div>
  );
}
