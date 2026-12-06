'use client';

import { useState, useCallback, useMemo, useEffect, Suspense } from 'react';
import { useSearchParams } from 'next/navigation';
import { formatParams, formatFlops, saveGraph, fetchGraph, matchNodes, dataPath } from '@/lib/model-viz-api';
import type { ParsedGraph, ParsedNode } from '@/lib/model-viz-api';
import UploadZone from '@/components/model-viz/UploadZone';
import GraphCanvas from '@/components/model-viz/GraphCanvas';
import InspectPanel from '@/components/model-viz/InspectPanel';
import { Icon } from '@/components/ui/Icon';
import { Spinner } from '@/components/ui/Spinner';

// ── inner page (needs useSearchParams → must be inside <Suspense>) ────────────

function ModelVizContent() {
  const searchParams = useSearchParams();
  const graphIdParam = searchParams.get('g');

  const [graph, setGraph] = useState<ParsedGraph | null>(null);
  const [modelName, setModelName] = useState('');
  const [modelFormat, setModelFormat] = useState<'onnx' | 'pytorch'>('onnx');
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [grouping, setGrouping] = useState(false);
  const [expandedGroups, setExpandedGroups] = useState<Set<string>>(new Set());
  const [search, setSearch] = useState('');

  // Highlight set: search matches take priority; else the selected node's data
  // path (its ancestors + descendants); else null (nothing dimmed).
  const searchMatches = useMemo(
    () => (graph && search.trim() ? matchNodes(graph.nodes, search) : null),
    [graph, search],
  );
  const highlightIds = useMemo<Set<string> | null>(() => {
    if (searchMatches) return searchMatches;
    if (selectedNodeId && graph) return dataPath(graph.edges, selectedNodeId);
    return null;
  }, [searchMatches, selectedNodeId, graph]);

  const toggleGroup = useCallback((id: string) => {
    setExpandedGroups((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);
  const toggleGrouping = useCallback(() => {
    setGrouping((g) => !g);
    setExpandedGroups(new Set()); // reset expansions when toggling the mode
  }, []);

  // Save / share state
  const [saveState, setSaveState] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');
  const [shareUrl, setShareUrl] = useState('');

  // ── load by URL param (?g=ID) ─────────────────────────────────────────────
  useEffect(() => {
    if (!graphIdParam) return;
    const id = parseInt(graphIdParam, 10);
    if (isNaN(id)) return;

    fetchGraph(id)
      .then((saved) => {
        setGraph(saved.graph_data as ParsedGraph);
        setModelName(saved.name);
        setModelFormat(saved.format);
        setSelectedNodeId(null);
      })
      .catch(() => {
        // Graph not found or fetch failed — just show the upload screen
      });
  }, [graphIdParam]);

  // ── callbacks ──────────────────────────────────────────────────────────────

  const handleParsed = useCallback(
    (g: ParsedGraph, filename: string, format: 'onnx' | 'pytorch') => {
      setGraph(g);
      setModelName(filename);
      setModelFormat(format);
      setSelectedNodeId(null);
      setSaveState('idle');
      setShareUrl('');
    },
    [],
  );

  const handleNewUpload = useCallback(() => {
    setGraph(null);
    setSelectedNodeId(null);
    setSaveState('idle');
    setShareUrl('');
    // Clear the ?g= param from URL without a full navigation
    const url = new URL(window.location.href);
    url.searchParams.delete('g');
    window.history.replaceState(null, '', url.toString());
  }, []);

  const handleSave = useCallback(async () => {
    if (!graph) return;
    setSaveState('saving');
    try {
      const { id } = await saveGraph(graph, modelName, modelFormat);
      const url = `${window.location.origin}/model-viz?g=${id}`;
      setShareUrl(url);
      await navigator.clipboard.writeText(url).catch(() => {});
      setSaveState('saved');
    } catch {
      setSaveState('error');
    }
  }, [graph, modelName, modelFormat]);

  // ── derived ────────────────────────────────────────────────────────────────

  const selectedNode = useMemo<ParsedNode | null>(() => {
    if (!selectedNodeId || !graph) return null;
    return graph.nodes.find((n) => n.id === selectedNodeId) ?? null;
  }, [selectedNodeId, graph]);

  // ── render: upload state ──────────────────────────────────────────────────

  if (!graph) {
    return (
      <div
        style={{
          height: 'calc(100vh - 56px)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: '#211F1C',
          overflowY: 'auto',
        }}
      >
        <UploadZone onParsed={handleParsed} />
      </div>
    );
  }

  // ── render: graph view ────────────────────────────────────────────────────

  return (
    <div
      style={{
        height: 'calc(100vh - 56px)',
        display: 'flex',
        flexDirection: 'column',
        background: '#211F1C',
        overflow: 'hidden',
      }}
    >
      {/* Top bar */}
      <div
        style={{
          minHeight: 48,
          flexWrap: 'wrap',
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          padding: '8px 16px',
          borderBottom: '1px solid #2D2B28',
          flexShrink: 0,
        }}
      >
        {/* Model name */}
        <span
          style={{
            fontSize: 13,
            fontWeight: 600,
            color: '#F0EDE7',
            maxWidth: 220,
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
          }}
        >
          {modelName}
        </span>

        {/* Format badge */}
        <span
          style={{
            fontSize: 9,
            fontFamily: 'monospace',
            color: modelFormat === 'pytorch' ? '#C1844E' : '#DC9674',
            background: modelFormat === 'pytorch' ? 'rgba(193,132,78,0.1)' : 'rgba(212,130,94,0.1)',
            border: `1px solid ${modelFormat === 'pytorch' ? 'rgba(193,132,78,0.2)' : 'rgba(212,130,94,0.2)'}`,
            padding: '2px 8px',
            borderRadius: 2,
            letterSpacing: '0.06em',
            textTransform: 'uppercase',
          }}
        >
          {modelFormat === 'pytorch'
            ? graph.meta.method === 'named_modules'
              ? 'PyTorch (tree)'
              : graph.meta.method === 'torchscript_onnx'
                ? 'PyTorch (TorchScript)'
                : 'PyTorch (fx)'
            : 'ONNX'}
        </span>

        <StatBadge label="Layers" value={graph.meta.total_nodes} />
        <StatBadge label="Params" value={formatParams(graph.meta.total_params)} />
        {!!graph.meta.total_flops && graph.meta.total_flops > 0 && (
          <StatBadge label="FLOPs" value={formatFlops(graph.meta.total_flops)} />
        )}
        {graph.meta.opset_version > 0 && (
          <StatBadge label="Opset" value={`v${graph.meta.opset_version}`} />
        )}

        {/* Node search — highlights matches, dims the rest */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, background: '#282622', border: '1px solid #3B3833', borderRadius: 3, padding: '3px 8px' }}>
          <Icon name="search" size={12} style={{ color: '#BDB7AE', flexShrink: 0 }} />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Search layers" placeholder="Search layers…"
            style={{ background: 'none', border: 'none', outline: 'none', color: '#EBE6E0', fontSize: 14, width: 120 }}
          />
          {searchMatches && (
            <span style={{ fontSize: 10, color: searchMatches.size ? '#DC9674' : '#8D877C', flexShrink: 0 }}>
              {searchMatches.size}
            </span>
          )}
        </div>

        {/* Collapse repeated blocks — only offered when the graph has motifs */}
        {!!graph.groups?.length && (
          <button
            onClick={toggleGrouping}
            title={`${graph.meta.grouped_nodes ?? 0} nodes across ${graph.meta.motif_count ?? 0} repeated block type(s)`}
            style={{
              fontSize: 11,
              color: grouping ? '#211F1C' : '#BDB7AE',
              background: grouping ? '#DC9674' : 'none',
              border: `1px solid ${grouping ? '#DC9674' : '#3B3833'}`,
              padding: '4px 12px',
              borderRadius: 3,
              cursor: 'pointer',
              fontWeight: 600,
            }}
          >
            {grouping ? 'Ungroup' : `Group blocks (${graph.groups.length})`}
          </button>
        )}

        <div style={{ flex: 1 }} />

        {/* Share / save button */}
        <ShareButton state={saveState} shareUrl={shareUrl} onSave={handleSave} />

        {/* New upload button */}
        <button
          onClick={handleNewUpload}
          style={{
            fontSize: 11,
            color: '#8D877C',
            background: 'none',
            border: '1px solid #3B3833',
            padding: '4px 12px',
            borderRadius: 3,
            cursor: 'pointer',
          }}
        >
          New Upload
        </button>
      </div>

      {/* Canvas + Inspect Panel */}
      <div className="p2c-model-body" style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          <GraphCanvas
            nodes={graph.nodes}
            edges={graph.edges}
            selectedNodeId={selectedNodeId}
            onNodeClick={setSelectedNodeId}
            groups={graph.groups ?? []}
            grouping={grouping}
            expandedGroups={expandedGroups}
            onToggleGroup={toggleGroup}
            highlightIds={highlightIds}
          />
        </div>

        {selectedNode && (
          <InspectPanel
            node={selectedNode}
            onClose={() => setSelectedNodeId(null)}
          />
        )}
      </div>
    </div>
  );
}

// ── page export (Suspense required for useSearchParams in Next.js 15) ─────────

export default function ModelVizClient() {
  return (
    <Suspense fallback={
      <div style={{
        height: 'calc(100vh - 56px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        background: '#211F1C',
      }}>
        <Spinner size={24} style={{ color: '#BDB7AE' }} />
      </div>
    }>
      <ModelVizContent />
    </Suspense>
  );
}

// ── small components ──────────────────────────────────────────────────────────

function StatBadge({ label, value }: { label: string; value: string | number }) {
  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 5,
        padding: '3px 8px',
        background: '#282622',
        borderRadius: 3,
        border: '1px solid #2D2B28',
      }}
    >
      <span style={{ fontSize: 9, color: '#524E48', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
        {label}
      </span>
      <span style={{ fontSize: 11, fontWeight: 600, color: '#BDB7AE', fontFamily: 'monospace' }}>
        {value}
      </span>
    </div>
  );
}

type ShareState = 'idle' | 'saving' | 'saved' | 'error';

function ShareButton({
  state,
  shareUrl,
  onSave,
}: {
  state: ShareState;
  shareUrl: string;
  onSave: () => void;
}) {
  if (state === 'saved') {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <Icon name="check" size={12} style={{ color: '#7DB37D' }} />
        <span style={{ fontSize: 11, color: '#7DB37D' }}>Link copied!</span>
        <a
          href={shareUrl}
          target="_blank"
          rel="noopener noreferrer"
          style={{
            fontSize: 11,
            color: '#8D877C',
            fontFamily: 'monospace',
            maxWidth: 160,
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap',
            textDecoration: 'none',
          }}
        >
          {shareUrl.replace(/^https?:\/\//, '')}
        </a>
      </div>
    );
  }

  if (state === 'error') {
    return (
      <span style={{ fontSize: 11, color: '#CF6F66' }}>Save failed</span>
    );
  }

  return (
    <button
      onClick={onSave}
      disabled={state === 'saving'}
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: 6,
        fontSize: 11,
        color: state === 'saving' ? '#BDB7AE' : '#DC9674',
        background: 'none',
        border: `1px solid ${state === 'saving' ? '#3B3833' : 'rgba(212,130,94,0.3)'}`,
        padding: '4px 12px',
        borderRadius: 3,
        cursor: state === 'saving' ? 'default' : 'pointer',
        transition: 'all 0.1s',
      }}
    >
      {state === 'saving' ? (
        <Spinner size={11} />
      ) : (
        null
      )}
      {state === 'saving' ? 'Saving…' : 'Share'}
    </button>
  );
}
