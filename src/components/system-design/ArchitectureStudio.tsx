"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  Handle,
  Position,
  MarkerType,
  BaseEdge,
  getSmoothStepPath,
  type EdgeProps,
  useReactFlow,
  useNodesState,
  useEdgesState,
  type Node,
  type Edge,
  type NodeProps,
  type Connection,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  catalog,
  componentData,
  scenarios,
  simulate,
  type Kind,
  type ComponentData,
} from "./simulation";
import { Icon, type IconName } from "@/components/ui/Icon";
import s from "./workspace.module.css";

type SystemNode = Node<
  ComponentData & { utilization?: number; throughput?: number },
  "system"
>;
const groupIcons: Record<string, IconName> = {
  Traffic: "network",
  Compute: "code",
  AI: "lab",
  Storage: "layers",
  Messaging: "folder",
};
function ServiceIcon({ kind }: { kind: Kind }) {
  const group = catalog[kind][1];
  return (
    <span className={s.serviceIcon} data-group={group}>
      <Icon name={groupIcons[group]} size={18} />
    </span>
  );
}
function TrafficEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  markerEnd,
  style,
  data,
}: EdgeProps) {
  const [path] = getSmoothStepPath({
    sourceX,
    sourceY,
    targetX,
    targetY,
    sourcePosition,
    targetPosition,
    borderRadius: 14,
  });
  return (
    <>
      <BaseEdge id={id} path={path} markerEnd={markerEnd} style={style} />
      {Boolean(data?.flowing) && (
        <g className={s.packets} aria-hidden="true">
          {[0, 1, 2].map((i) => (
            <circle key={i} r="3" fill="currentColor">
              <animateMotion
                path={path}
                dur={`${2 / (Number(data?.speed) || 1)}s`}
                begin={`${(-i * 2) / (3 * (Number(data?.speed) || 1))}s`}
                repeatCount="indefinite"
              />
            </circle>
          ))}
        </g>
      )}
    </>
  );
}
const edgeTypes = { traffic: TrafficEdge };
type Sample = { offered: number; completed: number; dropped: number; latency: number };
const SERIES = {
  offered: { label: "Offered load", color: "#9eb5c7" },
  completed: { label: "Completed", color: "#83c4a5" },
  dropped: { label: "Dropped", color: "#e5a17f" },
  latency: { label: "Path latency", color: "#e5d29a" },
} as const;
type Series = keyof Sample;
function Trend({ samples, series, compact = false, title }: { samples: Sample[]; series: Series[]; compact?: boolean; title: string }) {
  const width = 200, height = compact ? 22 : 68;
  const limit = Math.max(1, ...samples.flatMap(sample => series.map(key => sample[key])));
  const points = (key: Series) => samples.map((sample, index) => {
    const x = samples.length === 1 ? width - 4 : 4 + index * (width - 8) / (samples.length - 1);
    const y = height - 4 - (sample[key] / limit) * (height - 8);
    return `${x},${y}`;
  }).join(" ");
  return <svg className={compact ? s.sparkline : s.trendChart} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label={title} data-samples={samples.length}>
    {!compact && [0.25, 0.5, 0.75].map(f => <line key={f} x1="0" x2={width} y1={height*f} y2={height*f} className={s.chartGrid} />)}
    {series.map(key => samples.length > 0 && <g key={key}>
      <polyline points={points(key)} fill="none" stroke={SERIES[key].color} strokeWidth="1.7" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
      <circle cx={width-4} cy={height-4-(samples[samples.length-1][key]/limit)*(height-8)} r="2.5" fill={SERIES[key].color} className={s.latestSample} />
    </g>)}
  </svg>;
}

function ChartSummary({samples, series}: {samples: Sample[]; series: Series[]}) {
  return <details className={s.chartSummary}><summary>Text version</summary>
    {samples.length ? <table><thead><tr><th>Series</th><th>Latest</th><th>Low</th><th>High</th></tr></thead><tbody>
      {series.map(key => {const values = samples.map(sample => sample[key]); return <tr key={key}><th>{SERIES[key].label}</th><td>{Math.round(values[values.length-1])}</td><td>{Math.round(Math.min(...values))}</td><td>{Math.round(Math.max(...values))}</td></tr>;})}
    </tbody></table> : <p>No samples yet.</p>}
  </details>;
}
const KEY = "p2c-system-studio-v1";
const fmt = (n: number) => Math.round(n).toLocaleString("en-US");
function ComponentNode({ data, selected }: NodeProps<SystemNode>) {
  return (
    <div
      className={s.node}
      data-selected={selected}
      data-overloaded={(data.utilization ?? 0) > 1}
    >
      {data.kind !== "client" && (
        <Handle type="target" position={Position.Left} />
      )}
      <div className={s.nodeHead}>
        <ServiceIcon kind={data.kind} />
        <div>
          <span className={s.nodeType}>{catalog[data.kind][1]}</span>
          <strong>{data.label}</strong>
        </div>
      </div>
      <small>{fmt(data.capacity * data.replicas)} req/s capacity</small>
      {data.utilization !== undefined && (
        <div className={s.nodeTelemetry}>
          <div className={s.meter}>
            <span
              style={{ width: `${Math.min(data.utilization * 100, 100)}%` }}
            />
          </div>
          <small>
            {Math.round(data.utilization * 100)}% busy ·{" "}
            {fmt(data.throughput ?? 0)}/s
          </small>
        </div>
      )}
      <Handle type="source" position={Position.Right} />
    </div>
  );
}
const nodeTypes = { system: ComponentNode };
function makeScenario(key: string) {
  const scenario = scenarios[key] ?? scenarios.api;
  const nodes: SystemNode[] = scenario.kinds.map((kind, i) => ({
    id: `n${i}`,
    type: "system",
    position: { x: (i % (scenario.kinds.length > 6 ? 3 : 2)) * 270, y: Math.floor(i / (scenario.kinds.length > 6 ? 3 : 2)) * 160 },
    data: componentData(kind),
  }));
  const edges: Edge[] = scenario.links.map(([a, b]) => ({
    id: `n${a}-n${b}`,
    source: `n${a}`,
    target: `n${b}`,
  }));
  return { nodes, edges, rate: scenario.rate };
}
const initial = makeScenario("api");
function Studio() {
  const [nodes, setNodes, onNodesChange] = useNodesState<SystemNode>(
    initial.nodes
  );
  const [edges, setEdges, onEdgesChange] = useEdgesState(initial.edges);
  const [rate, setRate] = useState(initial.rate);
  const [scenario, setScenario] = useState("api");
  const [selected, setSelected] = useState<string | null>(null);
  const [target, setTarget] = useState("");
  const [running, setRunning] = useState(false);
  const [hasRun, setHasRun] = useState(false);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [speed, setSpeed] = useState(1);
  const [elapsed, setElapsed] = useState(0);
  const [illustrated, setIllustrated] = useState(false);
  const [shareStatus, setShareStatus] = useState("");
  const [ready, setReady] = useState(false);
  const [storage, setStorage] = useState(true);
  const [query, setQuery] = useState("");
  const flow = useReactFlow<SystemNode, Edge>();
  useEffect(() => {
    try {
      const shared = window.location.hash.startsWith("#design=") ? decodeURIComponent(window.location.hash.slice(8)) : null;
      const raw = shared ?? localStorage.getItem(KEY);
      if (raw) {
        const saved = JSON.parse(raw);
        if (
          Array.isArray(saved.nodes) &&
          saved.nodes.length <= 100 &&
          saved.nodes.every(
            (n: SystemNode) =>
              typeof n.id === "string" && Object.prototype.hasOwnProperty.call(catalog, n.data?.kind) && typeof n.data.label === "string" &&
              Number.isFinite(n.data.capacity) &&
              n.data.capacity > 0 &&
              Number.isFinite(n.data.replicas) &&
              n.data.replicas > 0 &&
              Number.isFinite(n.data.latency) &&
              n.data.latency >= 0 &&
              Number.isFinite(n.position?.x) &&
              Number.isFinite(n.position?.y)
          ) &&
          Array.isArray(saved.edges) && saved.edges.length <= 500 && saved.edges.every((e: Edge) => typeof e.id === "string" && saved.nodes.some((n: SystemNode) => n.id === e.source) && saved.nodes.some((n: SystemNode) => n.id === e.target)) &&
          Number.isFinite(saved.rate)
        ) {
          setNodes(saved.nodes.map((n: SystemNode) => ({id:n.id,type:"system",position:{x:n.position.x,y:n.position.y},data:{...componentData(n.data.kind),capacity:n.data.capacity,replicas:n.data.replicas,latency:n.data.latency}})));
          setEdges(saved.edges.map((e: Edge) => ({id:e.id,source:e.source,target:e.target})));
          setRate(Math.min(1000000, Math.max(1, saved.rate)));
          setScenario(Object.prototype.hasOwnProperty.call(scenarios, saved.scenario) ? saved.scenario : "blank");
        }
      }
    } catch {
      setStorage(false);
    }
    setReady(true);
  }, [setNodes, setEdges]);
  useEffect(() => {
    if (ready)
      try {
        localStorage.setItem(
          KEY,
          JSON.stringify({ nodes, edges, rate, scenario })
        );
      } catch {
        setStorage(false);
      }
  }, [nodes, edges, rate, scenario, ready]);
  const result = useMemo(
    () => simulate(nodes, edges, rate),
    [nodes, edges, rate]
  );
  useEffect(() => {
    if (!running) return;
    const record = () => setSamples(previous => [...previous.slice(-29), {
      offered: rate,
      completed: result.completed,
      dropped: Math.max(0, rate-result.completed),
      latency: result.latency,
    }]);
    record();
    const timer = window.setInterval(() => { record(); setElapsed(value => value + 1); }, 1000 / speed);
    return () => window.clearInterval(timer);
  }, [running, rate, result, speed]);
  const displayNodes = useMemo(
    () =>
      nodes.map((n) => ({
        ...n,
        data: {
          ...n.data,
          utilization: hasRun
            ? (result.stats[n.id]?.utilization ?? 0)
            : undefined,
          throughput: hasRun ? (result.stats[n.id]?.output ?? 0) : undefined,
        },
      })),
    [nodes, hasRun, result]
  );

  const active = nodes.find((n) => n.id === selected);
  const visibleEdges = useMemo(
    () =>
      edges.map((e) => ({
        ...e,
        type: "traffic",
        data: {
          speed,
          flowing:
            running &&
            (result.stats[e.source]?.output ?? 0) > 0 &&
            (result.stats[e.target]?.input ?? 0) > 0,
        },
        markerEnd: { type: MarkerType.ArrowClosed },
        style: {
          stroke:
            running && (result.stats[e.source]?.utilization ?? 0) > 1
              ? "#e5a17f"
              : "#729d9c",
          strokeWidth: 2,
        },
      })),
    [edges, running, result, speed]
  );
  const add = useCallback(
    (kind: Kind, position?: { x: number; y: number }) => {
      const id = crypto.randomUUID();
      setNodes((prev) => [
        ...prev,
        {
          id,
          type: "system",
          position: position ?? {
            x: 80 + (prev.length % 3) * 220,
            y: 80 + Math.floor(prev.length / 3) * 130,
          },
          data: componentData(kind),
        },
      ]);
      setSelected(id);
    },
    [setNodes]
  );
  const connect = useCallback(
    (c: Connection) => {
      if (
        !c.source ||
        !c.target ||
        c.source === c.target ||
        nodes.find((n) => n.id === c.target)?.data.kind === "client"
      )
        return;
      setEdges((prev) =>
        prev.some((e) => e.source === c.source && e.target === c.target)
          ? prev
          : [
              ...prev,
              { id: crypto.randomUUID(), source: c.source, target: c.target },
            ]
      );
    },
    [setEdges, nodes]
  );
  const load = (key: string) => {
    const next = makeScenario(key);
    setScenario(key);
    setNodes(next.nodes);
    setEdges(next.edges);
    setRate(next.rate);
    setSelected(null);
    setRunning(false);
    setHasRun(false);
    setSamples([]);
    setElapsed(0);
    setTimeout(() => flow.fitView({ padding: 0.25 }), 80);
  };
  const edit = (key: "capacity" | "latency" | "replicas", value: number) => {
    if (Number.isFinite(value))
      setNodes((prev) =>
        prev.map((n) =>
          n.id === selected
            ? {
                ...n,
                data: {
                  ...n.data,
                  [key]: Math.max(key === "latency" ? 0 : 1, Math.round(value)),
                },
              }
            : n
        )
      );
  };
  const remove = () => {
    setNodes((prev) => prev.filter((n) => n.id !== selected));
    setEdges((prev) =>
      prev.filter((e) => e.source !== selected && e.target !== selected)
    );
    setSelected(null);
  };
  const share = async () => {
    const payload = JSON.stringify({scenario, rate, nodes: nodes.map(n => ({id:n.id,type:n.type,position:n.position,data:n.data})),edges:edges.map(e=>({id:e.id,source:e.source,target:e.target}))});
    try { await navigator.clipboard.writeText(window.location.origin + window.location.pathname + "#design=" + encodeURIComponent(payload)); setShareStatus("Link copied"); }
    catch { setShareStatus("Could not copy link"); }
  };
  const clear = () => { load("blank"); setNodes([]); };
  const download = () => {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify({ scenario, rate, nodes, edges }, null, 2)], {
        type: "application/json",
      })
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "paper2code-architecture.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return (
    <section className={s.studio} data-illustrated={illustrated} aria-label="Architecture studio">
      <header className={s.header}>
        <div>
          <h1>AI System Design</h1>
          <h2>Architecture studio</h2>
        </div>
        <div className={s.actions}>
          <Link href="/system-design/playground" style={{color:"var(--brand)",fontSize:13,fontWeight:650,alignSelf:"center"}}>Practice labs (30)</Link>
          <button onClick={clear}>Clear</button>
          <button onClick={share}><Icon name="copy" size={15} /> Share link</button>
          <button onClick={download}>
            <Icon name="doc" size={15} /> Export JSON
          </button>
          <button onClick={() => load(scenario)}>
            <Icon name="rotate" size={15} /> Reset
          </button>
          <button
            className={s.primary}
            onClick={() => {
              setHasRun(true);
              setRunning((v) => !v);
            }}
          >
            {running ? (
              <span className={s.pauseIcon} aria-hidden="true" />
            ) : (
              <Icon name="play" size={15} />
            )}
            {running ? "Pause traffic" : "Run traffic"}
          </button>
        </div>
      </header>
      <div className={s.toolbar}>
        <label>
          Challenge{" "}
          <select value={scenario} onChange={(e) => load(e.target.value)}>
            {Object.entries(scenarios).map(([k, v]) => (
              <option key={k} value={k}>
                {v.title}
              </option>
            ))}
          </select>
        </label>
        <label>
          Traffic{" "}
          <input
            aria-label="Requests per second"
            type="number"
            min={1}
            max={1000000}
            value={rate}
            onChange={(e) =>
              setRate(
                Math.min(1000000, Math.max(1, Number(e.target.value) || 1))
              )
            }
          />{" "}
          req/s
        </label>
        <label>Speed <select aria-label="Playback speed" value={speed} onChange={e=>setSpeed(Number(e.target.value))}>{[0.5,1,2,4].map(v=><option key={v} value={v}>{v}x</option>)}</select></label>
        <span className={s.elapsed}>{elapsed.toFixed(1)} s</span>
        <div className={s.viewSwitch} aria-label="Canvas view"><button aria-pressed={!illustrated} onClick={()=>setIllustrated(false)}>Flat</button><button aria-pressed={illustrated} onClick={()=>setIllustrated(true)}>Illustrated</button></div>
        {shareStatus && <span role="status">{shareStatus}</span>}
        <span className={s.status} data-running={running}>
          <span className={s.statusDot} />
          {running ? "Traffic running" : hasRun ? "Paused" : "Ready"}
        </span>
      </div>
      <div className={s.workspace}>
        <aside className={s.palette} aria-label="Components">
          <h3>Components</h3>
          <input
            aria-label="Find component"
            placeholder="Find component…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <p>Click or drag to add.</p>
          {Array.from(new Set(Object.values(catalog).map((v) => v[1]))).map(
            (group) => (
              <div key={group} className={s.group}>
                <h4>{group}</h4>
                {(Object.keys(catalog) as Kind[])
                  .filter(
                    (k) =>
                      catalog[k][1] === group &&
                      catalog[k][0].toLowerCase().includes(query.toLowerCase())
                  )
                  .map((k) => (
                    <button
                      draggable
                      onDragStart={(e) => {
                        e.dataTransfer.setData("application/p2c-component", k);
                        e.dataTransfer.effectAllowed = "copy";
                      }}
                      onClick={() => add(k)}
                      key={k}
                    >
                      <ServiceIcon kind={k} />
                      {catalog[k][0]}
                    </button>
                  ))}
              </div>
            )
          )}
        </aside>
        <div
          className={s.canvas}
          onDragOver={(e) => {
            e.preventDefault();
            e.dataTransfer.dropEffect = "copy";
          }}
          onDrop={(e) => {
            e.preventDefault();
            const k = e.dataTransfer.getData("application/p2c-component");
            if (Object.prototype.hasOwnProperty.call(catalog, k))
              add(
                k as Kind,
                flow.screenToFlowPosition({ x: e.clientX, y: e.clientY })
              );
          }}
        >
          <ReactFlow
            nodes={displayNodes}
            edges={visibleEdges}
            edgeTypes={edgeTypes}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onConnect={connect}
            onNodeClick={(_, n) => {
              setSelected(n.id);
              setTarget("");
            }}
            onPaneClick={() => setSelected(null)}
            fitView
            fitViewOptions={{ padding: 0.15 }}
            minZoom={0.2}
            maxZoom={1.7}
            colorMode="dark"
            proOptions={{ hideAttribution: false }}
          >
            <Background gap={24} size={1} color="#314553" />
            <Controls showInteractive={false} />
          </ReactFlow>
          <div className={s.canvasLabel}>
            <span>WORKSPACE</span>
            <span>
              {nodes.length} nodes · {edges.length} links
            </span>
          </div>
          <div className={s.canvasHint}>
            Connect ports to build a path. Select and press Delete to remove.
          </div>
        </div>
        <aside className={s.inspector} aria-label="Details">
          <h3>{active ? "Component settings" : "Mission brief"}</h3>
          {active ? (
            <>
              <strong>{active.data.label}</strong>
              <p>Adjust service capacity and observe the impact.</p>
              {(["capacity", "replicas", "latency"] as const).map((key) => (
                <label className={s.field} key={key}>
                  {key === "capacity"
                    ? "Capacity per replica (req/s)"
                    : key === "latency"
                      ? "Service latency (ms)"
                      : "Replicas"}
                  <input
                    type="number"
                    min={key === "latency" ? 0 : 1}
                    value={active.data[key]}
                    onChange={(e) => edit(key, Number(e.target.value))}
                  />
                </label>
              ))}
              {hasRun && (
                <p>
                  Demand: {fmt(result.stats[active.id]?.input ?? 0)} req/s ·
                  Utilization:{" "}
                  {Math.round(
                    (result.stats[active.id]?.utilization ?? 0) * 100
                  )}
                  %
                </p>
              )}
              <label className={s.field}>
                Connect to
                <select
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                >
                  <option value="">Choose component</option>
                  {nodes
                    .filter(
                      (n) => n.id !== active.id && n.data.kind !== "client"
                    )
                    .map((n) => (
                      <option key={n.id} value={n.id}>
                        {n.data.label} ({n.id.slice(0, 5)})
                      </option>
                    ))}
                </select>
              </label>
              <button
                disabled={!target}
                onClick={() => {
                  connect({
                    source: active.id,
                    target,
                    sourceHandle: null,
                    targetHandle: null,
                  });
                  setTarget("");
                }}
              >
                Connect
              </button>
              <button className={s.danger} onClick={remove}>
                Remove component
              </button>
            </>
          ) : (
            <>
              <strong>{scenarios[scenario].title}</strong>
              <p>{scenarios[scenario].description}</p>
              <ol>
                <li>Add and connect components.</li>
                <li>Run traffic and inspect demand.</li>
                <li>Scale bottlenecks until throughput meets load.</li>
              </ol>
            </>
          )}
          <div className={s.telemetryCharts}>
            <figure className={s.chartCard} aria-label="Request history">
              <figcaption>Requests per second</figcaption>
              {samples.length ? <Trend samples={samples} series={["offered", "completed", "dropped"]} title="Modeled request history" /> : <p className={s.chartEmpty}>Run traffic to collect samples.</p>}
              <div className={s.chartLegend}>{(["offered", "completed", "dropped"] as const).map(key => <span key={key}><i style={{background: SERIES[key].color}} />{SERIES[key].label}</span>)}</div>
              <ChartSummary samples={samples} series={["completed","dropped","offered"]} />
            </figure>
            <figure className={s.chartCard} aria-label="Latency history">
              <figcaption>Modeled path latency</figcaption>
              {samples.length ? <Trend samples={samples} series={["latency"]} title="Modeled latency history" /> : <p className={s.chartEmpty}>Run traffic to collect samples.</p>}
              <small>Fixed service latency estimate, not a measured percentile.</small>
              <ChartSummary samples={samples} series={["latency"]} />
            </figure>
          </div>
          {hasRun && (
            <div className={s.diagnostics}>
              <h4>Simulation findings</h4>
              {result.valid &&
              result.completed >= rate &&
              !result.warnings.length ? (
                <p className={s.good}>All offered traffic completed.</p>
              ) : null}
              {result.bottlenecks.map((b, i) => (
                <p key={i} className={s.warning}>
                  Capacity exceeded: {b}
                </p>
              ))}
              {result.warnings.map((w) => (
                <p key={w} className={s.warning}>
                  {w}
                </p>
              ))}
            </div>
          )}
        </aside>
      </div>
      <div className={s.metrics} aria-live="polite">
        {[
          ["Offered load", `${fmt(rate)} /s`],
          ["Completed", hasRun ? `${fmt(result.completed)} /s` : "Not run"],
          [
            "Dropped",
            hasRun
              ? `${(100 * Math.max(0, 1 - result.completed / rate)).toFixed(1)}%`
              : "Not run",
          ],
          ["Path latency", hasRun ? `${fmt(result.latency)} ms` : "Not run"],
        ].map(([label, value], index) => (
          <div key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
            <Trend compact samples={samples} series={[(["offered", "completed", "dropped", "latency"] as const)[index]]} title={label + " trend"} />
          </div>
        ))}
      </div>
      <footer className={s.footer}>
        <span>
          {storage
            ? "Changes saved on this device."
            : "Local saving unavailable."}
        </span>
        <span>
          Educational model: equal traffic splitting, fixed service latency, no
          queueing or real network measurements.
        </span>
      </footer>
    </section>
  );
}
export default function ArchitectureStudio() {
  return (
    <ReactFlowProvider>
      <Studio />
    </ReactFlowProvider>
  );
}

