"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  Handle,
  Position,
  MarkerType,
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
import s from "./workspace.module.css";

type SystemNode = Node<ComponentData, "system">;
const KEY = "p2c-system-studio-v1";
const fmt = (n: number) => Math.round(n).toLocaleString("en-US");
function ComponentNode({ data, selected }: NodeProps<SystemNode>) {
  return (
    <div className={s.node} data-selected={selected}>
      {data.kind !== "client" && (
        <Handle type="target" position={Position.Left} />
      )}
      <span className={s.nodeType}>{catalog[data.kind][1]}</span>
      <strong>{data.label}</strong>
      <small>
        {fmt(data.capacity * data.replicas)} req/s · {data.latency} ms
      </small>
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
    position: { x: (i % 3) * 220, y: Math.floor(i / 3) * 160 },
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
  const [ready, setReady] = useState(false);
  const [storage, setStorage] = useState(true);
  const [query, setQuery] = useState("");
  const flow = useReactFlow<SystemNode, Edge>();
  useEffect(() => {
    try {
      const raw = localStorage.getItem(KEY);
      if (raw) {
        const saved = JSON.parse(raw);
        if (
          Array.isArray(saved.nodes) &&
          saved.nodes.length <= 100 &&
          saved.nodes.every(
            (n: SystemNode) =>
              n.data?.kind in catalog &&
              Number.isFinite(n.data.capacity) &&
              n.data.capacity > 0 &&
              Number.isFinite(n.data.replicas) &&
              n.data.replicas > 0 &&
              Number.isFinite(n.data.latency) &&
              n.data.latency >= 0 &&
              Number.isFinite(n.position?.x) &&
              Number.isFinite(n.position?.y)
          ) &&
          Array.isArray(saved.edges) &&
          Number.isFinite(saved.rate)
        ) {
          setNodes(saved.nodes);
          setEdges(saved.edges);
          setRate(Math.max(1, saved.rate));
          setScenario(saved.scenario in scenarios ? saved.scenario : "blank");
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
  const active = nodes.find((n) => n.id === selected);
  const visibleEdges = useMemo(
    () =>
      edges.map((e) => ({
        ...e,
        animated: running && (result.stats[e.source]?.output ?? 0) > 0,
        markerEnd: { type: MarkerType.ArrowClosed },
        style: {
          stroke:
            running && (result.stats[e.source]?.utilization ?? 0) > 1
              ? "#ef9d86"
              : "#82b8ac",
          strokeWidth: 2,
        },
      })),
    [edges, running, result]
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
    <section className={s.studio} aria-label="Architecture studio">
      <header className={s.header}>
        <div>
          <span className={s.eyebrow}>PAPER2CODE / DESIGN LAB</span>
          <h2>Architecture studio</h2>
          <p>Assemble a system, apply traffic, and find its limits.</p>
        </div>
        <div className={s.actions}>
          <button onClick={download}>Export JSON</button>
          <button onClick={() => load(scenario)}>Reset example</button>
          <button className={s.primary} onClick={() => setRunning((v) => !v)}>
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
        <span className={s.status}>
          {running ? "● Traffic running" : "○ Ready to simulate"}
        </span>
      </div>
      <div className={s.metrics} aria-live="polite">
        {[
          ["Offered load", `${fmt(rate)} /s`],
          ["Completed", running ? `${fmt(result.completed)} /s` : "Not run"],
          [
            "Dropped",
            running
              ? `${(100 * Math.max(0, 1 - result.completed / rate)).toFixed(1)}%`
              : "Not run",
          ],
          ["Path latency", running ? `${fmt(result.latency)} ms` : "Not run"],
        ].map(([label, value]) => (
          <div key={label}>
            <span>{label}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>
      <div className={s.workspace}>
        <aside className={s.palette}>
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
                      <span className={s.symbol}>+</span>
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
            nodes={nodes}
            edges={visibleEdges}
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
            fitViewOptions={{ padding: 0.25 }}
            minZoom={0.15}
            colorMode="dark"
            proOptions={{ hideAttribution: false }}
          >
            <Background gap={20} size={1} />
            <Controls showInteractive={false} />
          </ReactFlow>
          <div className={s.canvasHint}>
            Drag from an output handle to an input · Select a link and press
            Delete
          </div>
        </div>
        <aside className={s.inspector}>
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
              {running && (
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
          {running && (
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

