export const catalog = {
  cdn: ["CDN", "Traffic", 20000, 3],
  limiter: ["Rate limiter", "Traffic", 1000, 1],
  breaker: ["Circuit breaker", "Compute", 5000, 1],
  serverless: ["Serverless function", "Compute", 200, 60],
  topic: ["Pub/sub topic", "Messaging", 5000, 5],
  replica: ["Read replica", "Storage", 2000, 10],
  search: ["Search index", "Storage", 1000, 20],
  external: ["External API", "Compute", 100, 150],
  client: ["Client", "Traffic", 100000, 5],
  gateway: ["API gateway", "Traffic", 5000, 4],
  balancer: ["Load balancer", "Traffic", 10000, 2],
  service: ["Application", "Compute", 1000, 30],
  worker: ["Worker", "Compute", 500, 80],
  embedding: ["Embedding model", "AI", 300, 40],
  llm: ["LLM inference", "AI", 50, 600],
  cache: ["Redis cache", "Storage", 10000, 2],
  database: ["SQL database", "Storage", 1000, 15],
  vector: ["Vector index", "Storage", 500, 25],
  object: ["Object storage", "Storage", 2000, 40],
  queue: ["Message queue", "Messaging", 5000, 8],
} as const;
export type Kind = keyof typeof catalog;
export type ComponentData = {
  kind: Kind;
  label: string;
  capacity: number;
  latency: number;
  replicas: number;
};
export type Component = { id: string; data: ComponentData };
export type Link = { source: string; target: string };
export function componentData(kind: Kind): ComponentData {
  const [label, , capacity, latency] = catalog[kind];
  return { kind, label, capacity, latency, replicas: 1 };
}
export function simulate(nodes: Component[], links: Link[], rate: number) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const incoming = new Map(nodes.map((n) => [n.id, 0]));
  const outgoing = new Map(nodes.map((n) => [n.id, [] as string[]]));
  for (const { source, target } of links)
    if (byId.has(source) && byId.has(target)) {
      outgoing.get(source)!.push(target);
      incoming.set(target, incoming.get(target)! + 1);
    }
  const queue = nodes.filter((n) => incoming.get(n.id) === 0).map((n) => n.id);
  const clients = nodes.filter(
    (n) => n.data.kind === "client" && incoming.get(n.id) === 0
  );
  const demand = new Map(clients.map((n) => [n.id, rate / clients.length]));
  const duration = new Map<string, number>();
  const stats: Record<
    string,
    { input: number; output: number; utilization: number }
  > = {};
  let completed = 0,
    latency = 0,
    visited = 0;
  for (let i = 0; i < queue.length; i++) {
    const id = queue[i],
      d = byId.get(id)!.data,
      input = demand.get(id) ?? 0;
    const capacity = Math.max(1, d.capacity * d.replicas),
      output = Math.min(input, capacity);
    stats[id] = { input, output, utilization: input / capacity };
    const elapsed = (duration.get(id) ?? 0) + d.latency;
    const next = outgoing.get(id)!;
    visited++;
    if (!next.length && d.kind !== "client") {
      completed += output;
      if (input) latency = Math.max(latency, elapsed);
    }
    for (const target of next) {
      demand.set(target, (demand.get(target) ?? 0) + output / next.length);
      if (output)
        duration.set(target, Math.max(duration.get(target) ?? 0, elapsed));
      incoming.set(target, incoming.get(target)! - 1);
      if (incoming.get(target) === 0) queue.push(target);
    }
  }
  const warnings: string[] = [];
  if (!clients.length)
    warnings.push(
      "Add a client with no incoming connections to generate traffic."
    );
  if (visited !== nodes.length)
    warnings.push(
      "A feedback loop prevents simulation. Remove a connection to create a directed acyclic graph."
    );
  if (nodes.some((n) => n.data.kind !== "client" && !stats[n.id]?.input))
    warnings.push("Some components are not reachable from a traffic source.");
  if (clients.some((n) => !outgoing.get(n.id)?.length))
    warnings.push("Connect each client to a downstream component.");
  const bottlenecks = nodes
    .filter((n) => (stats[n.id]?.utilization ?? 0) > 1)
    .map((n) => n.data.label);
  return {
    stats,
    completed,
    latency,
    warnings,
    bottlenecks,
    valid: clients.length > 0 && visited === nodes.length && completed > 0,
  };
}
export const scenarios: Record<
  string,
  {
    title: string;
    description: string;
    rate: number;
    kinds: Kind[];
    links: [number, number][];
  }
> = {
  api: {
    title: "Scale an API",
    description:
      "Serve 2,000 requests/s without saturating an application or database. Increase replicas or distribute traffic.",
    rate: 2000,
    kinds: ["client", "balancer", "service", "database"],
    links: [
      [0, 1],
      [1, 2],
      [2, 3],
    ],
  },
  rag: {
    title: "Build a RAG pipeline",
    description:
      "Route 120 requests/s through retrieval and inference. Find the slowest stage and provision more capacity.",
    rate: 120,
    kinds: ["client", "gateway", "embedding", "vector", "llm"],
    links: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
    ],
  },
  async: {
    title: "Process jobs asynchronously",
    description:
      "Handle 800 jobs/s through a queue and worker pool. Scale the consumer to keep up.",
    rate: 800,
    kinds: ["client", "gateway", "queue", "worker", "object"],
    links: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
    ],
  },
  single: { title: "Single application", description: "Explore the capacity ceiling of one application.", rate: 1400, kinds: ["client","service"], links: [[0,1]] },
  pool: { title: "Load-balanced service pool", description: "Split incoming demand across two application instances.", rate: 1800, kinds: ["client","balancer","service","service"], links: [[0,1],[1,2],[1,3]] },
  cache: { title: "Cache and database", description: "Explore a cache tier before storage. This model forwards traffic without modeling cache hits.", rate: 1400, kinds: ["client","service","cache","database"], links: [[0,1],[1,2],[2,3]] },
  retry: { title: "Overloaded service", description: "Inspect capacity loss under excess traffic. Retries are not modeled.", rate: 1600, kinds: ["client","gateway","service"], links: [[0,1],[1,2]] },
  queue: { title: "Queue-backed workers", description: "Explore consumer capacity with parallel workers. Backlog accumulation is not modeled.", rate: 1400, kinds: ["client","queue","worker","worker"], links: [[0,1],[1,2],[1,3]] },
  external: { title: "External API protection", description: "Compare circuit breaker and external service capacity. Random failures and breaker state are not modeled.", rate: 300, kinds: ["client","breaker","external"], links: [[0,1],[1,2]] },
  spikes: { title: "Serverless traffic surge", description: "Raise traffic to explore serverless and database saturation.", rate: 1200, kinds: ["client","gateway","serverless","database"], links: [[0,1],[1,2],[2,3]] },
  web: { title: "Complete web service", description: "Explore a layered service with edge routing, load balancing and storage.", rate: 1800, kinds: ["client","cdn","gateway","limiter","balancer","service","service","database"], links: [[0,1],[1,2],[2,3],[3,4],[4,5],[4,6],[5,7],[6,7]] },
  blank: {
    title: "Blank canvas",
    description:
      "Build your own architecture and test capacity with synthetic traffic.",
    rate: 100,
    kinds: ["client"],
    links: [],
  },
};

