export type Control = {
  label: string;
  min: number;
  max: number;
  initial: number;
};
export type Lab = {
  id: number;
  title: string;
  group: string;
  description: string;
  controls: [Control, Control];
  policies: string[];
  metrics: [string, string];
  evaluate: (a: number, b: number, p: number) => [number, number];
};
function choose(n: number, k: number): number {
  if (k > n || k < 0) return 0;
  let result = 1;
  for (let i = 1; i <= k; i++) result = (result * (n - i + 1)) / i;
  return result;
}
function random(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}
function cacheHit(capacity: number, skew: number, policy: number) {
  const rng = random(42),
    cache = new Map<number, { time: number; count: number }>();
  let hits = 0;
  for (let i = 0; i < 3000; i++) {
    const key = Math.floor(1000 * rng() ** (1 + skew / 5));
    const entry = cache.get(key);
    if (entry) {
      hits++;
      entry.count++;
      if (policy === 1) entry.time = i;
    } else {
      if (cache.size >= capacity) {
        let victim = -1,
          best = Infinity;
        for (const [k, v] of cache) {
          const rank = policy === 2 ? v.count : v.time;
          if (rank < best) {
            best = rank;
            victim = k;
          }
        }
        cache.delete(victim);
      }
      cache.set(key, { time: i, count: 1 });
    }
  }
  return hits / 30;
}
function balance(
  rate: number,
  servers: number,
  policy: number
): [number, number] {
  const rng = random(42),
    free = Array<number>(servers).fill(0),
    waits: number[] = [];
  let time = 0,
    work = 0;
  for (let i = 0; i < 1500; i++) {
    time += (-Math.log(Math.max(1e-9, rng())) * 1000) / rate;
    const idx =
      policy === 0
        ? i % servers
        : policy === 1
          ? free.indexOf(Math.min(...free))
          : Math.floor(rng() * servers);
    const delay = Math.max(0, free[idx] - time);
    const duration =
      (idx % 3 === 0 ? 12 : 6) * -Math.log(Math.max(1e-9, rng()));
    waits.push(delay);
    free[idx] = time + delay + duration;
    work += duration;
  }
  waits.sort((a, b) => a - b);
  return [
    waits[Math.floor(waits.length * 0.99)],
    Math.min(100, (100 * work) / (time * servers)),
  ];
}
export const labs: Lab[] = [
  {
    id: 1,
    title: "Load balancing",
    group: "Traffic",
    description: "Distribute arrivals across servers with unequal capacity.",
    controls: [
      { label: "Requests/s", min: 20, max: 1000, initial: 400 },
      { label: "Servers", min: 2, max: 16, initial: 4 },
    ],
    policies: ["Round robin", "Least loaded", "Random"],
    metrics: ["Simulated p99 wait (ms)", "Utilization (%)"],
    evaluate(a, b, p) {
      return balance(a, b, p);
    },
  },
  {
    id: 2,
    title: "Cache eviction",
    group: "Storage",
    description: "Explore cache capacity and popularity skew.",
    controls: [
      { label: "Cache entries", min: 10, max: 500, initial: 80 },
      { label: "Skew × 10", min: 1, max: 20, initial: 10 },
    ],
    policies: ["FIFO", "LRU", "LFU"],
    metrics: ["Hit rate (%)", "Origin requests per 100"],
    evaluate(a, b, p) {
      const x = cacheHit(a, b, p);
      return [x, 100 - x];
    },
  },
  {
    id: 3,
    title: "Consistent hashing",
    group: "Storage",
    description: "Measure key movement when a node joins.",
    controls: [
      { label: "Existing nodes", min: 2, max: 20, initial: 5 },
      { label: "Virtual nodes", min: 1, max: 128, initial: 32 },
    ],
    policies: ["Modulo hash", "Consistent hash"],
    metrics: ["Keys moved (%)", "Balance variation (%)"],
    evaluate(a, b, p) {
      const x = 100 * (p === 0 ? a / (a + 1) : 1 / (a + 1));
      return [x, (100 / Math.sqrt(b)) * (p === 0 ? 0.2 : 1)];
    },
  },
  {
    id: 4,
    title: "Replication and lag",
    group: "Distributed",
    description: "Trade acknowledgment latency against stale reads.",
    controls: [
      { label: "Network latency (ms)", min: 1, max: 200, initial: 35 },
      { label: "Writes/s", min: 1, max: 1000, initial: 100 },
    ],
    policies: ["Async", "Semi-sync", "Sync"],
    metrics: ["Write latency (ms)", "Stale read probability (%)"],
    evaluate(a, b, p) {
      const x = 1 + (p === 0 ? 0 : p === 1 ? a : a * 1.5);
      return [
        x,
        p === 2
          ? 0
          : 100 * (1 - Math.exp((-a * b) / 1000)) * (p === 1 ? 0.1 : 1),
      ];
    },
  },
  {
    id: 5,
    title: "Quorums",
    group: "Distributed",
    description:
      "Choose read and write quorum sizes in a five-replica cluster.",
    controls: [
      { label: "Read replicas", min: 1, max: 5, initial: 2 },
      { label: "Write replicas", min: 1, max: 5, initial: 2 },
    ],
    policies: ["All healthy", "One failed", "Two failed"],
    metrics: ["Non-overlap probability (%)", "Available (%)"],
    evaluate(a, b, p) {
      const x = (100 * choose(5 - b, a)) / choose(5, a);
      return [x, Math.max(a, b) <= 5 - p ? 100 : 0];
    },
  },
  {
    id: 6,
    title: "Partitioning keys",
    group: "Storage",
    description: "See how skew concentrates traffic in a hot partition.",
    controls: [
      { label: "Partitions", min: 2, max: 32, initial: 8 },
      { label: "Hot traffic (%)", min: 0, max: 95, initial: 60 },
    ],
    policies: ["Range", "Hash"],
    metrics: ["Busiest partition (%)", "Range scan partitions"],
    evaluate(a, b, p) {
      const x = p === 0 ? b + (100 - b) / a : 100 / a;
      return [x, p === 0 ? 1 : a];
    },
  },
  {
    id: 7,
    title: "Queue buffering",
    group: "Traffic",
    description: "Change arrival rate and bounded queue size.",
    controls: [
      { label: "Arrivals/s", min: 10, max: 300, initial: 130 },
      { label: "Buffer slots", min: 1, max: 300, initial: 40 },
    ],
    policies: ["Reject", "Backpressure"],
    metrics: ["Backlog after 10s", "Dropped messages"],
    evaluate(a, b, p) {
      const x = Math.min(b, Math.max(0, a - 100) * 10);
      return [x, p === 0 ? Math.max(0, (a - 100) * 10 - b) : 0];
    },
  },
  {
    id: 8,
    title: "Delivery guarantees",
    group: "Messaging",
    description: "Model crash outcomes around acknowledgment.",
    controls: [
      { label: "Messages", min: 100, max: 10000, initial: 1000 },
      { label: "Crash chance (%)", min: 0, max: 50, initial: 15 },
    ],
    policies: ["Ack before", "Ack after", "Idempotent consumer"],
    metrics: ["Lost messages", "Duplicate effects"],
    evaluate(a, b, p) {
      const x = p === 0 ? (a * b) / 200 : 0;
      return [x, p === 1 ? (a * b) / 200 : 0];
    },
  },
  {
    id: 9,
    title: "Partitioned log",
    group: "Messaging",
    description: "Balance consumers and hot-key traffic.",
    controls: [
      { label: "Partitions", min: 1, max: 24, initial: 8 },
      { label: "Consumers", min: 1, max: 24, initial: 4 },
    ],
    policies: ["Uniform", "Hot key"],
    metrics: ["Idle consumers", "Effective parallelism"],
    evaluate(a, b, p) {
      const x = Math.max(0, b - a);
      return [x, Math.min(a, b) * (p === 1 ? 0.5 : 1)];
    },
  },
  {
    id: 10,
    title: "Rate limiting",
    group: "Traffic",
    description: "Compare admission at a window boundary.",
    controls: [
      { label: "Limit per window", min: 10, max: 200, initial: 50 },
      { label: "Burst size", min: 10, max: 400, initial: 100 },
    ],
    policies: [
      "Fixed window",
      "Sliding window",
      "Token bucket",
      "Leaky bucket",
    ],
    metrics: ["Admitted burst", "Rejected or queued"],
    evaluate(a, b, p) {
      const x = Math.min(b, a * (p === 0 ? 2 : p === 2 ? 1.5 : 1));
      return [x, b - x];
    },
  },
  {
    id: 11,
    title: "Load shedding",
    group: "Reliability",
    description: "Prioritize useful responses under overload.",
    controls: [
      { label: "Offered requests/s", min: 20, max: 300, initial: 150 },
      { label: "Deadline (ms)", min: 10, max: 500, initial: 100 },
    ],
    policies: ["Unbounded FIFO", "Bounded queue", "Deadline aware"],
    metrics: ["Goodput/s", "Rejected or late/s"],
    evaluate(a, b, p) {
      const x =
        Math.min(a, 100) *
        (p === 0 ? Math.min(1, b / Math.max(1, (a - 100) * 100)) : 1);
      return [x, a - x];
    },
  },
  {
    id: 12,
    title: "Retries and circuit breakers",
    group: "Reliability",
    description: "Measure amplification when a dependency fails.",
    controls: [
      { label: "Requests/s", min: 10, max: 500, initial: 100 },
      { label: "Failure (%)", min: 0, max: 100, initial: 40 },
    ],
    policies: ["No retry", "Immediate retry", "Budgeted retry", "Breaker"],
    metrics: ["Upstream attempts/s", "Successful requests/s"],
    evaluate(a, b, p) {
      const x =
        a *
        (1 +
          (p === 1
            ? b / 100 + (b / 100) ** 2
            : p === 2
              ? Math.min(0.1, b / 100)
              : p === 3 && b > 50
                ? -1
                : 0));
      return [x, Math.min(a, x) * (1 - b / 100)];
    },
  },
  {
    id: 13,
    title: "Failure detection",
    group: "Reliability",
    description: "Trade false suspicion against detection delay.",
    controls: [
      { label: "Timeout (ms)", min: 50, max: 2000, initial: 300 },
      { label: "Jitter (ms)", min: 10, max: 1000, initial: 250 },
    ],
    policies: ["Fixed timeout", "Adaptive timeout"],
    metrics: ["False alarm risk (%)", "Detection delay (ms)"],
    evaluate(a, b, p) {
      const x = 100 * Math.exp(-a / (b * (p === 1 ? 0.65 : 1)));
      return [x, a + (p === 1 ? b : 0)];
    },
  },
  {
    id: 14,
    title: "Raft consensus",
    group: "Distributed",
    description: "Discover the majority requirement for commits.",
    controls: [
      { label: "Cluster members", min: 3, max: 7, initial: 5 },
      { label: "Unavailable members", min: 0, max: 7, initial: 2 },
    ],
    policies: ["Normal", "Network split"],
    metrics: ["Reachable members", "Commit possible (%)"],
    evaluate(a, b, p) {
      const x = Math.max(0, a - b - (p === 1 ? 1 : 0));
      return [x, x >= Math.floor(a / 2) + 1 ? 100 : 0];
    },
  },
  {
    id: 15,
    title: "Locks, leases and fencing",
    group: "Distributed",
    description: "Explore stale owners after lease expiration.",
    controls: [
      { label: "Lease (ms)", min: 100, max: 5000, initial: 1000 },
      { label: "Client pause (ms)", min: 0, max: 10000, initial: 2000 },
    ],
    policies: ["Unchecked writes", "Fencing token"],
    metrics: ["Unsafe stale writes", "Rejected stale writes"],
    evaluate(a, b, p) {
      const x = b > a && p === 0 ? 1 : 0;
      return [x, b > a && p === 1 ? 1 : 0];
    },
  },
  {
    id: 16,
    title: "Latency percentiles",
    group: "Observability",
    description: "Contrast a fast majority with slow requests.",
    controls: [
      { label: "Slow requests (%)", min: 0, max: 30, initial: 3 },
      { label: "Slow latency (ms)", min: 50, max: 3000, initial: 500 },
    ],
    policies: ["Mean", "P95", "P99"],
    metrics: ["Selected latency (ms)", "Mean latency (ms)"],
    evaluate(a, b, p) {
      const x =
        p === 0
          ? 20 + ((b - 20) * a) / 100
          : p === 1
            ? a > 5
              ? b
              : 20
            : a > 1
              ? b
              : 20;
      return [x, 20 + ((b - 20) * a) / 100];
    },
  },
  {
    id: 17,
    title: "Distributed tracing",
    group: "Observability",
    description: "Quantify tail amplification across fan-out calls.",
    controls: [
      { label: "Parallel calls", min: 1, max: 100, initial: 20 },
      { label: "Slow call probability (%)", min: 0, max: 20, initial: 2 },
    ],
    policies: ["Parallel", "Sequential"],
    metrics: ["Chance of a slow call (%)", "Baseline path (ms)"],
    evaluate(a, b, p) {
      const x = 100 * (1 - (1 - b / 100) ** a);
      return [x, 20 * (p === 0 ? 1 : a)];
    },
  },
  {
    id: 18,
    title: "SLOs and burn rate",
    group: "Observability",
    description: "Track a 99.9% availability error budget.",
    controls: [
      { label: "Error rate (basis points)", min: 0, max: 1000, initial: 50 },
      { label: "Incident minutes", min: 1, max: 1440, initial: 60 },
    ],
    policies: ["30-day budget", "7-day budget"],
    metrics: ["Budget used (%)", "Burn rate ×"],
    evaluate(a, b, p) {
      const x = (100 * (a / 10) * b) / (p === 0 ? 43200 : 10080);
      return [x, a / 10];
    },
  },
  {
    id: 19,
    title: "B-tree page writes",
    group: "Storage",
    description: "Estimate page-write cost of inserts.",
    controls: [
      { label: "Records", min: 100, max: 10000, initial: 1000 },
      { label: "Records per page", min: 10, max: 200, initial: 80 },
    ],
    policies: ["Random inserts", "Sequential inserts"],
    metrics: ["Page writes (estimate)", "Page splits (estimate)"],
    evaluate(a, b, p) {
      const x = a + (a / b) * (p === 0 ? 3 : 1);
      return [x, Math.ceil((a / b) * (p === 0 ? 1.5 : 1))];
    },
  },
  {
    id: 20,
    title: "LSM compaction",
    group: "Storage",
    description: "Compare simplified compaction amplification.",
    controls: [
      { label: "Levels", min: 1, max: 8, initial: 4 },
      { label: "Size ratio", min: 2, max: 20, initial: 10 },
    ],
    policies: ["Leveled", "Tiered"],
    metrics: ["Write amplification ×", "Read amplification ×"],
    evaluate(a, b, p) {
      const x = p === 0 ? 1 + (a * b) / 2 : 1 + a;
      return [x, p === 0 ? a : a * b];
    },
  },
  {
    id: 21,
    title: "Bloom filters and indexes",
    group: "Storage",
    description: "Predict false positives and index update cost.",
    controls: [
      { label: "Bits per key", min: 1, max: 24, initial: 10 },
      { label: "Secondary indexes", min: 0, max: 10, initial: 2 },
    ],
    policies: ["Optimal hashes", "One hash"],
    metrics: ["False positives (%)", "Index writes per insert"],
    evaluate(a, b, p) {
      const x = 100 * (p === 0 ? 0.6185 ** a : 1 - Math.exp(-1 / a));
      return [x, 1 + b];
    },
  },
  {
    id: 22,
    title: "Two-phase commit",
    group: "Distributed",
    description: "Explore prepared transactions after coordinator failure.",
    controls: [
      { label: "Transactions", min: 10, max: 1000, initial: 100 },
      { label: "Coordinator crash (%)", min: 0, max: 50, initial: 10 },
    ],
    policies: ["Wait for decision", "Abort alone"],
    metrics: ["Blocked transactions", "Potential inconsistent outcomes"],
    evaluate(a, b, p) {
      const x = p === 0 ? (a * b) / 100 : 0;
      return [x, p === 1 ? (a * b) / 100 : 0];
    },
  },
  {
    id: 23,
    title: "Saga compensation",
    group: "Distributed",
    description: "Estimate success and compensation in a multistep workflow.",
    controls: [
      { label: "Steps", min: 2, max: 12, initial: 5 },
      { label: "Step failure (%)", min: 0, max: 50, initial: 10 },
    ],
    policies: ["Unprotected reads", "Semantic lock"],
    metrics: ["Successful workflows (%)", "Potential partial visibility (%)"],
    evaluate(a, b, p) {
      const x = 100 * (1 - b / 100) ** a;
      return [x, p === 0 ? 100 - x : 0];
    },
  },
  {
    id: 24,
    title: "Idempotency and outbox",
    group: "Messaging",
    description: "Compare repeated commands and lost events.",
    controls: [
      { label: "Orders", min: 100, max: 10000, initial: 1000 },
      { label: "Retry or failure (%)", min: 0, max: 30, initial: 10 },
    ],
    policies: ["Dual write", "Outbox", "Outbox + idempotency"],
    metrics: ["Potential lost events", "Potential duplicate effects"],
    evaluate(a, b, p) {
      const x = p === 0 ? (a * b) / 200 : 0;
      return [x, p === 2 ? 0 : (a * b) / 100];
    },
  },
  {
    id: 25,
    title: "CDN edge caching",
    group: "Traffic",
    description: "Explore TTL and request popularity.",
    controls: [
      { label: "TTL (seconds)", min: 1, max: 600, initial: 60 },
      { label: "Requests/min per object", min: 1, max: 100, initial: 5 },
    ],
    policies: ["Edge only", "Origin shield"],
    metrics: ["Estimated hit rate (%)", "Origin fetches/min"],
    evaluate(a, b, p) {
      const x = (100 * ((a * b) / 60)) / (1 + (a * b) / 60);
      return [x, b * (1 - x / 100) * (p === 1 ? 0.5 : 1)];
    },
  },
  {
    id: 26,
    title: "DNS failover",
    group: "Traffic",
    description: "Estimate how long cached dead endpoints persist.",
    controls: [
      { label: "TTL (seconds)", min: 1, max: 600, initial: 60 },
      { label: "Resolvers ignoring TTL (%)", min: 0, max: 90, initial: 10 },
    ],
    policies: ["Standard DNS", "Health-aware clients"],
    metrics: ["Mean stale routing (s)", "Worst assumed stale routing (s)"],
    evaluate(a, b, p) {
      const x = (a / 2 + (b / 100) * 300) * (p === 1 ? 0.25 : 1);
      return [x, (a + (b > 0 ? 300 : 0)) * (p === 1 ? 0.25 : 1)];
    },
  },
  {
    id: 27,
    title: "Connection pools and HOL",
    group: "Traffic",
    description: "Explore connection saturation and packet loss.",
    controls: [
      { label: "Connections", min: 1, max: 32, initial: 4 },
      { label: "Packet loss (%)", min: 0, max: 20, initial: 2 },
    ],
    policies: ["HTTP/1.1", "HTTP/2", "HTTP/3"],
    metrics: ["Estimated concurrent streams", "Loss delay proxy (ms)"],
    evaluate(a, b, p) {
      const x = a * (p === 0 ? 1 : 16);
      return [x, b * 20 * (p === 1 ? 16 : 1)];
    },
  },
  {
    id: 28,
    title: "Short ID collisions",
    group: "Storage",
    description: "Estimate birthday collision risk for random identifiers.",
    controls: [
      { label: "Code length", min: 2, max: 10, initial: 5 },
      { label: "Generated IDs", min: 100, max: 100000, initial: 10000 },
    ],
    policies: ["Random base62", "Counter"],
    metrics: ["Expected colliding pairs", "Chance of any collision (%)"],
    evaluate(a, b, p) {
      const x = p === 0 ? (b * (b - 1)) / (2 * 62 ** a) : 0;
      return [x, 100 * (1 - Math.exp(-x))];
    },
  },
  {
    id: 29,
    title: "Feed fan-out",
    group: "Messaging",
    description: "Trade write amplification against read work.",
    controls: [
      { label: "Followers", min: 10, max: 10000, initial: 1000 },
      { label: "Posts/min", min: 1, max: 100, initial: 10 },
    ],
    policies: ["Push", "Pull", "Hybrid"],
    metrics: ["Fan-out writes/min", "Read sources (proxy)"],
    evaluate(a, b, p) {
      const x = a * b * (p === 0 ? 1 : p === 1 ? 0 : 0.2);
      return [x, p === 0 ? 1 : p === 1 ? a : Math.max(1, a * 0.2)];
    },
  },
  {
    id: 30,
    title: "Chat delivery",
    group: "Messaging",
    description: "Explore retries, ordering and deduplication.",
    controls: [
      { label: "Messages", min: 100, max: 10000, initial: 1000 },
      { label: "Packet loss (%)", min: 0, max: 30, initial: 10 },
    ],
    policies: ["Arrival order", "Ordered buffer", "Ordered + dedupe"],
    metrics: ["Potential reordered messages", "Potential duplicate deliveries"],
    evaluate(a, b, p) {
      const x = p === 0 ? (a * b) / 200 : 0;
      return [x, p === 2 ? 0 : (a * b) / 100];
    },
  },
];
