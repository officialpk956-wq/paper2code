import { describe, expect, it } from "vitest";
import {
  componentData,
  simulate,
  type Kind,
} from "@/components/system-design/simulation";
const nodes = (...kinds: Kind[]) =>
  kinds.map((kind, i) => ({ id: String(i), data: componentData(kind) }));
const links = (...pairs: [number, number][]) =>
  pairs.map(([source, target]) => ({
    source: String(source),
    target: String(target),
  }));
describe("architecture capacity model", () => {
  it("reports a saturated downstream service and dropped throughput", () => {
    const r = simulate(nodes("client", "service"), links([0, 1]), 2000);
    expect(r.completed).toBe(1000);
    expect(r.bottlenecks).toEqual(["Application"]);
    expect(r.latency).toBe(35);
  });
  it("scales replicas", () => {
    const n = nodes("client", "service");
    n[1].data.replicas = 2;
    expect(simulate(n, links([0, 1]), 2000).completed).toBe(2000);
  });
  it("splits and merges traffic without double counting", () => {
    const r = simulate(
      nodes("client", "service", "service", "database"),
      links([0, 1], [0, 2], [1, 3], [2, 3]),
      800
    );
    expect(r.completed).toBe(800);
    expect(r.stats["1"].input).toBe(400);
  });
  it("detects cycles", () => {
    const r = simulate(
      nodes("client", "service", "database"),
      links([0, 1], [1, 2], [2, 1]),
      100
    );
    expect(r.valid).toBe(false);
    expect(r.warnings.join(" ")).toContain("feedback loop");
  });
  it("reports disconnected nodes", () => {
    const r = simulate(nodes("client", "service", "cache"), links([0, 1]), 100);
    expect(r.warnings.join(" ")).toContain("not reachable");
  });
  it("requires client traffic", () => {
    expect(simulate(nodes("service"), [], 100).valid).toBe(false);
  });
});

