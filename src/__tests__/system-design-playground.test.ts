import { describe, expect, it } from "vitest";
import { labs } from "@/components/system-design/playground/labs";
describe("system design playground", () => {
  it("contains 30 unique labs", () => {
    expect(labs.map((l) => l.id)).toEqual(
      Array.from({ length: 30 }, (_, i) => i + 1)
    );
  });
  for (const lab of labs)
    it(lab.title + " returns finite deterministic metrics", () => {
      for (const a of [
        lab.controls[0].min,
        lab.controls[0].initial,
        lab.controls[0].max,
      ])
        for (const b of [
          lab.controls[1].min,
          lab.controls[1].initial,
          lab.controls[1].max,
        ])
          for (let p = 0; p < lab.policies.length; p++) {
            const result = lab.evaluate(a, b, p);
            expect(result.every((n) => Number.isFinite(n) && n >= 0)).toBe(
              true
            );
            expect(lab.evaluate(a, b, p)).toEqual(result);
          }
    });
  it("quorum overlap rules", () =>
    expect(labs[4].evaluate(3, 3, 0)[0]).toBe(0));
  it("fencing rejects stale writes", () =>
    expect(labs[14].evaluate(100, 200, 1)).toEqual([0, 1]));
});
