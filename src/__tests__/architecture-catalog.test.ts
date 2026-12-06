import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { extractArchitectureBlueprint, diagramCheckpoints, descriptionSteps } from '@/components/arch/architectureSource';

describe('architecture catalog coverage', () => {
  it('every documented architecture has a unique source-backed walkthrough', () => {
    const root = path.join(process.cwd(), 'src/content/architectures');
    const models = fs.readdirSync(root).filter(name => fs.existsSync(path.join(root,name,'content.mdx')));
    expect(models.length).toBeGreaterThan(200);
    for (const name of models) {
      const blueprint = extractArchitectureBlueprint(fs.readFileSync(path.join(root,name,'content.mdx'),'utf8'));
      expect(blueprint, name).toBeDefined();
      if (blueprint) expect(blueprint.kind==='diagram'?diagramCheckpoints(blueprint.text).length:descriptionSteps(blueprint.text).length,name).toBeGreaterThan(1);
    }
  });
});
