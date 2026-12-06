import { describe, expect, it } from 'vitest';
import { extractArchitectureDiagram } from '@/components/arch/architectureSource';

describe('architecture source diagrams', () => {
  it('keeps branches and alignment from the authored diagram', () => {
    const diagram = '[ Input ]\n  |\n  +-- [ Group 1 ]\n  +-- [ Group 2 ]';
    expect(extractArchitectureDiagram('## 4. Architecture Diagram Data\n```text\n'+diagram+'\n```\n## 5. Layers\n')).toBe(diagram);
  });
  it('does not mistake unrelated code for a diagram', () => {
    expect(extractArchitectureDiagram('## Training\n```python\nprint(1)\n```')).toBeUndefined();
  });
});
