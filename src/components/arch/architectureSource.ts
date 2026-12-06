/** Prefer the model's own diagram, then its authored architecture/flow description. */
export type ArchitectureBlueprint = { kind: 'diagram' | 'description'; text: string; heading: string };
export function extractArchitectureBlueprint(source?: string | null): ArchitectureBlueprint | undefined {
  if (!source) return undefined;
  const sections = source.split(/^## /m).slice(1).map(section => {
    const [heading, ...body] = section.split(/\r?\n/);
    return { heading, body: body.join('\n').trim() };
  });
  const architecture = sections.find(s => /architecture (?:diagram|blueprint)|model structure/i.test(s.heading));
  const layers = sections.find(s => /layer breakdown|layer-by-layer/i.test(s.heading));
  const flow = sections.find(s => /tensor flow/i.test(s.heading));
  for (const section of [architecture, flow]) {
    if (!section) continue;
    const diagram = section.body.match(/^```(?:text|ascii)?[ \t]*\r?\n([\s\S]*?)^```/m)?.[1];
    if (diagram && /[|\u2193\u2192+\u2500\u2502]|\b(?:input|output)\b/i.test(diagram)) return { kind: 'diagram', text: diagram.trimEnd(), heading: section.heading };
  }
  const description = [layers, architecture, flow].find(section => section?.body);
  return description?.body ? { kind: 'description', text: description.body, heading: description.heading } : undefined;
}
export function extractArchitectureDiagram(source?: string | null): string | undefined {
  const blueprint = extractArchitectureBlueprint(source);
  return blueprint?.kind === 'diagram' ? blueprint.text : undefined;
}

/** Preserve authored rows, including branches, rather than guessing graph edges. */
export function diagramCheckpoints(text: string): number[] {
  return text.split(/\r?\n/).flatMap((line, i) => /[A-Za-z]{2,}|\[[^\]]+\]/.test(line) ? [i] : []);
}
export function descriptionSteps(text: string): string[] {
  return text.split(/\r?\n/).map(line => line.trim().replace(/^(?:[-*+]\s+|\d+\.\s+|#{1,6}\s+)/, '').replace(/\*\*|`/g, '')).filter(line => line && !/^[-=|\s]+$/.test(line));
}
