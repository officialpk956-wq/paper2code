import { describe, expect, it } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import traces from '@/data/content/executedArchitectureTraces.json';
import ExecutedTensorTrace from '@/components/arch/ExecutedTensorTrace';

describe('executed architecture traces', () => {
  it('preserves shape continuity and parameter totals for every recorded model', () => {
    for (const trace of Object.values(traces)) {
      expect(trace.stages[0].input).toEqual(trace.input);
      expect(trace.stages.at(-1)?.output).toEqual(trace.output);
      expect(trace.stages.reduce((sum,s)=>sum+s.parameters,0)).toBe(trace.parameters);
      trace.stages.forEach((s,i)=>{if(i) expect(s.input).toEqual(trace.stages[i-1].output);});
    }
    expect(traces.vgg16.parameters).toBe(138357544);
    expect(traces['lenet-5'].output).toEqual([1,10]);
  });
  it('selects a real recorded layer and distinguishes unsupported models', () => {
    const {rerender}=render(<ExecutedTensorTrace key="lenet-5" slug="lenet-5"/>);
    expect(screen.getByRole('heading',{name:'1. Conv2d'})).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button',{name:'Next executed layer'}));
    expect(screen.getByRole('heading',{name:'2. Tanh'})).toBeInTheDocument();
    rerender(<ExecutedTensorTrace key="unknown" slug="unknown"/>);
    expect(screen.getByText(/not yet available/)).toBeInTheDocument();
  });
});
