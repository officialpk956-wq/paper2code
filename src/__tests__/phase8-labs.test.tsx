import {describe,it,expect} from 'vitest';
import {render,screen,fireEvent} from '@testing-library/react';
import {attention,kvCacheBytes,evaluatePipeline,PRESETS,weightedValue} from '@/components/learn/systems/labMath';
import SystemCanvas from '@/components/learn/systems/SystemCanvas';
import LLMInternals from '@/components/learn/systems/LLMInternals';
describe('phase 8 labs',()=>{
  it('enforces causal masking and computes normalized weighted values',()=>{
    const weights=attention([1,1,999],1,1);
    expect(weights).toEqual([0.5,0.5,0]);
    expect(weightedValue(weights,[2,4,100])).toBe(3);
    expect(kvCacheBytes(2048,32,8,128,2)).toBe(268435456);
  });
  it('validates stage ordering and scales throughput',()=>{
    expect(evaluatePipeline(PRESETS.RAG,2,20).errors).toEqual([]);
    expect(evaluatePipeline(PRESETS.RAG,4,20).capacity).toBe(2*evaluatePipeline(PRESETS.RAG,2,20).capacity);
    expect(evaluatePipeline(['retrieve','monitor'],1,10).errors).toContain('retrieve requires index earlier in the pipeline.');
  });
  it('updates dependency feedback when removing stages',()=>{
    render(<SystemCanvas/>);
    fireEvent.click(screen.getByRole('button',{name:'Remove Vector index'}));
    expect(screen.getByText('retrieve requires index earlier in the pipeline.')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button',{name:'RAG preset'}));
    expect(screen.getByText('Pipeline dependency checks passed.')).toBeInTheDocument();
  });
  it('updates masking and cache size',()=>{
    render(<LLMInternals/>);
    expect(screen.getByText('Estimated cache: 256.0 MiB')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Bytes per element'),{target:{value:'1'}});
    expect(screen.getByText('Estimated cache: 128.0 MiB')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Query position'),{target:{value:'0'}});
    expect(screen.getByText('Masked · value 3')).toBeInTheDocument();
  });
});
