import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { dot, derivative, bernoulli, gradientTrace, tensorMultiply, softmax, LABS } from '@/components/learn/math/mathCalculations';
import MathLab from '@/components/learn/math/MathLab';
import { getProblemBySlug } from '@/data/problems';
import { apiPost } from '@/lib/api';

vi.mock('@/lib/api', () => ({ apiPost: vi.fn() }));

describe('mathematics experiments', () => {
  it('computes vector and tensor multiplications', () => {
    expect(dot(1,2)).toBe(8);
    expect(tensorMultiply(1,2)).toEqual([4,5]);
    expect(dot(-2,1)).toBe(-1);
  });
  it('computes derivatives and Bernoulli limits', () => {
    expect(derivative(-2)).toBe(-4);
    expect(bernoulli(.5)).toEqual({mean:.5,variance:.25});
    expect(bernoulli(0).variance).toBe(0);
    expect(bernoulli(1).variance).toBe(0);
  });
  it('distinguishes convergent and divergent descent', () => {
    expect(Math.abs(gradientTrace(3,.2)[6])).toBeLessThan(3);
    expect(Math.abs(gradientTrace(3,1.2)[6])).toBeGreaterThan(3);
  });
  it('computes normalized stable probabilities', () => {
    const p = softmax([1000,1000,1000]);
    expect(p[0]).toBeCloseTo(1/3);
    expect(p.reduce((a,b)=>a+b,0)).toBeCloseTo(1);
    expect(softmax([1000,999])[0]).toBeCloseTo(softmax([1,0])[0]);
    expect(()=>softmax([])).toThrow();
  });
  it('links every experiment to a real coding exercise', () => {
    for (const lab of LABS) expect(getProblemBySlug(lab.problem)).toBeDefined();
  });
  it('updates numerical output and sends only selected synthetic parameters to tutor', async () => {
    vi.mocked(apiPost).mockResolvedValue({answer:'The slope is twice x.', session_id:'fixture'});
    render(<MathLab/>);
    fireEvent.click(screen.getByRole('button',{name:'Calculus & autodiff'}));
    fireEvent.change(screen.getByRole('slider'),{target:{value:'3'}});
    expect(screen.getByText('6',{exact:true})).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button',{name:'PyTorch'}));
    expect(screen.getByText(/requires_grad=True/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button',{name:'Explain with AI tutor'}));
    expect(await screen.findByText('The slope is twice x.')).toBeInTheDocument();
    expect(apiPost).toHaveBeenCalledWith('/api/tutor/messages',expect.objectContaining({context_type:'mathematics',query:expect.stringContaining('3')}),60000);
  });
});
