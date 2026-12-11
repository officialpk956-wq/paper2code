import { describe, expect, it } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import TensorLab from '@/components/arch/TensorLab';
import { defaults, tensorStages } from '@/components/arch/tensorMath';

describe('tensor shape arithmetic', () => {
  it('calculates convolution dimensions and biased weights', () => {
    const stages = tensorStages('convolution', {...defaults, size: 9, stride: 2, padding: 0});
    expect(stages[1].shape).toEqual([2,32,4,4]);
    expect(stages[1].parameters).toBe(32*(16*9+1));
    expect(stages.at(-1)?.shape).toEqual([2,32]);
  });
  it('calculates attention heads, scores and projections', () => {
    const stages = tensorStages('attention', defaults);
    expect(stages[1].shape).toEqual([2,4,8,4]);
    expect(stages[2].shape).toEqual([2,4,8,8]);
    expect(stages.at(-1)?.shape).toEqual([2,8,16]);
    expect(stages.reduce((sum,s)=>sum+s.parameters,0)).toBe(4*16*17);
  });
  it('validates incompatible and nonfinite inputs', () => {
    expect(()=>tensorStages('attention',{...defaults,heads:3})).toThrow('divisible');
    expect(()=>tensorStages('convolution',{...defaults,kernel:20})).toThrow('Kernel');
    expect(()=>tensorStages('linear',{...defaults,batch:NaN})).toThrow();
    expect(()=>tensorStages('linear',{...defaults,width:257})).toThrow();
  });
  it('calculates dense layer weights', () => {
    expect(tensorStages('linear',defaults)[1]).toMatchObject({shape:[2,32],parameters:544});
  });
});

it('walks through layers, reports invalid input and resets dimensions', () => {
  render(<TensorLab initialMode="attention"/>);
  fireEvent.click(screen.getByRole('button',{name:'Next layer'}));
  expect(screen.getByRole('heading',{name:'Query / key / value projection (each)'})).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText('Attention heads'),{target:{value:'3'}});
  expect(screen.getByRole('alert')).toHaveTextContent('divisible');
  fireEvent.click(screen.getByRole('button',{name:'Reset dimensions'}));
  expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  expect(screen.getByRole('heading',{name:'Token embeddings'})).toBeInTheDocument();
});
