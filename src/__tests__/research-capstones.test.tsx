import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { CAPSTONES, completion, readEvidence, report } from '@/components/learn/capstones/capstones';
import ResearchCapstones from '@/components/learn/capstones/ResearchCapstones';
import { getProblemBySlug } from '@/data/problems';

describe('research capstones',()=>{
  it('contains complete five-stage research workflows with real coding challenges',()=>{
    expect(CAPSTONES).toHaveLength(3);
    for(const c of CAPSTONES){
      expect(c.milestones.map(m=>m.id)).toEqual(['read','math','build','evaluate','report']);
      for(const m of c.milestones.filter(m=>m.href.startsWith('/dojo/'))) expect(getProblemBySlug(m.href.split('/').pop()!)).toBeDefined();
    }
  });
  it('sanitizes malformed storage and ignores unknown milestones',()=>{
    const c=CAPSTONES[0];
    expect(readEvidence('broken',c)).toEqual({});
    expect(readEvidence('{"read":"ok","math":5,"unknown":"bad"}',c)).toEqual({read:'ok'});
    expect(completion(c,{read:'  ',math:'evidence'})).toBe(1);
  });
  it('exports provenance and identifies missing evidence',()=>{
    const result=report(CAPSTONES[0],{read:'Paper section 3.2'});
    expect(result).toContain('Paper section 3.2');
    expect(result).toContain('not a verified grade');
    expect(result).toContain('Not recorded');
  });
  it('keeps separate project notes and restores them after remount',()=>{
    localStorage.clear();
    const first=render(<ResearchCapstones/>);
    fireEvent.change(screen.getAllByRole('textbox')[0],{target:{value:'Section 3.2'}});
    expect(screen.getByText('1/5 evidence notes recorded')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button',{name:'Investigate residual connections'}));
    expect(screen.getByText('0/5 evidence notes recorded')).toBeInTheDocument();
    first.unmount();
    render(<ResearchCapstones/>);
    expect(screen.getAllByRole('textbox')[0]).toHaveValue('Section 3.2');
  });
});
