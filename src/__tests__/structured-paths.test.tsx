import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { PATHS, completedSteps, nextStep, stepKey } from '@/components/learn/paths/learningPaths';
import StructuredPaths from '@/components/learn/paths/StructuredPaths';
import { apiGet, apiPost, isLoggedIn } from '@/lib/api';
import { getProblemBySlug } from '@/data/problems';
vi.mock('@/lib/api',()=>({apiGet:vi.fn(),apiPost:vi.fn(),isLoggedIn:vi.fn()}));
describe('structured paths',()=>{
  it('uses real coding exercises and unique step IDs',()=>{
    const keys=PATHS.flatMap(p=>p.steps.map(s=>stepKey(p,s)));
    expect(new Set(keys).size).toBe(keys.length);
    for(const p of PATHS)for(const s of p.steps.filter(s=>s.href.startsWith('/dojo/')))expect(getProblemBySlug(s.href.split('/').pop()!)).toBeDefined();
  });
  it('resumes the first incomplete step and ignores unknown rows',()=>{
    const p=PATHS[0];const done=completedSteps([{entity_id:'foundations:math',status:'completed'},{entity_id:'unknown',status:'completed'}]);
    expect(done.size).toBe(1);expect(nextStep(p,done)?.id).toBe('dot');
  });
  it('saves progress through the authenticated API',async()=>{
    vi.mocked(isLoggedIn).mockReturnValue(true);vi.mocked(apiGet).mockResolvedValue([]);vi.mocked(apiPost).mockResolvedValue({});
    render(<StructuredPaths/>);
    await waitFor(()=>expect(screen.getAllByRole('checkbox')[0]).toBeEnabled());
    fireEvent.click(screen.getAllByRole('checkbox')[0]);
    expect(await screen.findByText('1/4 steps completed')).toBeInTheDocument();
    expect(apiPost).toHaveBeenCalledWith('/api/progress/learning_path/foundations%3Amath',{status:'completed'});
  });
});
