import { describe, expect, it, vi, beforeEach } from 'vitest';
import { submissionIdentity } from '@/lib/dojo-idempotency';
import { apiPost } from '@/lib/api';

describe('Dojo submission idempotency', () => {
  beforeEach(() => localStorage.clear());
  it('reuses the key after a timeout and allocates a new key for edited code or a completed attempt', () => {
    const generate = vi.fn().mockReturnValueOnce('one').mockReturnValueOnce('two').mockReturnValueOnce('three');
    const payload = { problem_id: 'p', code: 'x' };
    const first = submissionIdentity(null, payload, generate);
    expect(submissionIdentity(first, { ...payload }, generate)).toBe(first);
    expect(submissionIdentity(first, { ...payload, code: 'y' }, generate).key).toBe('two');
    expect(submissionIdentity(null, payload, generate).key).toBe('three');
    expect(generate).toHaveBeenCalledTimes(3);
  });
  it('preserves the key and body across authentication refresh', async () => {
    localStorage.setItem('access_token', 'expired');
    localStorage.setItem('refresh_token', 'refresh');
    const requests: RequestInit[] = [];
    global.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      if (url.includes('/auth/refresh')) return new Response(JSON.stringify({access_token:'fresh',refresh_token:'rotated'}));
      requests.push(init);
      return requests.length === 1 ? new Response('{}', {status:401}) : new Response(JSON.stringify({status:'completed'}));
    });
    const payload = {problem_id:'p',code:'x'};
    await expect(apiPost('/api/dojo/code-submissions', payload, undefined, 'same-key')).resolves.toEqual({status:'completed'});
    expect(requests.map(r => new Headers(r.headers).get('Idempotency-Key'))).toEqual(['same-key','same-key']);
    expect(requests.map(r => r.body)).toEqual([JSON.stringify(payload),JSON.stringify(payload)]);
  });
});
