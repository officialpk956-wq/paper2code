import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';
import PapersListClient from '@/app/(protected)/papers/PapersListClient';
import WorkspacePaperClient from '@/app/(protected)/papers/[id]/WorkspacePaperClient';
import { PaperChallenges } from '@/components/paper/PaperChallenges';
import { apiGet, apiPost, apiPostForm, isLoggedIn } from '@/lib/api';

const { push } = vi.hoisted(() => ({ push: vi.fn() }));
vi.mock('next/navigation', () => ({ useRouter: () => ({ push }), useSearchParams: () => new URLSearchParams('tab=workspace') }));
vi.mock('@/lib/api', () => ({ apiGet: vi.fn(), apiPost: vi.fn(), apiPostForm: vi.fn(), isLoggedIn: vi.fn(), SANDBOX_REQUEST_TIMEOUT_MS: 150000 }));
vi.mock('next/dynamic', () => ({ default: () => () => <div>Code editor</div> }));
vi.mock('@monaco-editor/react', () => ({ loader: { config: vi.fn() } }));

const get = vi.mocked(apiGet), post = vi.mocked(apiPost), upload = vi.mocked(apiPostForm);
const summary = { title: 'Uploaded paper', authors: 'Audit', abstract: 'Abstract', contributions: [] };

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(isLoggedIn).mockReturnValue(true);
  get.mockResolvedValue({ papers: [] });
  upload.mockResolvedValue({ task_id: 't', poll_url: '/api/tasks/t' });
});
afterEach(() => vi.useRealTimers());

test('search filters both library and workspace papers, including empty results', async () => {
  get.mockResolvedValue({ papers: [
    { id: 1, title: 'Unique uploaded paper', authors: 'Alice' },
    { id: 2, title: 'Other uploaded paper', authors: 'Bob' },
  ] });
  render(<PapersListClient />);
  await screen.findByText('Unique uploaded paper');
  const search = screen.getByRole('searchbox', { name: 'Search papers' });
  fireEvent.change(search, { target: { value: 'alice' } });
  expect(screen.getByText('Unique uploaded paper')).toBeInTheDocument();
  expect(screen.queryByText('Other uploaded paper')).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Golden Library' }));
  fireEvent.change(search, { target: { value: 'nonexistent-title-987' } });
  expect(screen.getByRole('status')).toHaveTextContent('No papers match');
  expect(screen.queryByText('Learning Representations by Back-Propagating Errors')).not.toBeInTheDocument();
  fireEvent.change(search, { target: { value: 'Learning Representations by Back-Propagating Errors' } });
  expect(screen.getByText('Learning Representations by Back-Propagating Errors')).toBeInTheDocument();
});

describe.each([
  ['Knowledge Graph', 'knowledge-graph', { nodes: [{ id: 'layer', label: 'Finished graph layer' }], edges: [] }, 'Finished graph layer'],
  ['Blueprint', 'blueprint', { components: [{ name: 'Finished blueprint layer', description: 'Complete' }] }, 'Finished blueprint layer'],
  ['Executable', 'executable-graph', { code: 'print("finished-code")' }, 'print("finished-code")'],
] as const)('%s processing', (tab, endpoint, completed, text) => {
  test('refreshes processing data and stops after success', async () => {
    let requests = 0;
    get.mockImplementation(async url => {
      if (url === `/api/papers/987/${endpoint}`) return ++requests === 1 ? { status: 'processing' } : { status: 'success', ...completed };
      return summary;
    });
    render(<WorkspacePaperClient id="987" />);
    await screen.findByText('Uploaded paper');
    vi.useFakeTimers();
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: tab, exact: true })); });
    expect(screen.getByText('Still processing...')).toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(3100); });
    expect(screen.getByText(text, { exact: false })).toBeInTheDocument();
    expect(screen.queryByText('Still processing...')).not.toBeInTheDocument();
    await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
    expect(requests).toBe(2);
  });
});

test('processing failures stop automatic requests and offer a working retry', async () => {
  let requests = 0;
  get.mockImplementation(async url => {
    if (url.endsWith('/knowledge-graph')) {
      requests++;
      if (requests === 1) return { status: 'processing' };
      if (requests === 2) throw new Error('Connection interrupted');
      return { status: 'success', nodes: [{ id: 'a', label: 'Recovered graph' }], edges: [] };
    }
    return summary;
  });
  render(<WorkspacePaperClient id="987" />);
  await screen.findByText('Uploaded paper');
  vi.useFakeTimers();
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Knowledge Graph', exact: true })); });
  expect(screen.getByText('Still processing...')).toBeInTheDocument();
  await act(async () => { await vi.advanceTimersByTimeAsync(3100); });
  expect(screen.getByRole('alert')).toHaveTextContent('Connection interrupted');
  await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
  expect(requests).toBe(2);
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Retry loading' })); });
  expect(screen.getByText('Recovered graph')).toBeInTheDocument();
});

test('upload parse failures explain recovery and retain retry', async () => {
  get.mockImplementation(async url => url === '/api/papers' ? { papers: [] } : {
    status: 'failed', result: { stage: 'parsing' }, error: 'Failed to parse PDF: corrupt document',
  });
  const { container } = render(<PapersListClient />);
  fireEvent.click(await screen.findByRole('checkbox'));
  fireEvent.change(container.querySelector('input[type="file"]')!, {
    target: { files: [new File(['%PDF'], 'damaged.pdf', { type: 'application/pdf' })] },
  });
  expect(await screen.findByRole('heading', { name: "We couldn't read this PDF" })).toBeInTheDocument();
  expect(screen.getByRole('alert')).toHaveTextContent('selectable text');
  expect(screen.getByRole('button', { name: 'Choose another PDF' })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Retry upload' })).toBeInTheDocument();
  expect(push).not.toHaveBeenCalled();
});

test('unverified completed uploads pause for review instead of silently redirecting', async () => {
  get.mockImplementation(async url => url === '/api/papers' ? { papers: [] } : {
    status: 'completed', result: { stage: 'complete', paper_id: 987, generation_status: 'needs_review' },
  });
  const { container } = render(<PapersListClient />);
  fireEvent.click(await screen.findByRole('checkbox'));
  fireEvent.change(container.querySelector('input[type="file"]')!, {
    target: { files: [new File(['%PDF'], 'uncertain.pdf', { type: 'application/pdf' })] },
  });
  expect(await screen.findByRole('heading', { name: 'Your workspace needs a review' })).toBeInTheDocument();
  expect(screen.getByRole('link', { name: 'Review workspace' })).toHaveAttribute('href', '/papers/987');
  expect(push).not.toHaveBeenCalled();
});

test('new papers fetch their own exercises and never claim generic exercises are derived', async () => {
  get.mockImplementation(async url => url.endsWith('/challenges') ? [] : summary);
  render(<WorkspacePaperClient id="987" />);
  await screen.findByText('Uploaded paper');
  fireEvent.click(screen.getByRole('button', { name: 'Challenges', exact: true }));
  expect(await screen.findByText('No exercises published for this paper yet')).toBeInTheDocument();
  expect(get).toHaveBeenCalledWith('/api/papers/987/challenges');
  expect(screen.queryByText('Scaled Dot-Product Attention')).not.toBeInTheDocument();
});

test('published exercises run the selected paper part and refresh unlocks after passing', async () => {
  let passed = false;
  get.mockImplementation(async () => [{ id: 4, title: 'Actual paper exercise', parts: [
    { id: 8, title: 'First part', description_md: 'Implement the extracted operation.', starter_code: 'def operation(): pass', user_passed: passed, is_locked: false },
    { id: 9, title: 'Second part', description_md: 'Next operation', starter_code: 'pass', user_passed: false, is_locked: !passed },
  ] }]);
  post.mockImplementation(async () => { passed = true; return { passed: true, stdout: 'OK', xp_earned: 50 }; });
  render(<PaperChallenges paperId="987" />);
  expect(await screen.findByRole('button', { name: 'Second part (locked)' })).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'First part' }));
  fireEvent.change(screen.getByLabelText('Your solution'), { target: { value: 'def operation(): return 1' } });
  fireEvent.click(screen.getByRole('button', { name: 'Run checks' }));
  await waitFor(() => expect(post).toHaveBeenCalledWith('/api/papers/987/challenges/4/parts/8/executions', { code: 'def operation(): return 1' }, 150000));
  expect(await screen.findByRole('button', { name: 'Second part', exact: true })).toBeEnabled();
  expect(screen.getByText(/All checks passed/)).toBeInTheDocument();
});

test('paper challenge drafts survive remount and show completion status', async () => {
  get.mockResolvedValue([{ id: 4, title: 'Draft exercise', parts: [
    { id: 18, title: 'Draft part', description_md: 'Implement.', starter_code: 'pass', user_passed: true, is_locked: false },
  ] }]);
  const first = render(<PaperChallenges paperId="988" />);
  expect(await screen.findByText('1 of 1 parts completed')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Draft part (passed)' }));
  fireEvent.change(screen.getByLabelText('Your solution'), { target: { value: '' } });
  first.unmount();
  render(<PaperChallenges paperId="988" />);
  fireEvent.click(await screen.findByRole('button', { name: 'Draft part (passed)' }));
  expect(screen.getByLabelText('Your solution')).toHaveValue('');
  expect(screen.getByRole('button', { name: 'Run checks' })).toBeDisabled();
});
