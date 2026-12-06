import { expect, test } from '@playwright/test';

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem('access_token', 'ui-fixture');
    localStorage.setItem('user_profile', JSON.stringify({ name: 'Tester', email: 'test@example.com' }));
  });
  await page.route('**/api/**', route => route.fulfill({ json: { papers: [], leaders: [], submissions: [] } }));
  await page.route('**/api/papers/987', route => route.fulfill({ json: {
    title: 'Uploaded test paper', authors: 'Tester', abstract: 'Architecture excerpt', contributions: [],
  } }));
});

test('paper search filters the library and restores results when cleared', async ({ page }) => {
  await page.goto('/papers');
  const title = page.getByRole('link', { name: 'Learning Representations by Back-Propagating Errors', exact: true });
  await expect(title).toBeVisible();
  const search = page.getByRole('searchbox', { name: 'Search papers' });
  await search.fill('nonexistent-paper-title-987');
  await expect(title).toHaveCount(0);
  await expect(page.getByRole('status')).toContainText('No papers match');
  await search.fill('');
  await expect(title).toBeVisible();
  await expect(page.getByLabel('Paper tools').getByRole('link', { name: 'Extract code', exact: true })).toBeVisible();
});

for (const [tab, endpoint, payload, text] of [
  ['Knowledge Graph', 'knowledge-graph', { nodes: [{ id: 'layer', label: 'Completed graph node' }], edges: [] }, 'Completed graph node'],
  ['Blueprint', 'blueprint', { components: [{ name: 'Completed blueprint', description: 'Ready' }], confidence_score: 0.4 }, 'Completed blueprint'],
  ['Executable', 'executable-graph', { code: 'print("completed-code")', language: 'python' }, 'print("completed-code")'],
] as const) {
  test(`${tab} advances from processing to a completed result`, async ({ page }) => {
    let requests = 0;
    await page.route(`**/api/papers/987/${endpoint}`, route => route.fulfill({ json:
      ++requests === 1 ? { status: 'processing' } : { status: 'success', ...payload },
    }));
    await page.goto('/papers/987');
    await page.getByRole('button', { name: tab, exact: true }).click();
    await expect(page.getByText('Still processing...', { exact: true })).toBeVisible();
    await expect(page.getByText(text, { exact: false })).toBeVisible({ timeout: 10_000 });
    await expect(page.getByText('Still processing...', { exact: true })).toHaveCount(0);
    expect(requests).toBe(2);
    if (tab === 'Blueprint') {
      await expect(page.getByRole('alert').filter({ hasText: 'Check this blueprint against the paper' })).toBeVisible();
      await expect(page.getByRole('link', { name: 'Upload the full paper or a clearer PDF' })).toBeVisible();
    }
  });
}

test('mobile navigation expands Learn and exposes contextual tools after navigation', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await page.getByRole('button', { name: 'Open menu' }).click();
  const drawer = page.getByRole('dialog', { name: 'Navigation' });
  const learn = drawer.getByRole('button', { name: 'Learn', exact: true });
  await expect(learn).toHaveAttribute('aria-expanded', 'false');
  await expect(drawer.getByText('Tools', { exact: true })).toHaveCount(0);
  await learn.click();
  await expect(learn).toHaveAttribute('aria-expanded', 'true');
  await drawer.getByRole('link', { name: 'Architectures', exact: true }).click();
  await expect(page).toHaveURL(/\/architectures$/);
  await expect(drawer).toHaveCount(0);
  await expect(page.getByRole('link', { name: 'Compare architectures', exact: true })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Visualize your own model' })).toBeVisible();
  await page.getByRole('button', { name: 'Open menu' }).click();
  await expect(page.getByRole('button', { name: 'Close menu' })).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog', { name: 'Navigation' })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Open menu' })).toBeFocused();
});

test('upload checklist follows task stages and holds uncertain output for review', async ({ page }) => {
  let completed = false;
  await page.route('**/api/papers/upload', route => route.fulfill({ json: { task_id: 't', poll_url: '/api/tasks/t', status: 'pending' } }));
  await page.route('**/api/tasks/t', route => route.fulfill({ json: completed ? {
    status: 'completed', result: { stage: 'complete', paper_id: 987, generation_status: 'needs_review' },
  } : { status: 'running', result: { stage: 'analyzing' } } }));
  await page.goto('/papers?tab=workspace');
  await page.getByRole('checkbox').check();
  await page.locator('input[type="file"]').setInputFiles({ name: 'paper.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-fixture') });
  const progress = page.getByRole('list', { name: 'Paper processing steps' });
  await expect(progress.locator('[aria-current="step"]')).toContainText('Extract structure');
  await expect(progress.getByRole('listitem').first()).toContainText('Done');
  await expect(progress.getByRole('listitem').last()).toContainText('Waiting');
  completed = true;
  await expect(page.getByRole('heading', { name: 'Your workspace needs a review' })).toBeVisible();
  await expect(page).toHaveURL(/\/papers\?tab=workspace$/);
  await page.getByRole('link', { name: 'Review workspace' }).click();
  await expect(page).toHaveURL(/\/papers\/987$/);
});

test('scanned PDF failures explain how to recover and can be retried', async ({ page }) => {
  let attempts = 0;
  await page.route('**/api/papers/upload', route => { attempts++; return route.fulfill({ json: { task_id: 't', poll_url: '/api/tasks/t' } }); });
  await page.route('**/api/tasks/t', route => route.fulfill({ json: { status: 'failed', result: { stage: 'parsing' }, error: 'This PDF appears to be scanned or image-only. OCR is not enabled.' } }));
  await page.goto('/papers?tab=workspace');
  await page.getByRole('checkbox').check();
  await page.locator('input[type="file"]').setInputFiles({ name: 'scanned.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-fixture') });
  await expect(page.getByRole('heading', { name: "We couldn't read this PDF" })).toBeVisible();
  await expect(page.getByRole('alert').filter({ hasText: "We couldn't read this PDF" })).toContainText('selectable text');
  await page.getByRole('button', { name: 'Retry upload' }).click();
  await expect.poll(() => attempts).toBe(2);
});

test('published exercises submit to the actual paper part and unlock the next step', async ({ page }) => {
  let passed = false;
  await page.route('**/api/papers/987/challenges', route => route.fulfill({ json: [{ id: 4, title: 'Extracted model exercise', parts: [
    { id: 8, title: 'First operation', description_md: 'Implement this operation.', starter_code: 'def operation(): pass', is_locked: false, user_passed: passed },
    { id: 9, title: 'Next operation', description_md: 'Next step.', starter_code: 'pass', is_locked: !passed, user_passed: false },
  ] }] }));
  await page.route('**/api/papers/987/challenges/4/parts/8/executions', route => {
    expect(route.request().postDataJSON()).toEqual({ code: 'def operation(): return 1' });
    passed = true;
    return route.fulfill({ json: { passed: true, stdout: 'OK', xp_earned: 50 } });
  });
  await page.goto('/papers/987');
  await page.getByRole('button', { name: 'Challenges', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Next operation (locked)' })).toBeDisabled();
  await page.getByRole('button', { name: 'First operation' }).click();
  await page.getByLabel('Your solution').fill('def operation(): return 1');
  await page.getByRole('button', { name: 'Run checks' }).click();
  await expect(page.getByText(/All checks passed/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Next operation', exact: true })).toBeEnabled();
});
