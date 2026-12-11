import { expect, test, type Locator } from '@playwright/test';

// Motion contract: what animates, that it finishes in a readable state, and that reduced motion opts out.
test.beforeEach(async ({ page }) => {
  await page.route('**/api/**', route => route.fulfill({ json: { leaders: [], submissions: [], papers: [] } }));
});

test('hero entrance settles fully visible with a readable headline', async ({ page }) => {
  await page.goto('/');
  const cta = page.getByRole('link', { name: 'Start with a paper' });
  await expect(cta.locator('..')).toHaveCSS('opacity', '1');
  const heading = page.getByRole('heading', { level: 1, name: /Understand the paper.*Build the model/s });
  await expect(heading).toContainText('Understand the paper.');
  await expect(heading).toContainText('Build the model.');
});

test('reduced motion disables hero entrance', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1, name: /Understand the paper.*Build the model/s })).toContainText('Build the model.');
  await expect(page.getByRole('heading', { level: 1, name: /Understand the paper.*Build the model/s }).locator('..')).toHaveCSS('animation-name', 'none');
  await expect(page.getByRole('heading', { level: 1, name: /Understand the paper.*Build the model/s }).locator('..')).toHaveCSS('opacity', '1');
});

test('the landing shows real screenshots of the running app', async ({ page }) => {
  await page.goto('/');
  const shots = page.locator('img[src*="product"], img[src*="%2Fproduct%2F"]');
  await expect(shots).toHaveCount(3);
  for (const filename of ['dojo-editor.jpg', 'dojo-list.jpg', 'paper-page.jpg']) {
    const shot = page.locator(`img[src*="${filename}"]`);
    // Hydration can replace the server-rendered node during the first scroll.
    // Retry the complete lazy-load check with a freshly resolved locator.
    await expect(async () => {
      await expect(shot).toHaveCount(1);
      await shot.scrollIntoViewIfNeeded({ timeout: 2000 });
      await expect(shot).toBeVisible();
      expect(await shot.evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth > 0)).toBe(true);
    }).toPass({ timeout: 15000 });
  }
});

test('nav dropdown opens on hover and closes again, without moving', async ({ page }) => {
  await page.goto('/');
  // CSS locators: role queries drop the items while the closed panel is visibility:hidden.
  const first = page.locator('header a[href="/learn"]').first();
  await expect(first).toBeHidden();
  await page.getByRole('button', { name: 'Learn' }).hover();
  await expect(first).toBeVisible();
  await expect(page.locator('header a[href="/labs"]').first()).toBeVisible();
  await page.mouse.move(700, 600, { steps: 8 });
  await expect(first).toBeHidden();
});

test('mobile menu slides in and is removed once closed', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto('/');
  await page.getByRole('button', { name: 'Open menu' }).click();
  const drawer = page.locator('header aside');
  await expect(drawer).toBeVisible();
  await page.getByRole('button', { name: 'Close menu' }).click();
  await expect(drawer).toHaveCount(0);
});

// The pill slides under the selected tab; it must land exactly on it.
async function expectPillUnder(pill: Locator, tab: Locator) {
  await expect.poll(async () => Math.abs((await pill.boundingBox())!.x - (await tab.boundingBox())!.x)).toBeLessThan(2);
}

test('auth tab pill slides to the selected tab and the modal still unmounts', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Sign In' }).first().click();
  const modal = page.locator('.max-w-\\[420px\\]');
  const pill = modal.locator('[data-sliding-pill]');
  // The tab bar comes first; the form's submit button is also named "Sign In".
  const signIn = modal.getByRole('button', { name: 'Sign In', exact: true }).first();
  const signUp = modal.getByRole('button', { name: 'Sign Up', exact: true }).first();
  await expectPillUnder(pill, signIn);
  await signUp.click();
  await expectPillUnder(pill, signUp);
  await page.getByRole('button', { name: 'Close', exact: true }).click();
  await expect(page.locator('form')).toHaveCount(0); // a layoutId pill here once kept the modal mounted
});

test('dojo rows finish their entrance fully visible', async ({ page }) => {
  await page.goto('/dojo');
  await expect(page.locator('a[href="/dojo/ml-sigmoid"]').first().locator('..')).toHaveCSS('opacity', '1');
});

test('papers tab pill moves between Golden Library and My Workspace', async ({ page }) => {
  await page.goto('/papers');
  const pill = page.locator('[data-sliding-pill]').first();
  const library = page.getByRole('button', { name: 'Golden Library' });
  const workspace = page.getByRole('button', { name: 'My Workspace' });
  await expectPillUnder(pill, library);
  await workspace.click();
  await expectPillUnder(pill, workspace);
});
