import { expect, test } from '@playwright/test';

// Role-based: React streams each route inside a hidden segment first, and getByText would count that copy too.
const notice = (page: import('@playwright/test').Page) => page.getByRole('paragraph').filter({ hasText: /Saved only in this browser/ });

for (const feature of ['guided', 'dojo']) {
  test(`${feature} discloses local-only storage and restores it on reload`, async ({ page }) => {
    await page.addInitScript(() => {
      localStorage.setItem('access_token', 'ui-fixture');
      localStorage.setItem('user_profile', JSON.stringify({ name: 'Tester', email: 'test@example.com' }));
    });
    await page.route('**/api/**', route => route.fulfill({ json: {} }));
    await page.goto(feature === 'guided' ? '/papers/resnet/implement' : '/dojo/ml-sigmoid');
    if (feature === "dojo") {
      await page.getByText("Drafts saved in this browser", { exact: true }).click();
      await expect(page.getByText(/Code drafts and notes are not synced/)).toBeVisible();
    } else await expect(notice(page)).toBeVisible();
    if (feature === 'guided') {
      await page.evaluate(() => localStorage.setItem('impl_resnet_v1', JSON.stringify({ completed: [0] })));
    } else {
      // The banner is in the server-rendered HTML, so it shows before hydration. Wait for the editor
      // to mount, otherwise the page's own save of the starter code can land after this seed.
      await expect(page.locator('.monaco-editor')).toBeVisible();
      await page.evaluate(() => localStorage.setItem('code_ml-sigmoid', '# local draft fixture'));
    }
    await page.reload();
    if (feature === "dojo") {
      await page.getByText("Drafts saved in this browser", { exact: true }).click();
      await expect(page.getByText(/Code drafts and notes are not synced/)).toBeVisible();
    } else await expect(notice(page)).toBeVisible();
    if (feature === 'guided') await expect(page.getByText(/1\/\d+ steps complete/)).toBeVisible();
    else await expect(page.locator('.monaco-editor')).toContainText('# local draft fixture');
  });
}
