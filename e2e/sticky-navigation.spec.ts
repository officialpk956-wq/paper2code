import { expect, test } from '@playwright/test';

test('desktop navigation remains visible as page content scrolls', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 800 });
  await page.goto('/system-design/playground');
  const sidebar = page.getByRole('navigation', { name: 'Product navigation' }).locator('..');
  await expect(sidebar).toBeVisible();
  const before = await sidebar.boundingBox();
  await page.evaluate(() => window.scrollTo(0, 600));
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(100);
  await expect.poll(async () => Math.abs((await sidebar.boundingBox())!.y - before!.y)).toBeLessThan(2);
  await expect(sidebar.getByRole('link', { name: 'System design' })).toBeVisible();
});

