import { expect, test } from '@playwright/test';

test('architecture tensor lab calculates and navigates on a mobile viewport', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/architectures/lenet-5');
  const lab = page.getByRole('region', { name: 'Tensor shape lab' });
  await expect(lab).toBeVisible();
  await lab.getByRole('button', {name:'Next layer'}).click();
  await expect(lab.getByRole('heading',{name:'Convolution',exact:true})).toBeVisible();
  await lab.getByLabel('Stride',{exact:true}).fill('2');
  await lab.getByRole('button',{name:'Next layer'}).click();
  await expect(lab.getByText('2 × 32 × 4 × 4',{exact:true})).toBeVisible();
  await lab.getByRole('button',{name:'Self-attention',exact:true}).click();
  await lab.getByLabel('Attention heads').fill('3');
  await expect(lab.getByRole('alert')).toContainText('divisible');
  await lab.getByRole('button',{name:'Reset dimensions'}).click();
  await expect(lab.getByRole('alert')).toHaveCount(0);
});
