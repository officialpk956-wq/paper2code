import { expect, test } from '@playwright/test';

test('capstones connect research to practice and retain evidence across reload',async({page})=>{
  await page.goto('/learn');
  const section=page.getByRole('region',{name:'Research capstones'});
  await expect(section).toBeVisible();
  await expect(section.getByRole('link',{name:'Open coding challenge'})).toHaveAttribute('href','/dojo/transformer-scaled-dot-product-attention');
  await section.getByRole('textbox').first().fill('Synthetic evidence: section 3.2');
  await expect(section.getByText('1/5 evidence notes recorded')).toBeVisible();
  await page.reload();
  await expect(section.getByRole('textbox').first()).toHaveValue('Synthetic evidence: section 3.2');
  await section.getByRole('button',{name:'Investigate residual connections'}).click();
  await expect(section.getByText('0/5 evidence notes recorded')).toBeVisible();
});
