import { expect, test } from '@playwright/test';
test('math lab supports numerical experiments and coding practice', async ({page}) => {
  await page.goto('/learn/mathematics');
  await expect(page.getByRole('heading', {name:'Interactive mathematics lab'})).toBeVisible();
  await page.getByRole('button',{name:'Calculus & autodiff'}).click();
  await expect(page.getByText('Gradient',{exact:true})).toBeVisible();
  await page.getByRole('slider').fill('3');
  await expect(page.getByText('6',{exact:true})).toBeVisible();
  await page.getByRole('button',{name:'PyTorch'}).click();
  await expect(page.getByText(/requires_grad=True/)).toBeVisible();
  await expect(page.getByRole('link',{name:'Practice in Dojo'})).toHaveAttribute('href','/dojo/ml-gradient-descent');
});
