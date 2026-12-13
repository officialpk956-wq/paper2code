import { expect, test } from '@playwright/test';
test('learning paths resume from saved progress and link to real lessons',async({page})=>{
  await page.addInitScript(()=>localStorage.setItem('access_token','ui-fixture'));
  await page.route('**/api/**',r=>r.fulfill({json:[]}));
  await page.route('**/api/progress/learning_path',r=>r.fulfill({json:[{entity_id:'foundations:math',status:'completed'}]}));
  await page.goto('/learn');
  const section=page.getByRole('region',{name:'Structured learning paths'});
  await expect(section.getByText('1/4 steps completed')).toBeVisible();
  await expect(section.getByRole('link',{name:'Continue: Implement dot product'})).toHaveAttribute('href','/dojo/numpy-dot-product');
  await section.getByRole('button',{name:'Transformer engineering'}).click();
  await expect(section.getByText('0/6 steps completed')).toBeVisible();
});
