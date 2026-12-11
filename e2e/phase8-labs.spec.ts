import {expect,test} from '@playwright/test';
test('system pipeline validates and LLM lab recalculates',async({page})=>{
  await page.addInitScript(()=>localStorage.setItem('access_token','ui-fixture'));
  await page.route('**/api/**',r=>r.fulfill({json:[]}));
  await page.goto('/system-design');
  const canvas=page.getByRole('region',{name:'ML system design canvas'});
  await canvas.getByRole('button',{name:'Remove Vector index'}).click();
  await expect(canvas.getByText('retrieve requires index earlier in the pipeline.')).toBeVisible();
  await canvas.getByRole('button',{name:'RAG preset'}).click();
  await expect(canvas.getByText('Pipeline dependency checks passed.')).toBeVisible();
  await page.goto('/learn');
  const lab=page.getByRole('region',{name:'LLM internals lab'});
  await lab.getByLabel('Bytes per element').selectOption('1');
  await expect(lab.getByText('Estimated cache: 128.0 MiB')).toBeVisible();
});
