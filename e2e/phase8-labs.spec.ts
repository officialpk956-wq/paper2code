import {expect,test} from '@playwright/test';
test('system architecture runs and LLM lab recalculates',async({page})=>{
  await page.addInitScript(()=>localStorage.setItem('access_token','ui-fixture'));
  await page.route('**/api/**',r=>r.fulfill({json:[]}));
  await page.goto('/system-design');
  const canvas=page.getByRole('region',{name:'Architecture studio'});
  await canvas.getByRole('button',{name:'Run traffic'}).click();
  await expect(canvas.getByText('Capacity exceeded: Application')).toBeVisible();
  await canvas.getByRole('button',{name:'Reset',exact:true}).click();
  await expect(canvas.getByText('Not run',{exact:true})).toHaveCount(3);
  await page.goto('/learn');
  const lab=page.getByRole('region',{name:'LLM internals lab'});
  await lab.getByLabel('Bytes per element').selectOption('1');
  await expect(lab.getByText('Estimated cache: 128.0 MiB')).toBeVisible();
});
