import {expect,test} from '@playwright/test';
test('mobile research studio exposes section navigation and labs',async({page})=>{
  await page.setViewportSize({width:390,height:844});
  await page.addInitScript(()=>localStorage.setItem('access_token','ui-fixture'));
  await page.route('**/api/**',r=>r.fulfill({json:[]}));
  await page.goto('/learn');
  const nav=page.getByRole('navigation',{name:'Curriculum sections'});
  await nav.getByRole('link',{name:'LLM internals'}).click();
  await expect(page).toHaveURL(/#llm-internals$/);
  await expect(page.getByRole('region',{name:'LLM internals lab'})).toBeVisible();
  await page.goto('/system-design');
  const studio=page.getByRole('region',{name:'Architecture studio'});
  await expect(studio).toBeVisible();
  await expect(studio.getByRole('button',{name:'Run traffic'})).toBeVisible();
  await expect(studio.getByRole('heading',{name:'Components'})).toBeVisible();
  await expect(page.getByRole('heading',{name:'System library'})).toHaveCount(0);
});
