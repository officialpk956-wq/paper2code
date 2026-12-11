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
  await page.getByRole('navigation',{name:'System design sections'}).getByRole('link',{name:'System library'}).click();
  await expect(page).toHaveURL(/#system-library$/);
  await expect(page.getByRole('heading',{name:'System library'})).toBeVisible();
});
