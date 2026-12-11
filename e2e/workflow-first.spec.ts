import {test,expect} from '@playwright/test';
test('compact challenge discovery supports all topics and clearing filters',async({page})=>{
 await page.goto('/dojo');
 await expect(page.getByRole('button',{name:'All topics',exact:true})).toBeVisible();
 await page.getByRole('button',{name:'All topics',exact:true}).click();
 await expect(page.getByLabel('Topic',{exact:true})).toBeVisible();
 await page.getByRole('textbox',{name:'Search problems'}).fill('Dot Product');
 await expect(page.getByRole('link',{name:/#005 Dot Product/})).toBeVisible();
 await page.getByRole('button',{name:'Clear filters'}).click();
 await expect(page.getByRole('textbox',{name:'Search problems'})).toHaveValue('');
});
