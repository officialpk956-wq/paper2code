import { expect, test } from "@playwright/test";

test("architecture studio simulates traffic and scales bottlenecks", async ({
  page,
}) => {
  await page.goto("/system-design");
  const studio = page.getByRole("region", { name: "Architecture studio" });
  await expect(studio).toBeVisible();
  await studio.getByRole("button", { name: "Run traffic" }).click();
  await expect(
    studio.getByText("Capacity exceeded: Application")
  ).toBeVisible();
  await expect(studio.getByText("1,000 /s", { exact: true })).toBeVisible();
  await studio
    .locator(".react-flow__node")
    .filter({ hasText: "Application" })
    .click();
  await studio.getByLabel("Replicas", { exact: true }).fill("2");
  await expect(
    studio.getByText("Capacity exceeded: SQL database")
  ).toBeVisible();
  await studio.getByRole("button", { name: "Pause traffic" }).click();
  await expect(studio.getByText("Paused", { exact: true })).toBeVisible();
  await expect(studio.getByText("1,000 /s", { exact: true })).toBeVisible();
  await studio.getByRole("button", { name: "Reset", exact: true }).click();
  await expect(studio.getByText("Not run", { exact: true })).toHaveCount(3);
});


for (const viewport of [{width: 1440, height: 900}, {width: 1280, height: 720}]) {
  test(`studio fills desktop viewport ${viewport.width}x${viewport.height}`, async ({ page }) => {
    await page.setViewportSize(viewport);
    await page.goto('/system-design');
    const studio = page.getByRole('region', {name: 'Architecture studio'});
    await expect(studio).toBeVisible();
    const bounds = await studio.boundingBox();
    expect(bounds).not.toBeNull();
    expect(bounds!.width).toBeGreaterThan(viewport.width - 130);
    expect(bounds!.y + bounds!.height).toBeLessThanOrEqual(viewport.height + 2);
    const graph = await studio.locator('.react-flow').boundingBox();
    expect(graph!.height).toBeGreaterThan(300);
    await expect(studio.getByText('Path latency', {exact:true})).toBeInViewport();
  });
}

test('telemetry history collects samples and freezes while paused', async ({page}) => {
  await page.goto('/system-design');
  const studio = page.getByRole('region', {name: 'Architecture studio'});
  await studio.getByRole('button', {name: 'Run traffic'}).click();
  const chart = studio.getByRole('img', {name: 'Modeled request history'});
  await expect(chart).toHaveAttribute('data-samples', /^[2-9]|[1-9][0-9]$/);
  await studio.getByRole('button', {name: 'Pause traffic'}).click();
  const count = await chart.getAttribute('data-samples');
  await expect(chart).toHaveAttribute('data-samples', count!);
  await studio.getByRole('button', {name: 'Reset', exact:true}).click();
  await expect(chart).toHaveCount(0);
});

test('studio presets, playback and view controls work', async ({page}) => {
  await page.goto('/system-design');
  const studio=page.getByRole('region',{name:'Architecture studio'});
  await studio.getByLabel('Challenge').selectOption('pool');
  await expect(studio.locator('.react-flow__node')).toHaveCount(4);
  await studio.getByLabel('Playback speed').selectOption('4');
  await studio.getByRole('button',{name:'Illustrated',exact:true}).click();
  await expect(studio).toHaveAttribute('data-illustrated','true');
  await studio.getByRole('button',{name:'Run traffic'}).click();
  await expect(studio.getByRole('img',{name:'Modeled request history'})).toHaveAttribute('data-samples', /^[2-9]|[1-9][0-9]$/);
  await studio.getByRole('button',{name:'Clear',exact:true}).click();
  await expect(studio.locator('.react-flow__node')).toHaveCount(0);
});
