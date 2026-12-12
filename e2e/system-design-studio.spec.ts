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

