import { test, expect } from "@playwright/test";

const email = "profile@example.org";
const code = "EXAMPLE_1234567890123456";

async function profile(page, address = email, disabled = false) {
  const user = { id: 17, login: "rook17", email: address, role: "learner", onboarding_completed: true };
  const requests = [];
  await page.addInitScript((u) => {
    localStorage.setItem("gigachess_user", JSON.stringify(u));
    localStorage.setItem("gigachess_access", "test-token");
    localStorage.setItem("gigachess_last_ui_activity", String(Date.now()));
  }, user);
  await page.route("**/api/**", async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (path === "/api/auth/me") return route.fulfill({ json: { user } });
    if (!path.startsWith("/api/privacy/")) return route.fulfill({ json: {} });
    const body = req.postDataJSON();
    requests.push({ path, method: req.method(), body });
    if (disabled) return route.fulfill({ status: 503, json: { detail: "SMTP" } });
    if (!body.code) return route.fulfill({ status: 202, json: { status: "confirmation_required" } });
    return route.fulfill({ json: path.endsWith("/withdraw-consent") ?
      { status: "erased" } : { status: "scheduled", delete_at: "2030-01-30T12:00:00Z" } });
  });
  await page.goto("/profile");
  await page.getByRole("button", { name: "Удалить мои данные" }).click();
  const dialog = page.getByRole("dialog", { name: "Удалить мои данные" });
  await expect(dialog.getByText(/не более 10 рабочих дней/)).toBeVisible();
  await expect(dialog.getByText(/30 календарных дней/)).toBeVisible();
  return { dialog, requests };
}

for (const [title, endpoint, confirm, result] of [
  ["Отозвать согласие", "withdraw-consent", /Отозвать согласие и удалить/, /Согласие отозвано/],
  ["Удалить аккаунт", "delete-account", /Закрыть доступ/, /Доступ закрыт/],
]) {
  test(title + " в профиле с подтверждением", async ({ page }) => {
    const { dialog, requests } = await profile(page);
    const path = "/api/privacy/" + endpoint;
    await dialog.getByText(title, { exact: true }).click();
    const address = dialog.getByLabel("Почта, указанная при регистрации");
    await expect(address).toHaveValue(email);
    await expect(address).not.toBeEditable();
    expect(requests).toEqual([]);
    await dialog.getByRole("button", { name: "Получить код на почту" }).click();
    await dialog.getByLabel("Код из письма").fill(code);
    expect(requests).toEqual([{ method: "POST", path, body: { email } }]);
    await dialog.getByRole("button", { name: confirm }).click();
    await expect(dialog.getByText(result)).toBeVisible();
    expect(requests).toEqual([
      { method: "POST", path, body: { email } },
      { method: "POST", path, body: { email, code } },
    ]);
    expect(await page.evaluate(() => localStorage.getItem("gigachess_access"))).toBeNull();
  });
}

test("Отмена и Escape не отправляют запрос", async ({ page }) => {
  const { dialog, requests } = await profile(page);
  await dialog.getByText("Отозвать согласие", { exact: true }).click();
  await dialog.getByRole("button", { name: "Отмена" }).click();
  await expect(dialog).toHaveCount(0);
  await page.getByRole("button", { name: "Удалить мои данные" }).click();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  expect(requests).toEqual([]);
});

test("Без привязанной почты доступна только привязка", async ({ page }) => {
  const { dialog, requests } = await profile(page, null);
  await expect(dialog.getByRole("link", { name: "Привязать почту" })).toHaveAttribute("href", "/privacy");
  await expect(dialog.getByRole("button", { name: "Получить код на почту" })).toHaveCount(0);
  expect(requests).toEqual([]);
});

test("Отказ доставки не выглядит как успешное удаление", async ({ page }) => {
  const { dialog, requests } = await profile(page, email, true);
  await dialog.getByText("Отозвать согласие", { exact: true }).click();
  await dialog.getByRole("button", { name: "Получить код на почту" }).click();
  await expect(dialog.getByRole("alert")).toContainText("Требование не принято");
  expect(requests).toHaveLength(1);
  expect(await page.evaluate(() => localStorage.getItem("gigachess_access"))).toBeTruthy();
});
