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
    if (path.endsWith("/link-email")) {
      user.email = body.email;
      return route.fulfill({ json: { status: "linked" } });
    }
    return route.fulfill({ json: path.endsWith("/withdraw-consent") ?
      { status: "erased" } : { status: "scheduled", delete_at: "2030-01-30T12:00:00Z" } });
  });
  await page.goto("/profile");
  const section = page.getByRole("region", { name: "Управление аккаунтом" });
  await expect(section).toBeVisible();
  await expect(page.locator(".user-profile-actions .profile-privacy-trigger")).toHaveCount(0);
  await expect(page.locator(".user-profile-progress-section + .profile-management + .site-footer")).toHaveCount(1);
  await expect(section.getByText(/30 календарных дней/)).toBeVisible();
  return { section, requests };
}

for (const [title, endpoint, confirm, result] of [
  ["Отозвать согласие", "withdraw-consent", /Отозвать согласие и удалить/, /Согласие отозвано/],
  ["Удалить мои данные", "delete-account", /Закрыть доступ/, /Доступ закрыт/],
]) {
  test(title + " в профиле с подтверждением", async ({ page }) => {
    const { section, requests } = await profile(page);
    const path = "/api/privacy/" + endpoint;
    await section.getByRole("button", { name: title }).click();
    const dialog = page.getByRole("dialog", { name: title });
    await expect(dialog.getByText(/не более 10 рабочих дней/)).toBeVisible();
    await expect(dialog.getByText(endpoint === "delete-account" ? /30 календарных дней/ : /Восстановить их нельзя/)).toBeVisible();
    await expect(dialog.getByRole("radio")).toHaveCount(0);
    const address = dialog.getByLabel("Почта аккаунта");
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
  const { section, requests } = await profile(page);
  const dialog = page.getByRole("dialog");
  await section.getByRole("button", { name: "Отозвать согласие" }).click();
  await dialog.getByRole("button", { name: "Отмена" }).click();
  await expect(dialog).toHaveCount(0);
  await page.getByRole("button", { name: "Удалить мои данные" }).click();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  expect(requests).toEqual([]);
});

test("Привязка почты открывает действия без перезагрузки", async ({ page }) => {
  const { section, requests } = await profile(page, null);
  const remove = section.getByRole("button", { name: "Удалить мои данные" });
  const withdraw = section.getByRole("button", { name: "Отозвать согласие" });
  await expect(remove).toBeDisabled();
  await expect(withdraw).toBeDisabled();
  await section.getByRole("button", { name: "Привязать почту" }).click();
  const dialog = page.getByRole("dialog", { name: "Привязать почту" });
  const password = "test-pass";
  await dialog.getByLabel("Электронная почта").fill(email);
  await dialog.getByLabel("Текущий пароль").fill(password);
  expect(requests).toEqual([]);
  await dialog.getByRole("button", { name: "Получить код на почту" }).click();
  await dialog.getByLabel("Код из письма").fill(code);
  await dialog.getByRole("button", { name: "Подтвердить привязку" }).click();
  await dialog.getByRole("button", { name: "Готово" }).click();
  const path = "/api/privacy/link-email";
  expect(requests).toEqual([
    { method: "POST", path, body: { email, password } },
    { method: "POST", path, body: { email, password, code } },
  ]);
  await expect(section.getByText(email)).toBeVisible();
  await expect(section.getByRole("button", { name: "Привязать почту" })).toHaveCount(0);
  await expect(remove).toBeEnabled();
  await expect(withdraw).toBeEnabled();
});

test("Отказ доставки не выглядит как успешное удаление", async ({ page }) => {
  const { section, requests } = await profile(page, email, true);
  const dialog = page.getByRole("dialog");
  await section.getByRole("button", { name: "Отозвать согласие" }).click();
  await dialog.getByRole("button", { name: "Получить код на почту" }).click();
  await expect(dialog.getByRole("alert")).toContainText("Требование не принято");
  expect(requests).toHaveLength(1);
  expect(await page.evaluate(() => localStorage.getItem("gigachess_access"))).toBeTruthy();
});

test("Из формы входа открывается только восстановление, без сессии", async ({ page }) => {
  const requests = [];
  await page.route("**/api/**", route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (!path.startsWith("/api/privacy/")) return route.fulfill({ json: {} });
    const body = req.postDataJSON();
    requests.push({ path, method: req.method(), body });
    return route.fulfill({ status: body.code ? 200 : 202,
      json: { status: body.code ? "restored" : "confirmation_required" } });
  });
  await page.goto("/");
  await page.locator(".reg-btn").click();
  const modal = page.getByRole("dialog");
  await expect(modal.getByRole("link", { name: "Восстановить аккаунт" })).toHaveCount(0);
  await modal.getByRole("link", { name: "Войти" }).click();
  await modal.getByRole("link", { name: "Восстановить аккаунт" }).click();
  await expect(page).toHaveURL(/\/privacy\?action=restore-account$/);
  await expect(page.getByRole("heading", { name: "Восстановить аккаунт" })).toBeVisible();
  await expect(page.getByRole("radio")).toHaveCount(0);
  await page.getByLabel("Почта аккаунта").fill(email);
  expect(requests).toEqual([]);
  await page.getByRole("button", { name: "Получить код на почту" }).click();
  await page.getByLabel("Код из письма").fill(code);
  await page.getByRole("button", { name: "Восстановить аккаунт" }).click();
  await expect(page.getByText(/Аккаунт восстановлен/)).toBeVisible();
  const path = "/api/privacy/restore-account";
  expect(requests).toEqual([
    { method: "POST", path, body: { email } },
    { method: "POST", path, body: { email, code } },
  ]);
});

test("Общая страница не выбирает удаление по ссылке", async ({ page }) => {
  await page.goto("/privacy?action=delete-account");
  await expect(page.getByRole("heading", { name: "Аккаунт и данные" })).toBeVisible();
  await expect(page.getByRole("radio")).toHaveCount(3);
  await expect(page.locator("input:checked")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Получить код на почту" })).toHaveCount(0);
});
