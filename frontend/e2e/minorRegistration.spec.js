import { test, expect } from "@playwright/test";

const version = "a".repeat(64);
const email = "rook@school.example";
const guardian = "guardian@school.example";

test("Возраст управляет адресами и согласиями, заявка не даёт сессию", async ({ page }) => {
  const submitted = [];
  await page.route("**/api/**", route => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/consent-version") return route.fulfill({ json: { version } });
    if (path === "/api/auth/register") {
      submitted.push(route.request().postDataJSON());
      return route.fulfill({ status: 202, json: { status: "confirmation_required" } });
    }
    return route.fulfill({ json: {} });
  });
  await page.goto("/");
  await page.locator(".reg-btn").click();
  const dialog = page.getByRole("dialog", { name: "Регистрация" });
  const age = dialog.getByLabel("Количество полных лет");
  const boxes = dialog.getByRole("checkbox");
  const second = dialog.getByLabel("Почта законного представителя");
  await age.fill("13");
  await expect(boxes).toHaveCount(2);
  await expect(dialog.getByText(/Как законный представитель принимаю/)).toBeVisible();
  await second.fill(guardian);
  await boxes.first().check();
  await boxes.last().check();
  await age.fill("18");
  await expect(second).toHaveCount(0);
  await expect(boxes).toHaveCount(1);
  await expect(boxes.first()).not.toBeChecked();
  await age.fill("14");
  await expect(boxes).toHaveCount(3);
  await expect(second).toHaveValue("");
  await dialog.getByPlaceholder("Введите логин").fill("rook_test");
  await dialog.getByPlaceholder("Минимум 8 символов").fill("RookPawn99");
  await dialog.getByLabel("Детская почта").fill(email);
  const submit = dialog.getByRole("button", { name: "Зарегистрироваться" });
  await boxes.nth(1).check();
  await expect(submit).toBeDisabled();
  await boxes.first().check();
  await submit.click();
  expect(submitted).toHaveLength(0);
  await second.fill(guardian);
  await submit.click();
  await expect(page.getByRole("heading", { name: "Проверьте детскую почту" })).toBeVisible();
  expect(submitted).toHaveLength(1);
  expect(submitted[0]).toMatchObject({ email, age: 14, guardian_email: guardian, personal: true,
    representative: false, child_mailbox: true, document_version: version });
  expect(await page.evaluate(() => localStorage.getItem("gigachess_access"))).toBeNull();
});

test("Ссылка требует подтверждения, ключ исчезает из адресной строки", async ({ page }) => {
  const token = "B".repeat(43);
  const submitted = [];
  await page.route("**/api/auth/confirm-registration", route => {
    submitted.push(route.request().postDataJSON());
    return route.fulfill({ json: { status: "activated" } });
  });
  await page.goto("/confirm-registration#" + token);
  const button = page.getByRole("button", { name: "Подтвердить регистрацию" });
  await expect(button).toBeVisible();
  await expect(page).toHaveURL(/\/confirm-registration$/);
  expect(submitted).toEqual([]);
  await button.click();
  await expect(page.getByText(/Почта подтверждена/)).toBeVisible();
  expect(submitted).toEqual([{ token }]);
});

test("Восстановление пароля по коду", async ({ page }) => {
  const submitted = [];
  await page.route("**/api/privacy/reset-password", route => {
    const body = route.request().postDataJSON();
    submitted.push(body);
    return route.fulfill({ status: body.code ? 200 : 202,
      json: { status: body.code ? "password_changed" : "confirmation_required" } });
  });
  await page.goto("/privacy?action=reset-password");
  await page.getByLabel("Почта аккаунта").fill(email);
  await page.getByText("Получить код на почту").click();
  const code = "A".repeat(24);
  await page.getByLabel("Код из письма").fill(code);
  await page.getByLabel("Новый пароль").fill("NewPass543");
  await page.getByText("Сохранить новый пароль").click();
  await expect(page.getByText(/Пароль изменён/)).toBeVisible();
  expect(submitted).toEqual([{ email }, { email, code, new_password: "NewPass543" }]);
});

test("С 18 лет один адрес, до подтверждения входа нет", async ({ page }) => {
  const submitted = [];
  const linked = [];
  await page.route("**/api/**", route => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/consent-version") return route.fulfill({ json: { version } });
    if (path === "/api/chess-profile/link") linked.push(path);
    if (path === "/api/auth/register") {
      submitted.push(route.request().postDataJSON());
      return route.fulfill({ status: 202, json: { status: "confirmation_required", expires_in: 86400 } });
    }
    return route.fulfill({ json: {} });
  });
  await page.goto("/");
  await page.locator(".reg-btn").click();
  const dialog = page.getByRole("dialog", { name: "Регистрация" });
  await dialog.getByLabel("Количество полных лет").fill("18");
  await expect(dialog.locator('input[type="email"]')).toHaveCount(1);
  await dialog.getByPlaceholder("Введите логин").fill("chess_adult");
  await dialog.getByLabel("Электронная почта").fill(email);
  await dialog.getByPlaceholder("Минимум 8 символов").fill("TestPassword61");
  await dialog.getByPlaceholder("Ваш ник на платформе").fill("chess_rook");
  await dialog.getByRole("checkbox").check();
  await dialog.getByRole("button", { name: "Зарегистрироваться" }).click();
  await expect(page.getByRole("heading", { name: "Проверьте почту" })).toBeVisible();
  await expect(page.getByText(email, { exact: true })).toBeVisible();
  expect(submitted).toEqual([{ login: "chess_adult", age: 18, email, password: "TestPassword61",
    personal: true, document_version: version, chess_profile: { platform: "lichess", username: "chess_rook" } }]);
  expect(linked).toEqual([]);
  expect(await page.evaluate(() => localStorage.getItem("gigachess_access"))).toBeNull();
  await page.getByText("Перейти ко входу").click();
  await expect(page.getByPlaceholder("Введите пароль")).toHaveValue("");
});
