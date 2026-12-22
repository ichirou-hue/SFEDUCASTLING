import test from "node:test";
import assert from "node:assert/strict";
import { adminErrorMessage, adminNumberFormat, formatAdminBytes, formatAdminDateTime } from "../src/adminFormat.js";

test("adminErrorMessage unwraps string detail and hides 422 arrays", () => {
  const detailError = { response: { status: 422, data: { detail: "Некорректное значение" } } };
  assert.equal(adminErrorMessage(detailError, { fallback: "Fallback" }), "Некорректное значение");

  const arrayError = {
    message: "Request failed with status code 422",
    response: { status: 422, data: { detail: [{ loc: ["query", "days"], msg: "bad" }] } },
  };
  assert.equal(adminErrorMessage(arrayError, { fallback: "Fallback" }), "Request failed with status code 422");
  assert.equal(
    adminErrorMessage({ response: { status: 422, data: { detail: [] } } }, { fallback: "Fallback" }),
    "Fallback",
  );
});

test("adminErrorMessage maps auth statuses and forbidden message", () => {
  assert.equal(adminErrorMessage({ response: { status: 401 } }), "Сессия истекла. Войдите снова.");
  assert.equal(
    adminErrorMessage({ response: { status: 403 } }, { forbidden: "Нужны права администратора", fallback: "X" }),
    "Нужны права администратора",
  );
  assert.equal(adminErrorMessage({ response: { status: 500 } }, { fallback: "Не удалось" }), "Не удалось");
});

test("formatAdminDateTime renders empty and broken values as dash", () => {
  assert.equal(formatAdminDateTime(null), "—");
  assert.equal(formatAdminDateTime("not-a-date"), "—");
  assert.match(formatAdminDateTime("2026-01-02T03:04:05Z", { seconds: true }), /2026/);
});

test("formatAdminBytes renders sizes and guards bad values", () => {
  assert.equal(formatAdminBytes(null), "—");
  assert.equal(formatAdminBytes("nope"), "—");
  assert.equal(formatAdminBytes(512), "512 Б");
  assert.equal(formatAdminBytes(2048), "2.0 КБ");
  assert.equal(formatAdminBytes(32 * 1024 * 1024), "32 МБ");
});
