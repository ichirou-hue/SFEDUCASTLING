import { test, expect } from "@playwright/test";

const path = "/api/analyze-image";
const id = "a".repeat(32);
const fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";

test("Очередь распознавания, отмена, восстановление статуса и повтор", async ({ page }) => {
  const user = { id: 8, role: "admin", login: "admin", is_admin: true, onboarding_completed: true };
  await page.addInitScript(u => {
    localStorage.setItem("gigachess_user", JSON.stringify(u));
    localStorage.setItem("gigachess_access", "test-token");
    localStorage.setItem("gigachess_last_ui_activity", String(Date.now()));
  }, user);
  let status = "running";
  let uploads = 0;
  let retries = 0;
  await page.route("**/api/**", async route => {
    const req = route.request();
    const url = new URL(req.url()).pathname;
    if (url === "/api/auth/me") return route.fulfill({ json: { user } });
    if (!url.startsWith(path)) return route.fulfill({ json: {} });
    const job = { job_id: id, attempts: 1, max_attempts: 3 };
    if (url === path && req.method() === "POST") {
      expect(req.headers()["content-type"]).toContain("multipart/form-data");
      uploads++;
      return route.fulfill({ status: 202, json: { ...job, status: "queued" } });
    }
    if (url === path + "/" + id + "/retry" && req.method() === "POST") {
      retries++;
      status = "succeeded";
      return route.fulfill({ status: 202, json: { ...job, status: "queued" } });
    }
    expect(url).toBe(path + "/" + id);
    if (req.method() === "DELETE") return route.fulfill({ json: { ...job, status: "cancelled" } });
    return route.fulfill({ json: { ...job, status, fen: status === "succeeded" ? fen : null } });
  });
  await page.goto("/admin/ai");
  const section = page.getByRole("region", { name: "Распознавание доски" });
  async function submit() {
    await section.getByLabel("Изображение доски").setInputFiles({
      name: "board.png", mimeType: "image/png", buffer: Buffer.from("mock PNG"),
    });
    await section.getByRole("button", { name: "Распознать" }).click();
    await expect(section.getByText("В очереди")).toBeVisible();
  }
  await submit();
  await page.reload();
  await expect(section.getByText("Распознаём доску…")).toBeVisible();
  await section.getByText("Отменить распознавание").click();
  await expect(section.getByText("Задание отменено")).toBeVisible();
  status = "failed";
  await submit();
  await section.getByRole("button", { name: "Повторить" }).click();
  await expect(section.getByLabel("Расстановка фигур в FEN")).toHaveValue(fen);
  expect(uploads).toBe(2);
  expect(retries).toBe(1);
  expect(await section.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
});
