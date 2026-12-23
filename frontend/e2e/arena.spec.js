import { test, expect } from "@playwright/test";

test("timed tactics accepts a move and shows the new personal best", async ({ page }) => {
  const user = {
    id: 39,
    login: "rook",
    nickname: "Ладья",
    role: "learner",
    elo: 1200,
    onboarding_completed: true,
  };
  await page.addInitScript((u) => {
    localStorage.setItem("gigachess_access", "mock-token");
    localStorage.setItem("gigachess_user", JSON.stringify(u));
    localStorage.setItem("gigachess_last_ui_activity", String(Date.now()));
  }, user);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const game = {
    session_id: "A123B456",
    score: 0,
    personal_best: 0,
    remaining: 180,
    duel: false,
    ended: "",
    puzzle: { id: "a", rating: 800, fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" },
  };
  await page.route("**/api/**", (route) => {
    const url = new URL(route.request().url()).pathname;
    if (url.endsWith("/answer")) {
      expect(route.request().postDataJSON().moves).toEqual(["e2e4"]);
      return route.fulfill({ json: { ...game, score: 1, personal_best: 1, puzzle: null, ended: "time" } });
    }
    return route.fulfill({ json: url.endsWith("/me") ? { user } : game });
  });
  await page.goto("/arena");
  await expect(page.getByRole("button", { name: "Начать забег" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)).toBeTruthy();
  await page.getByRole("button", { name: "Начать забег" }).click();
  const board = page.locator(".arena-board");
  await expect(board).toBeVisible();
  const bounds = await board.boundingBox();
  expect(bounds.y + bounds.height).toBeLessThanOrEqual(page.viewportSize().height);
  await page.locator('[data-square="e2"]').first().click();
  await page.locator('[data-square="e4"]').first().click();
  await expect(page.getByText("Личный рекорд 1")).toBeVisible();
  expect(errors).toEqual([]);
});
