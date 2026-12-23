import { test, expect } from '@playwright/test';
for (const path of ['/', '/play', '/puzzles', '/training', '/review', '/pvp']) {
 test(`renders ${path} without a runtime crash`, async ({page}, testInfo) => {
  const errors=[];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/api/**', route => route.fulfill({status:401,contentType:'application/json',body:'{"detail":"Not authenticated"}'}));
  await page.goto(path);
  await expect(page.locator('#root')).not.toBeEmpty();
  await expect(page.locator('a[href="/play"]').first()).toBeVisible();
  await page.screenshot({path:testInfo.outputPath('page.png'),fullPage:true});
  expect(errors).toEqual([]);
 });
}

test('coach shows pending state and keeps the draft on rate limit', async ({ page }) => {
  await page.route('**/api/**', route => route.fulfill({ status: 200, json: {} }));
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  await page.route('**/api/chat/ask', async route => {
    await pending;
    await route.fulfill({ status: 429, json: { detail: 'Попробуйте через минуту' } });
  });
  await page.goto('/play');
  await page.getByRole('button', { name: 'Белые', exact: true }).click();
  await expect(page.getByText('За кого играем?')).toBeHidden();
  const question = page.getByRole('textbox', { name: 'Вопрос тренеру' });
  if (!await question.isVisible()) await page.getByRole('button', { name: 'Чат', exact: true }).click();
  await question.fill('Как ходит конь?');
  await question.press('Enter');
  try {
    await expect(page.getByText('Тренер готовит ответ…')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Отправить', exact: true })).toBeDisabled();
  } finally {
    release();
  }
  await expect(page.getByText(/Попробуй через минуту/)).toBeVisible();
  await expect(question).toHaveValue('Как ходит конь?');
});
