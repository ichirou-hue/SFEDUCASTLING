import { test, expect } from '@playwright/test';

test('profile explains evaluated moves and separates attempts from unique puzzles', async ({page}, testInfo) => {
  const user = { id: 41, login: 'rook', nickname: 'Ладья', role: 'learner', elo: 1200, onboarding_completed: true };
  await page.addInitScript(profile => {
    localStorage.setItem('gigachess_access', 'mock-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  const phases = ['Дебют','Миттельшпиль','Эндшпиль'].map((label, i) => ({
    label, key: ['opening','middlegame','endgame'][i], accuracy_percent: [88,65.5,92][i],
    moves_total: 24, moves_scored: 20, moves_evaluated: 20, moves_decided: i * 2,
    moves_without_eval: 4, errors: { mistake: 1, inaccuracy: 2, blunder: 0 }, errors_per_100_moves: 15,
  }));
  const days = Array.from({length: 14}, (_,i) => ({
    date: '2026-12-' + String(i+1).padStart(2,'0'), wins:i%3, draws:i%2, losses:1, correct:i%5, incorrect:i%4,
  }));
  const stars = {
    earned: 6, possible: 18, by_task: {1:3, 2:2, 3:1, 4:0, 5:0, 6:0},
    items: [...'NRBQKP'].map((piece,i) => ({
      piece, id:i+1, title:'Звёзды ' + ['конём','ладьёй','слоном','ферзём','королём','пешкой'][i],
      completed:i<2, unlocked:i<3,
    })),
  };
  const data = {
    '/api/auth/me': {user},
    '/api/learning/phase-accuracy': {games_analyzed: 4, phases},
    '/api/learning/records': {
      records: {weekly_best_opponent_elo:1200,longest_win_streak:3,best_puzzle_streak:8},
      activity: {starts_on:days[0].date, ends_on:days.at(-1).date, games:days, puzzles:days},
    },
    '/api/learning/progress': {attempted:8,solved:6,attempts:10,accuracy:75},
    '/api/training/progress': {stars,attempts:{total:3,accuracy:66.7},modules:{completed:1,total:4,percent:25}},
  };
  await page.route('**/api/**', route => route.fulfill({ json: data[new URL(route.request().url()).pathname] || {} }));
  await page.goto('/profile');
  const chart = page.locator('.phase-accuracy');
  await expect(chart).toContainText('65,5%');
  await chart.locator('.phase-accuracy__summary-item').last().click();
  await expect(chart).toContainText('В решённых позициях оценено 4');
  await chart.locator('summary').click();
  await expect(chart.getByText(/Первые 10/)).toBeVisible();
  await chart.locator('summary').click();
  const records = page.locator('.user-records--profile');
  await records.getByRole('button', {name:'Задачи',exact:true}).click();
  await records.locator('.user-record-chart__column').nth(3).click();
  await expect(records.locator('.record-day')).toContainText('Решено верно 3');
  await expect(page.locator('.progress-track-card').last()).toContainText('75%');
  await expect(records.locator('.record-dial')).toContainText('58%');
  await records.getByRole('button', {name:'7 дней'}).click();
  await expect(records.locator('.user-record-chart__column')).toHaveCount(7);
  await records.getByRole('button', {name:'Партии'}).click();
  await expect(records.locator('.record-dial')).toContainText('39%');
  await records.getByRole('button', {name:'14 дней'}).click();
  const journey = page.locator('.star-journey');
  await expect(journey).toContainText('6 из 18');
  await journey.getByRole('button', {name:/конём/}).click();
  await expect(journey.getByRole('link')).toHaveAttribute('href','/training?module=pieces&task=1');
  await journey.getByRole('button', {name:/пешкой/}).click();
  await expect(journey.getByRole('link')).toHaveAttribute('href','/training?module=pieces');
  await journey.getByRole('button', {name:/слоном/}).click();
  for (const [name, el] of [['records',records], ['phases',chart], ['journey',journey]]) {
    expect(await el.evaluate(node => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(1);
    await el.screenshot({path:testInfo.outputPath(name + '.png'),scale:'css'});
  }
});


test('star course allows a partial finish, replay and a perfect solution', async ({page}, testInfo) => {
  const user = { id: 41, login: 'rook', role:'learner', elo:1200, onboarding_completed:true };
  await page.addInitScript(profile => {
    localStorage.setItem('gigachess_access','mock-token');
    localStorage.setItem('gigachess_user', JSON.stringify(profile));
    localStorage.setItem('gigachess_last_ui_activity', String(Date.now()));
  }, user);
  const module = {id:1, slug:'pieces', title:'Шахматная азбука', enabled:true, locked:false};
  const lesson = {id:5, module_id:1, title:'Как ходят фигуры', slug:'piece-movement', enabled:true};
  const task = {id:11,lesson_id:5,task_type:'collect_stars',title:'Звёзды конём',
    instruction:'Соберите все звёзды конём.',fen:'7k/8/8/8/8/2N5/8/K7 w - - 0 1',
    payload:{apples:['e4','d6'],nb_moves:2,piece:'N'}};
  const data = {
    '/api/auth/me':{user}, '/api/training/modules':{modules:[module]},
    '/api/training/modules/pieces':{module,lessons:[lesson]},
    '/api/training/lessons/5':{lesson,tasks:[task]}, '/api/training/tasks/11':{task},
  };
  const submissions = [];
  let best = 0;
  await page.route('**/api/**', route => {
    const path = new URL(route.request().url()).pathname;
    if(path === '/api/training/tasks/11/check'){
      const moves = route.request().postDataJSON().answer.moves;
      submissions.push(moves);
      const correct = moves.length === 2;
      best = Math.max(best, correct ? 3 : 2);
      return route.fulfill({ json:{correct,details:{stars:correct?3:2},feedback:correct?'Все цели собраны за минимум ходов!':'Собрано 1 из 2'} });
    }
    if(path === '/api/training/progress') return route.fulfill({json:{stars:{by_task:{11:best}},modules:{items:[]}}});
    return route.fulfill({ json:data[path] || {} });
  });
  await page.goto('/training?module=pieces&task=11');
  const panel = page.locator('.star-round');
  await expect(panel).toBeVisible();
  await expect(page.locator('.training-task-panel h2')).toHaveText('Маршрут коня');
  await expect(page.locator('.training-task-panel')).not.toContainText('Сбор звёзд');
  await expect(page.locator('.training-task-instruction')).toHaveCount(0);
  await expect(panel.locator('summary')).toHaveText('Как считается результат');
  const square = sq => page.locator(`.training-board-wrapper [data-square="${sq}"]`);
  await square('c3').click(); await square('e4').click();
  await expect(panel).toContainText('1/2');
  await page.getByRole('button',{name:'Завершить попытку'}).click();
  await expect(panel).toContainText('Рекорд 2/3');
  await page.getByRole('button',{name:'Сыграть ещё раз'}).click();
  for(const sq of ['c3','e4','e4','d6']) await square(sq).click();
  await page.getByRole('button',{name:'Сохранить результат'}).click();
  await expect(panel).toContainText('Рекорд 3/3');
  expect(submissions).toEqual([['c3e4'],['c3e4','e4d6']]);
  await page.locator('.training-task-panel').screenshot({path:testInfo.outputPath('stars.png'),scale:'css'});
});
