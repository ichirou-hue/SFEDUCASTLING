/*
 * Запрещаем нативное перетаскивание выделенного текста, иконок и картинок
 * за пределы сайта. Без этого браузер позволяет «схватить» аватар или
 * шахматный глиф и вставить его в другое приложение как картинку.
 *
 * Легитимный HTML5 drag-and-drop (доска, сортировка в онбординге) помечает
 * источник атрибутом draggable="true" и продолжает работать. Текст внутри
 * полей ввода тоже можно перетаскивать как обычно.
 */
let installed = false;

function isNativeDragAllowed(target) {
  return Boolean(
    target.closest(
      '[draggable="true"], input, textarea, [contenteditable="true"]',
    ),
  );
}

export function installNativeDragGuard(doc = document) {
  if (installed || !doc?.addEventListener) return () => {};

  const onDragStart = (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (isNativeDragAllowed(target)) return;
    event.preventDefault();
  };

  doc.addEventListener("dragstart", onDragStart);
  installed = true;

  return () => {
    doc.removeEventListener("dragstart", onDragStart);
    installed = false;
  };
}
