// Набор инлайн-SVG иконок для «Квестов дня».
// Рисуются штрихом currentColor в viewBox 24x24, как AchievementIcon:
// наследуют цвет темы и не требуют внешних ассетов.

const ICONS = {
  knight: (
    <>
      <path d="M7 21h10" />
      <path d="M8.5 21v-3.5l-1.2-1.5c-1-1.3-.8-3.2.4-4.3L13 7l1-4 1.8 1.2c2.6 1.7 4.2 4.6 4.2 7.7V21" />
    </>
  ),
  puzzle: (
    <>
      <path d="M4 9h4.2a2.3 2.3 0 1 1 4.6 0H17a1 1 0 0 1 1 1v3.4a2.3 2.3 0 1 1 0 4.6V19a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V9Z" />
    </>
  ),
  book: (
    <>
      <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
      <path d="M6.5 3H20v18H6.5A2.5 2.5 0 0 1 4 18.5v-13A2.5 2.5 0 0 1 6.5 3Z" />
    </>
  ),
  calendar: (
    <>
      <rect x="4" y="5" width="16" height="16" rx="2" />
      <path d="M4 10h16" />
      <path d="M8 3v4" />
      <path d="M16 3v4" />
      <path d="M9 15l2 2 4-4" />
    </>
  ),
  flame: (
    <>
      <path d="M12 3c3 3.5 5.5 6 5.5 10a5.5 5.5 0 0 1-11 0c0-2 1-3.5 2-4.5 0 1.5.5 2.5 1.5 3 0-3 .5-6 2-8.5Z" />
    </>
  ),
  coin: (
    <>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M15.2 9.3a4 4 0 1 0 .4 5.4h-3.3" />
    </>
  ),
  check: (
    <>
      <path d="M5 12.5l4.5 4.5L19 7.5" />
    </>
  ),
};

export default function QuestIcon({ name, className = "" }) {
  const content = ICONS[name] || ICONS.check;
  return (
    <svg
      className={`quest-icon${className ? ` ${className}` : ""}`}
      viewBox="0 0 24 24"
      width="24"
      height="24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {content}
    </svg>
  );
}
