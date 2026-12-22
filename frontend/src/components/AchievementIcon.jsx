// Набор инлайн-SVG иконок для достижений.
// Рисуются штрихом currentColor в viewBox 24x24, поэтому наследуют
// цвет медали в светлой и тёмной темах и не требуют внешних ассетов.

const ICONS = {
  flag: (
    <>
      <path d="M6 21V4" />
      <path d="M6 4h10l-2 3.5L16 11H6" />
    </>
  ),
  medal: (
    <>
      <circle cx="12" cy="9" r="5" />
      <path d="M8.6 13.3 7 21l5-2.6L17 21l-1.6-7.7" />
    </>
  ),
  trophy: (
    <>
      <path d="M8 4h8v5a4 4 0 0 1-8 0V4Z" />
      <path d="M8 6H5.5a2.5 2.5 0 0 0 2.5 4" />
      <path d="M16 6h2.5a2.5 2.5 0 0 1-2.5 4" />
      <path d="M12 13v4" />
      <path d="M8 21h8" />
    </>
  ),
  crown: (
    <>
      <path d="M4 8l4.5 4L12 5l3.5 7L20 8l-2 10H6L4 8Z" />
    </>
  ),
  knight: (
    <>
      <path d="M7 21h10" />
      <path d="M8.5 21v-3.5l-1.2-1.5c-1-1.3-.8-3.2.4-4.3L13 7l1-4 1.8 1.2c2.6 1.7 4.2 4.6 4.2 7.7V21" />
    </>
  ),
  hourglass: (
    <>
      <path d="M6 3h12" />
      <path d="M6 21h12" />
      <path d="M7 3c0 4 2.5 5.5 5 7-2.5 1.5-5 3-5 7" />
      <path d="M17 21c0-4-2.5-5.5-5-7 2.5-1.5 5-3 5-7" />
    </>
  ),
  shield: (
    <>
      <path d="M12 3l7 2.5V11c0 4.5-3 7.7-7 9.5-4-1.8-7-5-7-9.5V5.5L12 3Z" />
      <path d="M9 11.5l2.2 2.2L15 10" />
    </>
  ),
  target: (
    <>
      <circle cx="12" cy="12" r="8" />
      <circle cx="12" cy="12" r="4.5" />
      <circle cx="12" cy="12" r="1" fill="currentColor" stroke="none" />
    </>
  ),
  bolt: (
    <>
      <path d="M13 2 5 14h5l-1 8 8-12h-5l1-8Z" />
    </>
  ),
  star: (
    <>
      <path d="M12 3l2.7 5.7 6.3.8-4.6 4.3 1.2 6.2L12 17l-5.6 3 1.2-6.2L3 9.5l6.3-.8L12 3Z" />
    </>
  ),
  book: (
    <>
      <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
      <path d="M6.5 3H20v18H6.5A2.5 2.5 0 0 1 4 18.5v-13A2.5 2.5 0 0 1 6.5 3Z" />
    </>
  ),
  graduation: (
    <>
      <path d="M2 9.5 12 5l10 4.5-10 4.5L2 9.5Z" />
      <path d="M6.5 11.5V16c0 1.4 2.5 2.5 5.5 2.5s5.5-1.1 5.5-2.5v-4.5" />
      <path d="M22 9.5V15" />
    </>
  ),
  scroll: (
    <>
      <path d="M7 4h10a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2Z" />
      <path d="M9 8h6" />
      <path d="M9 12h6" />
      <path d="M9 16h4" />
    </>
  ),
  calendar: (
    <>
      <rect x="4" y="5" width="16" height="16" rx="2" />
      <path d="M4 10h16" />
      <path d="M8 3v4" />
      <path d="M16 3v4" />
    </>
  ),
  flame: (
    <>
      <path d="M12 3c3 3.5 5.5 6 5.5 10a5.5 5.5 0 0 1-11 0c0-2 1-3.5 2-4.5 0 1.5.5 2.5 1.5 3 0-3 .5-6 2-8.5Z" />
    </>
  ),
  lock: (
    <>
      <rect x="5" y="11" width="14" height="10" rx="2" />
      <path d="M8 11V8a4 4 0 0 1 8 0v3" />
    </>
  ),
};

export default function AchievementIcon({ name, className = "" }) {
  const content = ICONS[name] || ICONS.star;
  return (
    <svg
      className={`achievement-icon${className ? ` ${className}` : ""}`}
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
