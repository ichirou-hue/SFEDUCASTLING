import { useEffect, useId, useRef, useState } from "react";
import "./SelectMenu.css";

/*
 * Кастомный выпадающий список: нативный <select> не даёт оформить
 * раскрытый список, его рисует ОС. Паттерн как у AdminSelect:
 * кнопка-триггер + панель опций, фокус остаётся на кнопке,
 * активная опция подсвечивается через aria-activedescendant.
 */
export default function SelectMenu({
  value,
  options = [],
  onChange,
  ariaLabel = "",
  ariaLabelledBy = "",
  disabled = false,
  className = "",
}) {
  const reactId = useId();
  const listboxId = `${reactId}-listbox`;
  const valueId = `${reactId}-value`;
  const [open, setOpen] = useState(false);
  const [openUp, setOpenUp] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const rootRef = useRef(null);
  const buttonRef = useRef(null);
  const panelRef = useRef(null);
  const optionRefs = useRef([]);

  const items = options.map((option) =>
    option !== null && typeof option === "object"
      ? { value: option.value, label: option.label ?? String(option.value) }
      : { value: option, label: String(option) },
  );
  const selectedIndex = items.findIndex((item) => item.value === value);
  const selectedLabel = selectedIndex >= 0 ? items[selectedIndex].label : "";

  // Клик/тап вне списка закрывает панель, не съедая событие.
  useEffect(() => {
    if (!open) return undefined;
    const onPointerDown = (event) => {
      const target = event.target;
      if (target instanceof Node && rootRef.current?.contains(target)) return;
      setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  // Активная опция при клавиатурной навигации остаётся в видимой части
  // прокручиваемой панели.
  useEffect(() => {
    if (!open) return;
    const panel = panelRef.current;
    const node = optionRefs.current[activeIndex];
    if (!panel || !node) return;
    const panelRect = panel.getBoundingClientRect();
    const nodeRect = node.getBoundingClientRect();
    if (nodeRect.top < panelRect.top) {
      panel.scrollTop -= panelRect.top - nodeRect.top + 6;
    } else if (nodeRect.bottom > panelRect.bottom) {
      panel.scrollTop += nodeRect.bottom - panelRect.bottom + 6;
    }
  }, [open, activeIndex]);

  const openMenu = () => {
    if (disabled) return;
    const rect = buttonRef.current?.getBoundingClientRect();
    if (rect) {
      const estimatedHeight = Math.min(items.length * 36 + 12, window.innerHeight * 0.6);
      const spaceBelow = window.innerHeight - rect.bottom;
      const spaceAbove = rect.top;
      setOpenUp(spaceBelow < estimatedHeight + 16 && spaceAbove > spaceBelow);
    }
    setActiveIndex(selectedIndex >= 0 ? selectedIndex : 0);
    setOpen(true);
  };

  const choose = (index) => {
    setOpen(false);
    buttonRef.current?.focus();
    const item = items[index];
    if (item && item.value !== value) onChange?.(item.value);
  };

  const onKeyDown = (event) => {
    if (disabled) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (!open) {
        openMenu();
        return;
      }
      setActiveIndex((index) =>
        event.key === "ArrowDown"
          ? Math.min(index + 1, items.length - 1)
          : Math.max(index - 1, 0),
      );
    } else if (event.key === "Home" && open) {
      event.preventDefault();
      setActiveIndex(0);
    } else if (event.key === "End" && open) {
      event.preventDefault();
      setActiveIndex(items.length - 1);
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (open) choose(activeIndex);
      else openMenu();
    } else if (event.key === "Escape" && open) {
      event.preventDefault();
      setOpen(false);
    } else if (event.key === "Tab" && open) {
      setOpen(false);
    }
  };

  const rootClassName = [
    "select-menu",
    className,
    open ? "is-open" : "",
    open && openUp ? "select-menu--up" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={rootClassName} ref={rootRef} onKeyDown={onKeyDown}>
      <button
        type="button"
        ref={buttonRef}
        className="select-menu__trigger"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        aria-activedescendant={
          open && activeIndex >= 0 ? `${reactId}-option-${activeIndex}` : undefined
        }
        aria-label={ariaLabelledBy ? undefined : ariaLabel || undefined}
        aria-labelledby={
          ariaLabelledBy ? `${ariaLabelledBy} ${valueId}` : undefined
        }
        disabled={disabled}
        onClick={() => (open ? setOpen(false) : openMenu())}
      >
        <span id={valueId} className="select-menu__value">
          {selectedLabel}
        </span>
        <svg
          className="select-menu__chevron"
          width="10"
          height="6"
          viewBox="0 0 10 6"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M1 1l4 4 4-4" />
        </svg>
      </button>

      {open && (
        <div
          className="select-menu__panel"
          id={listboxId}
          role="listbox"
          aria-label={ariaLabelledBy ? undefined : ariaLabel || undefined}
          aria-labelledby={ariaLabelledBy || undefined}
          ref={panelRef}
        >
          {items.map((item, index) => {
            const selected = item.value === value;
            return (
              <button
                key={String(item.value)}
                type="button"
                id={`${reactId}-option-${index}`}
                ref={(node) => {
                  optionRefs.current[index] = node;
                }}
                role="option"
                tabIndex={-1}
                aria-selected={selected}
                className={[
                  "select-menu__option",
                  index === activeIndex ? "is-active" : "",
                  selected ? "is-selected" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                onMouseEnter={() => setActiveIndex(index)}
                onClick={() => choose(index)}
              >
                <span>{item.label}</span>
                {selected && (
                  <svg
                    className="select-menu__check"
                    width="12"
                    height="12"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M4 12.5 9.5 18 20 6.5" />
                  </svg>
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
