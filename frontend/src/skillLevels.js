export function levelLabel(key, phase = false) {
  const names = {
    very_weak: ["Очень слабая", "Очень слабый"],
    weak: ["Слабая", "Слабый"],
    average: ["Средняя", "Средний"],
    strong: ["Сильная", "Сильный"],
    very_strong: ["Очень сильная", "Очень сильный"],
  };
  return names[key]?.[phase ? 1 : 0] || "Мало данных";
}
