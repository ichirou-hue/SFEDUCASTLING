/**
 * Mate scores in the existing /api/eval response are white-relative.
 * Positive score means white mates, negative means black mates.
 * Chess notation: #3 means mate in three moves for the bottom side;
 * -#3 means mate in three moves against it.
 */
export function formatMateLabel(value, bottomSign = 1) {
  if (value === null || value === undefined || value === "") return "";
  const mate = Number(value);
  if (!Number.isInteger(mate)) return "";
  if (mate === 0) return "#";
  const prefix = Math.sign(mate) * bottomSign > 0 ? "" : "-";
  return `${prefix}#${Math.abs(mate)}`;
}
