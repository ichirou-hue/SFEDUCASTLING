/** Pure page-retention policy; session-scoped, no browser storage. */
export const isPlayRoute = (pathname) => pathname === "/play";
export const shouldKeepPlayMounted = (playActive, playWasOpened) =>
  Boolean(playActive || playWasOpened);
// React key: changing the account destroys the old game tree.
export const playOwnerKey = (user) =>
  user?.id != null ? `user:${String(user.id)}` : "guest";
