import { getAccessToken, requestPvpApi } from "./api.js";

export const createDuelRoom = (format) =>
  requestPvpApi("post", "/api/pvp/puzzle-duels/rooms", { format });

export const getDuelLobby = (format) =>
  requestPvpApi("get", `/api/pvp/puzzle-duels/lobby?format=${encodeURIComponent(format)}`);

export const quickDuel = (format) =>
  requestPvpApi("post", "/api/pvp/puzzle-duels/quick", { format });

export const joinDuelRoom = (code) =>
  requestPvpApi("post", `/api/pvp/puzzle-duels/rooms/${encodeURIComponent(code)}/join`, {});

export const getDuelRoom = (code) =>
  requestPvpApi("get", `/api/pvp/puzzle-duels/rooms/${encodeURIComponent(code)}`);

export const cancelDuelRoom = (code) =>
  requestPvpApi("delete", `/api/pvp/puzzle-duels/rooms/${encodeURIComponent(code)}`);

export function connectDuelRoom(code, onMessage, onError) {
  const token = getAccessToken();
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  // Keep the access token out of the URL, where reverse-proxy access logs may record it.
  const socket = new WebSocket(
    `${protocol}//${window.location.host}/ws/pvp/puzzle-duels/${encodeURIComponent(code)}`,
    ["gigachess", `access.${token || ""}`],
  );
  socket.addEventListener("message", (event) => {
    try {
      onMessage(JSON.parse(event.data));
    } catch {
      /* Ignore malformed frames. */
    }
  });
  socket.addEventListener("error", onError);
  return socket;
}
