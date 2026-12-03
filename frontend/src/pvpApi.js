import { getAccessToken, requestPvpApi } from "./api.js";

export const createRoom = (options) => requestPvpApi("post", "/api/pvp/rooms", {
  color: options.color, time_control: options.timeControl, increment: options.increment,
});

export const getRoom = (code) => requestPvpApi("get", `/api/pvp/rooms/${encodeURIComponent(code)}`);
export const cancelRoom = (code) => requestPvpApi("delete", `/api/pvp/rooms/${encodeURIComponent(code)}`);

export function connectRoom(code, onMessage, onError) {
  const token = getAccessToken();
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  // Keep the access token out of the URL, where reverse-proxy access logs may record it.
  const socket = new WebSocket(`${protocol}//${window.location.host}/ws/pvp/${encodeURIComponent(code)}`,
    ["gigachess", `access.${token || ""}`]);
  socket.addEventListener("message", (event) => {
    try { onMessage(JSON.parse(event.data)); } catch { /* Ignore malformed frames. */ }
  });
  socket.addEventListener("error", onError);
  return socket;
}
