import { useCallback, useEffect, useRef, useState } from "react";
import {
  AUTH_EXPIRED_EVENT, IDLE_LAST_ACTIVE_KEY, clientIdleExpired,
  getAccessToken, localIdleTimeoutSeconds, requireLogin, sendUserActivity,
} from "./api.js";

const HEARTBEAT_INTERVAL_MS = 30_000;
const WARNING_SECONDS = 60;

/** Sync UI activity across tabs; never count API polling/refresh or mouse movement. */
export default function useSessionIdle(user) {
  const [warningSeconds, setWarningSeconds] = useState(null);
  const lastHeartbeat = useRef(0);
  const trailingHeartbeat = useRef(null);
  const active = Boolean(user);
  const limitSeconds = localIdleTimeoutSeconds(user);

  const checkDeadline = useCallback(() => {
    if (!active || !getAccessToken()) { setWarningSeconds(null); return; }
    if (clientIdleExpired(user)) {
      requireLogin("idle_timeout");
      setWarningSeconds(null);
      return;
    }
    const last = Number(localStorage.getItem(IDLE_LAST_ACTIVE_KEY));
    const remain = Math.max(0, Math.ceil((last + limitSeconds * 1000 - Date.now()) / 1000));
    setWarningSeconds(remain <= WARNING_SECONDS ? remain : null);
  }, [active, limitSeconds, user]);

  const markActive = useCallback(() => {
    if (!active || !getAccessToken()) return;
    // Do not renew a session that already expired while the tab was hidden.
    if (clientIdleExpired(user)) { requireLogin("idle_timeout"); return; }
    const now = Date.now();
    localStorage.setItem(IDLE_LAST_ACTIVE_KEY, String(now));
    setWarningSeconds(null);
    const heartbeat = () => {
      if (!getAccessToken() || clientIdleExpired(user)) return;
      lastHeartbeat.current = Date.now();
      sendUserActivity().catch(() => {
        // Network errors do not destroy credentials; 401 is handled by API.
      });
    };
    if (trailingHeartbeat.current !== null) {
      window.clearTimeout(trailingHeartbeat.current);
      trailingHeartbeat.current = null;
    }
    if (now - lastHeartbeat.current >= HEARTBEAT_INTERVAL_MS) {
      heartbeat();
    } else {
      // A final heartbeat soon after the last action avoids up to 30 seconds
      // of mismatch between client-side and server-side idle deadlines.
      trailingHeartbeat.current = window.setTimeout(heartbeat, 2000);
    }
  }, [active, user]);

  useEffect(() => {
    if (!active) { setWarningSeconds(null); return; }
    const onUserInput = () => markActive();
    const onStorage = (event) => {
      if (event.key === "gigachess_access" && !getAccessToken()) {
        requireLogin("other_tab_logout");
        return;
      }
      if (event.key === IDLE_LAST_ACTIVE_KEY || event.key === "gigachess_user") {
        checkDeadline();
      }
    };
    const onResume = () => checkDeadline();
    const onAuthExpired = () => setWarningSeconds(null);
    // pointerdown detects chess piece drags and button clicks; wheel and
    // touchstart detect reading/scrolling on touch screens. No mousemove.
    window.addEventListener("pointerdown", onUserInput, { passive: true });
    window.addEventListener("keydown", onUserInput);
    window.addEventListener("wheel", onUserInput, { passive: true });
    window.addEventListener("touchstart", onUserInput, { passive: true });
    window.addEventListener("storage", onStorage);
    window.addEventListener("popstate", onUserInput);
    window.addEventListener("focus", onResume);
    document.addEventListener("visibilitychange", onResume);
    window.addEventListener(AUTH_EXPIRED_EVENT, onAuthExpired);
    const timer = window.setInterval(checkDeadline, 1000);
    checkDeadline();
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("pointerdown", onUserInput);
      window.removeEventListener("keydown", onUserInput);
      window.removeEventListener("wheel", onUserInput);
      window.removeEventListener("touchstart", onUserInput);
      window.removeEventListener("storage", onStorage);
      window.removeEventListener("popstate", onUserInput);
      if (trailingHeartbeat.current !== null) {
        window.clearTimeout(trailingHeartbeat.current);
        trailingHeartbeat.current = null;
      }
      window.removeEventListener("focus", onResume);
      document.removeEventListener("visibilitychange", onResume);
      window.removeEventListener(AUTH_EXPIRED_EVENT, onAuthExpired);
    };
  }, [active, markActive, checkDeadline]);

  return { warningSeconds, markActive };
}
