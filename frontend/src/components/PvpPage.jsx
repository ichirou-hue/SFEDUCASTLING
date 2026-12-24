import { useCallback, useEffect, useRef } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import PlayModeSwitcher from "./PlayModeSwitcher.jsx";
import PvpParty from "./PvpParty.jsx";
import PuzzleDuelPage from "./PuzzleDuelPage.jsx";
import {
  duelFormatFromSearch,
  isDuelSearch,
  searchForParty,
  searchWithDuel,
} from "../duelRoute.js";
import "./PvpPage.css";
import "./PvpPlay.css";
import "./PuzzleDuel.css";

export default function PvpPage({ user, onRegister, active = true }) {
  const location = useLocation();
  const navigate = useNavigate();
  const duelActive = isDuelSearch(location.search);
  const duelFormat = duelFormatFromSearch(location.search);
  const partyHashRef = useRef("");
  const duelHashRef = useRef("");
  const lastDuelFormatRef = useRef(duelFormat);

  useEffect(() => {
    document.documentElement.classList.toggle("pvp-static", Boolean(active));
    return () => document.documentElement.classList.remove("pvp-static");
  }, [active]);

  useEffect(() => {
    if (!duelActive) {
      const partyCode = location.hash.match(/^#pvp\/([A-Z0-9]{5})$/i);
      partyHashRef.current = partyCode ? `#pvp/${partyCode[1].toUpperCase()}` : "";
      return;
    }
    lastDuelFormatRef.current = duelFormat;
    const duelCode = location.hash.match(/^#duel\/([A-Z0-9]{5})$/i);
    duelHashRef.current = duelCode ? `#duel/${duelCode[1].toUpperCase()}` : "";
  }, [duelActive, duelFormat, location.hash]);

  const onRoomCodeChange = useCallback((hash) => {
    partyHashRef.current = hash || "";
  }, []);

  const onDuelRoomChange = useCallback((hash) => {
    duelHashRef.current = hash || "";
  }, []);

  const switchTab = (tab) => {
    if (tab === "duel" && !duelActive) {
      navigate({
        pathname: "/play",
        search: searchWithDuel(location.search, lastDuelFormatRef.current),
        hash: duelHashRef.current,
      });
      return;
    }
    if (tab === "party" && duelActive) {
      navigate({
        pathname: "/play",
        search: searchForParty(location.search),
        hash: partyHashRef.current,
      });
    }
  };

  const tabsRef = useRef(null);
  const onTabKeyDown = (event, index) => {
    const keys = ["ArrowLeft", "ArrowRight", "Home", "End"];
    if (!keys.includes(event.key)) return;
    const tabs = tabsRef.current?.querySelectorAll('[role="tab"]');
    if (!tabs?.length) return;
    event.preventDefault();
    let nextIndex = index;
    if (event.key === "ArrowRight") nextIndex = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft") nextIndex = (index - 1 + tabs.length) % tabs.length;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = tabs.length - 1;
    switchTab(nextIndex === 0 ? "party" : "duel");
    window.requestAnimationFrame(() => {
      tabsRef.current?.querySelectorAll('[role="tab"]')[nextIndex]?.focus();
    });
  };

  return (
    <main className={`pvp-page pvp-page--unified${duelActive ? " is-duel" : ""}`}>
      <div className="pvp-topline">
        <header className="pvp-heading">
          <h1>{duelActive ? <>Дуэль <em>задач</em></> : <>Партия с <em>другом</em></>}</h1>
        </header>
        <PlayModeSwitcher />
        <div
          className="pvp-mode-tabs"
          role="tablist"
          aria-label="Режим игры вдвоём"
          aria-orientation="horizontal"
          ref={tabsRef}
        >
          <button
            type="button"
            id="pvp-tab-party"
            role="tab"
            aria-selected={!duelActive}
            aria-controls="pvp-panel-party"
            tabIndex={!duelActive ? 0 : -1}
            className={`pvp-mode-tab${!duelActive ? " is-active" : ""}`}
            onClick={() => switchTab("party")}
            onKeyDown={(event) => onTabKeyDown(event, 0)}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M7 20h10M9 20v-2.5c-1.7-.8-2.8-2.4-2.8-4.4 0-3.2 2.5-5.6 5.8-5.6 1.7 0 3.2.6 4.3 1.6l-1.9 2.9h2c.8 1.5.7 3.3-.4 4.8-.7.9-1.6 1.6-2.6 2.1V20" />
            </svg>
            <span>Партия</span>
          </button>
          <button
            type="button"
            id="pvp-tab-duel"
            role="tab"
            aria-selected={duelActive}
            aria-controls="pvp-panel-duel"
            tabIndex={duelActive ? 0 : -1}
            className={`pvp-mode-tab${duelActive ? " is-active" : ""}`}
            onClick={() => switchTab("duel")}
            onKeyDown={(event) => onTabKeyDown(event, 1)}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="12" r="7.5" />
              <circle cx="12" cy="12" r="2.6" />
              <path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22" />
            </svg>
            <span>Дуэль задач</span>
          </button>
        </div>
      </div>
      <div className="pvp-body">
        <div
          id="pvp-panel-party"
          role="tabpanel"
          aria-labelledby="pvp-tab-party"
          aria-hidden={duelActive}
          inert={duelActive}
          className="pvp-panel-slot"
          style={{ display: duelActive ? "none" : "flex" }}
        >
          <PvpParty
            user={user}
            onRegister={onRegister}
            active={active && !duelActive}
            onRoomCodeChange={onRoomCodeChange}
          />
        </div>
        <div
          id="pvp-panel-duel"
          role="tabpanel"
          aria-labelledby="pvp-tab-duel"
          aria-hidden={!duelActive}
          inert={!duelActive}
          className="pvp-panel-slot"
          style={{ display: duelActive ? "flex" : "none" }}
        >
          <PuzzleDuelPage
            user={user}
            onRegister={onRegister}
            active={active && duelActive}
            format={duelFormat}
            onFormatChange={(next) => {
              lastDuelFormatRef.current = next;
              navigate({
                pathname: "/play",
                search: searchWithDuel(location.search, next),
                hash: duelHashRef.current,
              }, { replace: true });
            }}
            onRoomCodeChange={onDuelRoomChange}
            onExit={() => switchTab("party")}
          />
        </div>
      </div>
    </main>
  );
}
