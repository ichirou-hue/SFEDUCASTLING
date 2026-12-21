const symbols = {
  bullet: "M13 2 4 14h7l-1 8 10-13h-8z",
  blitz: "M10 3h4m-2 0v3m6 2 2-2m-8 5v4l3 1M4 14a8 8 0 1 0 16 0 8 8 0 1 0-16 0",
  rapid: "M5 3h14M5 21h14M7 3v3c0 3 3 4 5 6-2 2-5 3-5 6v3m10-18v3c0 3-3 4-5 6 2 2 5 3 5 6v3M9 18h6",
  classical: "m3 6 5 5 4-7 4 7 5-5-3 11H6L3 6Zm4 14h10",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  join: "M14 4h6v16h-6M3 12h12m-5-5 5 5-5 5",
};

function Icon({ name }) {
  return <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={symbols[name]} /></svg>;
}

export default function PvpLobby({ quick, modes, mode, onMode, preset, onPreset, side, onSide, pending, create, code, setCode, join }) {
  const [minutes, increment] = mode.presets[preset];
  return <div className="pvp-setup">
    <fieldset>
      <legend>За кого играете?</legend>
      <div className="pvp-sides">
        {[["white", "Белые"], ["random", "Случайно"], ["black", "Чёрные"]].map(([value, name]) =>
          <label key={value}>
            <input type="radio" name="pvp-side" checked={side === value} onChange={() => onSide(value)} />
            <span className={`pvp-side-art is-${value}`}>
              {value !== "black" && <img src="/pieces/white_knight.svg" alt="" />}
              {value !== "white" && <img src="/pieces/black_knight.svg" alt="" />}
            </span>
            {name}
          </label>)}
      </div>
    </fieldset>
    <fieldset>
      <legend>Время на игру</legend>
      <div className="pvp-speeds">
        {modes.map(({ id, name }) => <label key={id}>
          <input type="radio" name="pvp-speed" checked={mode.id === id} onChange={() => onMode(id)} />
          <Icon name={id} />{name}
        </label>)}
      </div>
      <div className="pvp-presets">
        {mode.presets.map(([base, add], i) => <label key={base + "/" + add}>
          <input type="radio" name="pvp-time" checked={preset === i} onChange={() => onPreset(i)} />
          {base}+{add}
        </label>)}
      </div>
      <p aria-live="polite">{minutes} мин каждому{increment ? `, +${increment} сек за ход` : ", без добавления"}</p>
    </fieldset>
    <div className="pvp-start-options">
    <button className="pvp-create" disabled={pending} onClick={create}>
      Создать комнату <Icon name="arrow" />
    </button>
    <button type="button" className="pvp-quick" disabled={pending} onClick={quick}>Подбор 5+2</button>
    </div>
    <form onSubmit={join}>
      <label htmlFor="pvp-code">Есть код от друга?</label>
      <div className="pvp-enter">
        <input id="pvp-code" value={code} autoComplete="off" autoCapitalize="characters" spellCheck={false}
          placeholder="Код из 5 знаков" onChange={event => {
            const value = event.target.value.toUpperCase();
            setCode((value.split("#PVP/").pop() || "").replace(/[^A-Z0-9]/g, "").slice(0, 5));
          }} />
        <button type="submit" disabled={pending || code.length !== 5} aria-label="Войти в комнату">
          Войти <Icon name="join" />
        </button>
      </div>
    </form>
  </div>;
}
