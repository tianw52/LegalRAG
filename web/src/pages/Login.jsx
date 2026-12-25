import { useState } from "react";
import { api } from "../api.js";
import Brand from "../components/Brand.jsx";

// DEV-ONLY login: a display name identifies the profile (no password).
export default function Login({ onLogin }) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(e) {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError("");
    try {
      onLogin(await api.login(name.trim()));
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  }

  return (
    <div className="page page-center">
      <form className="login" onSubmit={submit}>
        <Brand />
        <h1 className="disp h-xl">See the law around your question</h1>
        <p>Ask in plain words. See the Canadian cases and laws that matter, and what could change the answer.</p>
        <label htmlFor="name" className="h-sub">Your name</label>
        <div className="login-row">
          <input id="name" className="field" autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="Alex" maxLength={80} />
          <button className="btn primary" disabled={busy || !name.trim()}>{busy ? "Opening…" : "Continue"}</button>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        <p className="small muted">No password yet. Use the same name to come back to your profile.</p>
      </form>
    </div>
  );
}
