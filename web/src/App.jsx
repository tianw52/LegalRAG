import { useEffect, useState } from "react";
import { api } from "./api.js";
import AppHeader, { ProfileControls } from "./components/AppHeader.jsx";
import { readStored, writeStored } from "./lib/storage.js";
import { useExplorations } from "./lib/useExplorations.js";
import { HOME, useNav } from "./lib/useNav.js";
import { showAgain } from "./lib/walkthrough.js";
import { whereFor } from "./lib/where.js";
import Exploration from "./pages/Exploration.jsx";
import Home from "./pages/Home.jsx";
import Login from "./pages/Login.jsx";
import Onboarding from "./pages/Onboarding.jsx";

const USER_KEY = "legalrag.userId";

// Session routing: Login → Onboarding (first time / edit) → Home ↔ Exploration.
export default function App() {
  const [options, setOptions] = useState(null);
  const [profile, setProfile] = useState(null);
  const [nav, go] = useNav();
  const [booting, setBooting] = useState(true);
  const [error, setError] = useState("");
  const [ask, setAsk] = useState(null); // Home's {question, where}; null = empty, searching the profile's province
  const { runs, active, explore, openDemo, updateRun, forget } = useExplorations(profile?.user_id, nav.runId);

  useEffect(() => {
    (async () => {
      try {
        setOptions(await api.options());
        const stored = readStored(USER_KEY);
        if (stored) setProfile(await api.getProfile(stored).catch(() => null));
      } catch (e) {
        console.error("API not reachable:", e);
        setError(true);
      } finally {
        setBooting(false);
      }
    })();
  }, []);

  if (booting) return <div className="page page-center"><p>Loading…</p></div>;
  if (error) {
    return (
      <div className="page page-center" role="alert">
        <p>LegalRAG is not answering. Check your connection, then try again.</p>
        <button type="button" className="btn primary" onClick={() => window.location.reload()}>Try again</button>
      </div>
    );
  }
  if (!profile) {
    return (
      <Login
        onLogin={(p) => {
          writeStored(USER_KEY, p.user_id);
          setProfile(p);
        }}
      />
    );
  }
  if (!profile.onboarded || nav.page === "profile") {
    return (
      <Onboarding
        options={options}
        profile={profile}
        onDone={(p) => {
          setProfile(p);
          setAsk(null);
          if (nav.page === "profile") window.history.back();
        }}
        onCancel={profile.onboarded ? () => window.history.back() : null}
      />
    );
  }

  // The non-province choices (all of Canada / outside Canada / prefer not to say) mean no filter
  const userProvince = options.provinces.some((p) => p.code === profile.province && !p.all_of_canada) ? profile.province : null;
  const goHome = (next = null) => {
    setAsk(next);
    if (nav.page !== "home") go(HOME);
    window.scrollTo({ top: 0 });
  };
  const openRun = (runId) => {
    go({ page: "explore", runId, tab: "overview" });
    window.scrollTo({ top: 0 });
  };
  const startExplore = (question, where = whereFor(userProvince)) => openRun(explore(question, where));
  // Benchmark examples open their precomputed demo instantly; live run otherwise
  const startExample = async (ex) => {
    if (!ex.demo) return startExplore(ex.text);
    try {
      openRun(await openDemo(ex.query_id));
    } catch {
      startExplore(ex.text);
    }
  };
  const header = (center, extra, onGuide) => (
    <AppHeader
      onHome={() => goHome()}
      center={center}
      right={
        <>
          {extra}
          <ProfileControls
            profile={profile}
            onGuide={onGuide}
            onEditProfile={() => go({ page: "profile" })}
            onLogout={() => {
              writeStored(USER_KEY, null);
              forget();
              setProfile(null);
              go(HOME, { replace: true });
            }}
          />
        </>
      }
    />
  );

  if (nav.page === "explore" && active) {
    return (
      <Exploration
        key={active.id}
        run={active}
        nav={nav}
        go={go}
        profile={profile}
        options={options}
        userProvince={userProvince}
        onExplore={(question, where = active.where) => startExplore(question, where)}
        onChangeSearch={(question, where) => goHome({ question, where })}
        updateRun={(fn) => updateRun(active.id, fn)}
        renderHeader={(tabs, onGuide) => header(tabs, <button type="button" className="pill new-q" onClick={() => goHome()}>New question</button>, onGuide)}
      />
    );
  }

  return (
    <Home
      renderHeader={(onGuide) => header(null, <span className="muted">General information, not legal advice.</span>, onGuide)}
      userId={profile.user_id}
      hasProvince={Boolean(userProvince)}
      ask={ask || { question: "", where: whereFor(userProvince) }}
      setAsk={setAsk}
      runs={runs}
      province={profile.province}
      onExplore={startExplore}
      onExample={startExample}
      onGuideExample={(ex) => {
        showAgain(profile.user_id, "result"); // the walkthrough goes on with the example's result
        startExample(ex);
      }}
      onOpenRun={openRun}
    />
  );
}
