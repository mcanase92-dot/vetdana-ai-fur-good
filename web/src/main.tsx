// App boot: load shared same-origin assets, mount with session state lifted
// here so animals added in the intake tab appear in the campaigns tab.
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import App, { loadShared } from "./App";
import type { SharedData } from "./App";
import type { Campaign } from "./types";
import "./styles.css";

function Root() {
  const [shared, setShared] = useState<SharedData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sessionCampaigns, setSessionCampaigns] = useState<Campaign[]>([]);

  useEffect(() => {
    loadShared().then(setShared).catch((e) => setError(String(e)));
  }, []);

  if (error) {
    return <div className="loading" style={{ color: "#DC2626" }}>{error}</div>;
  }
  if (!shared) return <div className="loading">VetDana…</div>;
  return (
    <App
      shared={shared}
      sessionCampaigns={sessionCampaigns}
      addSessionCampaign={(c) => setSessionCampaigns((prev) => [...prev, c])}
    />
  );
}

createRoot(document.getElementById("root")!).render(<Root />);
