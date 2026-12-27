import { useEffect, useState } from "react";
import { factoryControl, factorySession, factorySocket } from "./factoryApi";
import { anatomyHonesty, flashHonesty } from "./factoryDisplay";

export function FactoryApp() {
  const [session, setSession] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    factorySession().then(setSession).catch((err: Error) => setError(err.message));
    const socket = factorySocket();
    socket.onmessage = (message) => {
      const payload = JSON.parse(message.data);
      if (payload.type === "manifest") setSession(payload.payload);
      if (payload.payload?.metrics) setMetrics(payload.payload.metrics);
    };
    socket.onerror = () => setError("Factory WebSocket failed. Start the factory or viz server.");
    return () => socket.close();
  }, []);

  if (!session) {
    return <div className="app"><div className="topbar">{error ?? "Connecting to Brain Factory dashboard…"}</div></div>;
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">NeuroSig Brain Factory</div>
        <div className="banner">{anatomyHonesty()} {flashHonesty()}</div>
        <a href="/" style={{ color: "#4cc9f0" }}>Existing viewer</a>
      </header>
      <aside className="panel">
        <h2>Session</h2>
        <button onClick={() => factoryControl({ generate: true, seed: Number(session.controls?.seed ?? 1) + 0 }).then(setSession)}>
          Generate New Session
        </button>
        <p className="inspect">
          Factory {session.factory_version} · calibration {session.calibration_status}. Placeholder priors are not real-data calibrated.
        </p>
        <p className="inspect">{session.unavailable_modes?.reaching_latent?.reason}</p>
        <p className="inspect">{session.unavailable_modes?.synthetic_vs_real_validation?.reason}</p>
        <div className="row">
          <button onClick={() => factoryControl({ view: "truth" }).then(setSession)}>Truth</button>
          <button onClick={() => factoryControl({ view: "detector" }).then(setSession)}>Detector sees</button>
          <button onClick={() => factoryControl({ view: "compare" }).then(setSession)}>Compare</button>
        </div>
        <p className="inspect">
          Open the runnable dashboard at <a href="/factory/">/factory/</a>. This React panel reuses the same factory API.
          The 3D factory view uses simplified mouse region volumes in probe_um, not brain.glb.
        </p>
      </aside>
      <div className="stage">
        <iframe title="Brain Factory 3D dashboard" src="/factory/" style={{ width: "100%", height: "100%", border: 0 }} />
      </div>
      <aside className="metrics">
        <h2>Metrics vs simulator ground truth</h2>
        <div className="stat"><span>Generated spikes</span><strong>{metrics?.generated_spikes ?? session.metrics?.generated_spikes}</strong></div>
        <div className="stat"><span>Detections</span><strong>{metrics?.detected_events ?? session.metrics?.detected_events}</strong></div>
        <div className="stat"><span>F1</span><strong>{metrics?.f1 ?? session.metrics?.f1 ?? "n/a"}</strong></div>
        <p className="inspect">{session.honesty?.localization}</p>
        <p className="inspect">{session.honesty?.detector}</p>
      </aside>
      <footer className="timeline">
        <div className="clock">Factory playback uses the generated session. Scrubbing does not regenerate ground truth.</div>
      </footer>
    </div>
  );
}
