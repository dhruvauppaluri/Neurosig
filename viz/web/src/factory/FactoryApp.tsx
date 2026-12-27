import { useEffect, useState, type ReactNode } from "react";
import { FactoryController } from "./controller.ts";
import { ControlsPanel } from "./ControlsPanel.tsx";
import { ErrorBoundary } from "./ErrorBoundary.tsx";
import { ControllerContext, useController, useFactory } from "./hooks.ts";
import { Inspector } from "./Inspector.tsx";
import { SceneStage } from "./SceneStage.tsx";
import { Timelines } from "./Timelines.tsx";
import { FooterStats, TopBar } from "./TopBar.tsx";
import { FactoryStore } from "./store.ts";
import "./factory.css";

function isTextEntry(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  return target.tagName === "INPUT" || target.tagName === "SELECT" || target.tagName === "TEXTAREA";
}

function Guarded({ name, children }: { name: string; children: ReactNode }) {
  return (
    <ErrorBoundary
      fallback={(message) => (
        <div className="fx-fallback" role="alert">
          {name} failed to render: {message}
        </div>
      )}
    >
      {children}
    </ErrorBoundary>
  );
}

function Shell() {
  const controller = useController();
  const apiError = useFactory((s) => s.apiError);
  const ready = useFactory((s) => s.manifest !== null);

  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (isTextEntry(event.target)) return;
      if (event.key === " " && event.target instanceof HTMLElement && event.target.tagName === "BUTTON") return;
      if (event.key === " ") {
        if (!controller.store.getState().manifest) return;
        event.preventDefault();
        controller.togglePlay();
      } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        if (!controller.store.getState().manifest) return;
        event.preventDefault();
        const magnitude = event.shiftKey ? 1 : 0.1;
        controller.step(event.key === "ArrowLeft" ? -magnitude : magnitude);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [controller]);

  return (
    <div className="fx-app" data-ready={ready ? "true" : "false"}>
      <Guarded name="Top bar">
        <TopBar />
      </Guarded>
      <Guarded name="Controls">
        <ControlsPanel />
      </Guarded>
      <div className="fx-centre">
        {apiError ? (
          <div className="fx-banner" role="alert">
            {apiError}
          </div>
        ) : null}
        <Guarded name="3D scene">
          <SceneStage />
        </Guarded>
      </div>
      <Guarded name="Inspector">
        <Inspector />
      </Guarded>
      <div className="fx-bottom">
        <Guarded name="Timelines">
          <Timelines />
        </Guarded>
      </div>
      <footer className="fx-footer">
        <FooterStats />
        <a href="/">Neurosig viewer</a>
      </footer>
    </div>
  );
}

export default function FactoryApp() {
  const [controller] = useState(() => new FactoryController(new FactoryStore()));
  useEffect(() => {
    void controller.init();
    return () => controller.dispose();
  }, [controller]);
  return (
    <ControllerContext.Provider value={controller}>
      <Shell />
    </ControllerContext.Provider>
  );
}
