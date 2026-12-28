import React, { Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./index.css";

// The Brain Factory page is a separate lazy chunk; the existing viewer at "/" is unchanged.
const FactoryApp = lazy(() => import("./factory/FactoryApp.tsx"));

const onFactory = window.location.pathname.startsWith("/factory");

createRoot(document.getElementById("root")!).render(
  onFactory ? (
    <Suspense fallback={<div className="fx-fallback">Loading Brain Factory</div>}>
      <FactoryApp />
    </Suspense>
  ) : (
    <React.StrictMode>
      <App />
    </React.StrictMode>
  ),
);
