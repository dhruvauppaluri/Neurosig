import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { FactoryApp } from "./FactoryApp";
import "./index.css";

const factoryView = new URLSearchParams(window.location.search).get("view") === "factory";

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {factoryView ? <FactoryApp /> : <App />}
  </React.StrictMode>,
);
