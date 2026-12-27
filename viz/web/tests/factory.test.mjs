import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { anatomyHonesty, factoryPointToDisplay, flashHonesty, FACTORY_FRAME } from "../src/factoryDisplay.ts";

test("factory display stays in probe micrometers and does not claim registration", () => {
  assert.equal(FACTORY_FRAME, "probe_um");
  assert.deepEqual(factoryPointToDisplay([100, 200, 0]), [1, 2, 0]);
  assert.match(anatomyHonesty(), /not Allen CCF registered/i);
  assert.match(anatomyHonesty(), /not a mouse brain/);
  assert.match(flashHonesty(), /visualization decay/);
});

test("factory dashboard page labels simplified mouse anatomy", () => {
  const html = readFileSync(new URL("../factory/index.html", import.meta.url), "utf8");
  assert.match(html, /Simplified mouse brain/);
  assert.match(html, /not Allen CCF registration/);
  assert.match(html, /Reaching-latent \(unavailable\)/);
  assert.doesNotMatch(html, /brain\.glb/);
});

test("factory dashboard page does not repeat an id", () => {
  const html = readFileSync(new URL("../factory/index.html", import.meta.url), "utf8");
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]);
  const repeated = ids.filter((id, index) => ids.indexOf(id) !== index);
  assert.deepEqual(repeated, []);
  assert.equal(ids.includes("behavior"), true);
  assert.equal(ids.includes("behavior-trace"), true);
});

test("factory dashboard documents neuron and event render budgets", () => {
  const html = readFileSync(new URL("../factory/index.html", import.meta.url), "utf8");
  assert.match(html, /NEURON_BUDGET 256/);
  assert.match(html, /EVENT_BUDGET 4000/);
});
