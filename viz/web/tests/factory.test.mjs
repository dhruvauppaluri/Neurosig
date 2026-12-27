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
