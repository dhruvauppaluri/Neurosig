export async function factorySession(): Promise<Record<string, unknown>> {
  const response = await fetch("/api/factory/v1/session");
  if (!response.ok) throw new Error("factory session fetch failed");
  return response.json();
}

export async function factoryControl(body: Record<string, unknown>): Promise<Record<string, unknown>> {
  const response = await fetch("/api/factory/v1/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error("factory control failed");
  return response.json();
}

export function factorySocket(): WebSocket {
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  return new WebSocket(`${protocol}://${window.location.host}/api/factory/v1/stream`);
}
