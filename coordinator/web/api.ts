let token = sessionStorage.getItem("token") ?? "";
export const signedIn = () => token !== "";
export function setToken(value: string) {
  token = value;
  if (value) sessionStorage.setItem("token", value);
  else sessionStorage.removeItem("token");
}
export async function api<T>(url: string, method = "GET", body?: unknown): Promise<T> {
  const response = await fetch(url, {
    method,
    headers: { ...(token ? { authorization: `Bearer ${token}` } : {}), ...(body === undefined ? {} : { "content-type": "application/json" }) },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const isJson = response.headers.get("content-type")?.includes("json");
  const data = isJson ? await response.json() : await response.text();
  if (response.status === 401 && token) {
    setToken("");
    location.reload();
  }
  if (!response.ok) throw new Error(isJson ? data.error : "The server did not answer.");
  return data as T;
}

export interface User { name: string; email: string; role: "viewer" | "coordinator" | "admin" }
export interface QueueItem { id: number; intent: string; needs_care: boolean; name: string; role_title: string; preview: string }
export interface Slot { start: string; end: string; label: string }
export interface Detail {
  id: number; version: number; status: string; intent: string; draft: string; quote: string; reason: string; source: string; needs_care: boolean;
  action: { type: string; slot?: Slot; slots?: Slot[] }; name: string; email: string; role_title: string; stage: string; timezone: string; body: string | null; offered: Slot[];
}
