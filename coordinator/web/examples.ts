import { type Detail, type QueueItem, api } from "./api.ts";
import { REPLIES, REVIEWS } from "./example-texts.ts";

export const wanted = (): string | undefined => {
  const name = new URLSearchParams(location.search).get("try") ?? "";
  return Object.hasOwn(REPLIES, name) || Object.hasOwn(REVIEWS, name) ? name : undefined;
};

/** Puts the example on the desk, once: the address is cleaned first so a reload does not add it again. */
export async function openExample(name: string): Promise<{ proposal?: number; review?: number }> {
  history.replaceState(null, "", location.pathname);
  if (Object.hasOwn(REVIEWS, name)) return { review: (await api<{ id: number }>("/api/reviews", "POST", REVIEWS[name])).id };
  // Any waiting candidate with open times will do. Ruben has only asked a question so far, so try him first.
  const queue = await api<QueueItem[]>("/api/queue");
  for (const item of [...queue].sort((a, b) => Number(b.name.startsWith("Ruben")) - Number(a.name.startsWith("Ruben")))) {
    const d = await api<Detail>(`/api/proposals/${item.id}`);
    if (d.offered.length < 2) continue;
    return { proposal: (await api<{ proposalId: number }>("/api/inbox", "POST", { from: d.email, body: REPLIES[name]!(d.offered) })).proposalId };
  }
  return {};
}
