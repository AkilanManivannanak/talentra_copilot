/** Jaro-Winkler similarity: 1 is identical. Good at typos and spelling variants in names. */
export function similar(a: string, b: string): number {
  if (a === b) return 1;
  if (!a || !b) return 0;
  const reach = Math.max(0, Math.floor(Math.max(a.length, b.length) / 2) - 1);
  const used = new Set<number>();
  const left: string[] = [];
  for (let i = 0; i < a.length; i++)
    for (let j = Math.max(0, i - reach); j <= Math.min(b.length - 1, i + reach); j++)
      if (!used.has(j) && a[i] === b[j]) { used.add(j); left.push(a[i]!); break; }
  if (!left.length) return 0;
  const right = [...used].sort((x, y) => x - y).map((j) => b[j]!);
  const swaps = left.filter((c, i) => c !== right[i]).length / 2;
  const jaro = (left.length / a.length + left.length / b.length + (left.length - swaps) / left.length) / 3;
  let prefix = 0;
  while (prefix < 4 && a[prefix] && a[prefix] === b[prefix]) prefix++;
  return jaro + prefix * 0.1 * (1 - jaro);
}

const JOINERS = new Set(["al", "el", "bin", "ibn", "bint", "de", "da", "del", "van", "von", "der", "mr", "mrs", "ms", "dr"]);
export const nameParts = (name: string) =>
  name.normalize("NFD").replace(/\p{M}/gu, "").replace(/ß/g, "ss").replace(/ø/gi, "o").replace(/ł/gi, "l").toLowerCase().replace(/['’`]/g, "").split(/[^\p{L}]+/u).filter((p) => p && !JOINERS.has(p));

/** Compare two full names in any order. Every part of the shorter name has to find a partner in the longer one. */
export function nameScore(a: string, b: string): number {
  let [short, long] = [nameParts(a), nameParts(b)];
  if (short.length > long.length) [short, long] = [long, short];
  if (!short.length) return 0;
  const free = [...long];
  let total = 0;
  for (const part of short) {
    const scores = free.map((f) => (part.length === 1 || f.length === 1 ? (part[0] === f[0] ? 0.9 : 0) : similar(part, f)));
    const best = Math.max(...scores);
    total += best;
    free.splice(scores.indexOf(best), 1);
  }
  // One shared word is not a match for a full name.
  const alone = short.length === 1 && long.length > 1 ? 0.85 : 1;
  // Spacing varies: Abdul Rahman is also written Abdulrahman.
  return Math.max((total / short.length) * alone, similar(short.join(""), long.join("")) * alone);
}
