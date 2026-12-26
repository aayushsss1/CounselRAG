// Finds the Supreme Court citations in a text and checks each one. No page code here, so that
// Node can test it. Everything runs in the visitor's browser: the text is never sent anywhere.

// Early volumes are often cited by the name of the reporter: "1 Cranch 137" is 5 U.S. 137.
const REPORTERS = { dall: 0, cranch: 4, wheat: 13, pet: 25, how: 41, black: 65, wall: 67 };
const LENGTHS = { dall: 4, cranch: 9, wheat: 12, pet: 16, how: 24, black: 2, wall: 23 };

const REPORTER = String.raw`(?<us>U\.\s?S\.)|(?<sct>S\.\s?Ct\.)|(?<led>L\.\s?Ed\.(?<second>\s?2d)?)` +
  String.raw`|(?<early>Dall|Cranch|Wheat|Pet|How|Black|Wall)\b\.?`;
const CITE = new RegExp(
  String.raw`(?<![\w.§$-])(?<volume>\d{1,3})\s+(?:${REPORTER})\s*(?:\(\d+\s+[A-Z][a-z]+\.?\)\s*)?` +
  String.raw`(?:(?<short>,?\s*at\s+)|,?\s*(?<blank>_{2,}|-{3,}|—+)|)(?<page>\d{1,4})?(?![\d]|\s*U\.\s?S\.)`,
  "g",
);

const COMMON = new Set(
  ("the of and v vs in re ex parte rel et al inc co corp ltd llc united states state states city county " +
    "people board commission commissioner department dept company corporation association assn " +
    "secretary attorney general director warden us usa america american national bank railroad " +
    "railway ry insurance ins").split(" "),
);

export const LAST_VOLUME = 591; // the last volume that the collection covers
const LAST_ORDERS = 572; // the last volume whose orders we know. Later ones start on page 801 or 901.
export const CUTOFF = "July 2020";

/** The three data files, ready for lookups. */
export function load(casesText, ordersText, overruled) {
  const byCite = new Map();
  const starts = new Map(); // volume -> sorted first pages of decisions
  const add = (key, found) => {
    if (!byCite.has(key)) byCite.set(key, []);
    byCite.get(key).push(found);
  };
  for (const line of casesText.split("\n")) {
    if (!line) continue;
    const [us, decided, others, name] = line.split("|");
    const found = { us: us && us.replace(" ", " U.S. "), decided, name };
    if (us) {
      const [volume, page] = us.split(" ").map(Number);
      add(`${volume} U ${page}`, found);
      if (!starts.has(volume)) starts.set(volume, []);
      const pages = starts.get(volume);
      if (pages.at(-1) !== page) pages.push(page);
    }
    for (const other of others.split(" ")) {
      if (other) add(other.replace(/([SLM])/, " $1 "), found);
    }
  }
  const orders = new Map();
  for (const line of ordersText.split("\n")) {
    if (!line) continue;
    const [volume, first, ...steps] = line.split(" ").map(Number);
    const pages = new Set([first]);
    let page = first;
    for (const step of steps) pages.add((page += step));
    orders.set(volume, pages);
  }
  const records = new Map();
  for (const x of overruled) {
    const key = x.cite.replace(/\s*U\.\s?S\.\s*/, " U ");
    if (!records.has(key)) records.set(key, []);
    records.get(key).push(x);
    // A few overruled decisions are missing in the case data, or stand on another page there.
    if (!(byCite.get(key) ?? []).some((y) => sameName(x.name, y.name) !== "none")) {
      add(key, { us: x.cite, decided: String(x.decided), name: x.name });
    }
  }
  return { byCite, starts, orders, records };
}

/** Every citation in a text, with parallel ones joined: "347 U.S. 483, 74 S. Ct. 686 (1954)". */
export function findCitations(text) {
  const found = [];
  for (const m of text.matchAll(CITE)) {
    const g = m.groups;
    let volume = Number(g.volume);
    let kind = g.us ? "U" : g.sct ? "S" : g.led ? (g.second ? "M" : "L") : "U";
    if (g.early) {
      const reporter = g.early.toLowerCase();
      if (volume > LENGTHS[reporter]) continue;
      volume += REPORTERS[reporter];
    }
    if (!g.page && !g.blank) continue;
    const start = m.index;
    const end = start + m[0].length;
    const before = found.at(-1);
    const gap = before ? text.slice(before.end, start) : "";
    const cite = { volume, kind, page: g.page ? Number(g.page) : null, short: Boolean(g.short) };
    const joined = before && !cite.short && !before.cites[0].short && /^[\s,\d–-]*(?:n\.\s*\d+)?[\s,]*$/.test(gap) &&
      gap.includes(",") && !before.cites.some((x) => x.kind === kind);
    if (joined) {
      before.cites.push(cite);
      before.end = end;
      before.text = text.slice(before.start, end);
      continue;
    }
    // "5 U.S. (1 Cranch) 137" and "(1 Cranch) 137" are one citation.
    if (before && start < before.end) continue;
    found.push({ start, end, text: m[0], cites: [cite], name: cite.short ? "" : nameBefore(text, start) });
  }
  for (const x of found) {
    const year = text.slice(x.end, x.end + 60).match(/^[^();]{0,40}\((?:[^()]{0,20}\s)?(1[789]\d\d|20\d\d)\)/);
    x.year = year ? Number(year[1]) : null;
  }
  return found;
}

const SMALL = new Set("of the for and ex rel. rel et al. al on in de la du von & to".split(" "));
// Words that stand in front of a name and are not part of it.
const LEADING = new Set(
  ("see cf but accord compare in under and also e.g. the as since from by to of on for that with when while " +
    "although because if both unlike like overruling overruled citing quoting following applying at justice " +
    "id ibid supra").split(" "),
);
const ABBREVIATION = /^(?:[A-Z][\w'’&-]{0,5}\.|(?:[A-Z]\.)+|Transp\.|Constr\.|Pharm\.)$/;
const SENTENCE_END = /^(?:Court|Act|State|States|Clause|Rule|Case|Id|Ibid|See)\.$/;

/** The words of a party, read backwards from the end of a list. */
function partyBefore(words) {
  let first = words.length;
  while (first > 0 && words.length - first < 14) {
    const word = words[first - 1];
    if (/[;:”"!?]$/.test(word) || SENTENCE_END.test(word)) break;
    if (word.endsWith(".") && first < words.length && !ABBREVIATION.test(word) && !SMALL.has(word)) break;
    if (!/^[(“"]?[A-Z0-9]/.test(word) && !SMALL.has(word.replace(/,$/, ""))) break;
    first--;
    if (/^[(“"]/.test(word)) break;
  }
  while (first < words.length && (LEADING.has(words[first].toLowerCase().replace(/[.,]$/, "")) ||
    LEADING.has(words[first].toLowerCase()) || !/^[(“"]?[A-Z0-9]/.test(words[first]))) first++;
  return words.slice(first);
}

/** "Brown v. Board of Education" in front of a citation, or "" if there is no name. */
export function nameBefore(text, start) {
  const before = text.slice(Math.max(0, start - 260), start).replace(/([a-z])-\s+(?=[a-z])/g, "$1")
    .replace(/\s+/g, " ").trim().replace(/,$/, "");
  const versus = [...before.matchAll(/\sv(?:s)?\.?\s/g)].at(-1);
  if (versus) {
    const right = before.slice(versus.index + versus[0].length).trim();
    const ends = /[;:“”"?]|\d{2,}\s+(?:U\.|S\.|L\.)|[a-z)]{4,}\.\s+[A-Z]/.exec(right);
    const left = partyBefore(before.slice(0, versus.index).split(" "));
    if (left.length && /^[A-Z0-9]/.test(right) && right.length < 130 && !ends) {
      return `${left.join(" ").replace(/^[(“"]|,$/g, "")} v. ${right}`;
    }
    return "";
  }
  return before.match(/\b((?:In re|Ex parte|Matter of) [A-Z][^;:“”"()]{0,60})$/)?.[1] ?? "";
}

const COMBINING = /[\u0300-\u036f]/g;
// Some PDFs lose letters that are printed as one: "Chafn" is Chafin.
const wordsOf = (name) => new Set(
  name.replace(/\bU\.\s?S\.?(?=\s|$)/g, "United States").toLowerCase().normalize("NFD").replace(COMBINING, "")
    .replace(/['’.]/g, "").replace(/f(?:f?[il]|f)/g, "f").split(/[^a-z0-9]+/).filter((x) => x.length > 1),
);

const alike = (x, y) => x === y || (x.length > 2 && y.startsWith(x)) || (y.length > 2 && x.startsWith(y));

function sameParty(a, b) {
  const [left, right] = [wordsOf(a), wordsOf(b)];
  const shared = [...left].filter((x) => [...right].some((y) => alike(x, y)));
  if (shared.some((x) => !COMMON.has(x))) return "yes";
  // "NLRB" and "National Labor Relations Board"
  const initials = (words) => [...words].filter((x) => !["of", "the", "and", "for"].includes(x)).map((x) => x[0]).join("");
  if ([[left, right], [right, left]].some(([x, y]) => x.size && y.size > 1 && [...x].some((w) => w.length > 2 && w === initials(y)))) return "yes";
  const telling = (words) => [...words].some((x) => !COMMON.has(x));
  if (telling(left) && telling(right)) return "no";
  return shared.length ? "yes" : "unclear";
}

/** How far two names agree: "both" parties, only "one", or "none". Abbreviations count. */
export function sameName(a, b) {
  const [left, right] = [a, b].map((x) => x.split(/\s+vs?\.?\s+/i));
  if (left.length !== 2 || right.length !== 2) return { yes: "both", unclear: "none", no: "none" }[sameParty(a, b)];
  const pairs = (x, y) => [sameParty(x[0], y[0]), sameParty(x[1], y[1])];
  const told = [pairs(left, right), pairs(left, [...right].reverse())]; // some sources turn the parties round
  if (told.some((x) => x.includes("yes") && !x.includes("no"))) return "both";
  return told.some((x) => x.includes("yes")) ? "one" : "none";
}

/** What is known about one citation. The answer never says that a decision is still good law. */
export function check(found, data) {
  const full = found.cites.filter((x) => x.page !== null);
  if (!full.length) return { status: "no page" };
  if (found.cites[0].short) return { status: "short" };
  const matches = full.map((x) => data.byCite.get(`${x.volume} ${x.kind} ${x.page}`) ?? []);
  const all = [...new Set(matches.flat())];
  const named = found.name ? bestNamed(found.name, all) : all;
  const us = full.find((x) => x.kind === "U");
  if (!all.length) return notFound(found, us, data);
  if (!named.length) return { status: "other name", cases: all };
  const recordsOf = (x) => (x.us && data.records.get(x.us.replace(" U.S. ", " U "))) || [];
  const isOverruled = (x) => recordsOf(x).some((r) => sameName(r.name, x.name) !== "none");
  // Without a name, a page with several decisions could mean the overruled one.
  const one = (!found.name && named.length > 1 && named.find(isOverruled)) || closest(named, found.year);
  const year = Number(one.decided.slice(0, 4));
  const problems = [];
  if (!found.name && new Set(named.map((x) => x.name)).size > 1) problems.push("shared");
  if (found.year && Math.abs(found.year - year) > 1) problems.push("year");
  if (matches.some((x) => !x.includes(one))) problems.push("parallel");
  const records = recordsOf(one).filter((x) => sameName(x.name, one.name) !== "none");
  if (found.name && sameName(found.name, one.name) === "one") problems.push("name");
  return { status: records.length ? "overruled" : "found", case: one, cases: named, records, problems };
}

function bestNamed(name, cases) {
  const by = (how) => cases.filter((x) => sameName(name, x.name) === how);
  const both = by("both");
  return both.length ? both : by("one");
}

function closest(cases, year) {
  if (!year) return cases[0];
  const far = (x) => Math.abs(Number(x.decided.slice(0, 4)) - year);
  return cases.reduce((best, x) => (far(x) < far(best) ? x : best));
}

function notFound(found, us, data) {
  if (!us) return { status: "unknown reporter page" };
  if (us.volume > LAST_VOLUME) return { status: "after the end" };
  if (us.volume < 1) return { status: "not found" };
  if (data.orders.get(us.volume)?.has(us.page)) return { status: "order" };
  if (us.volume > LAST_ORDERS && us.page > 800) return { status: "maybe order" };
  const starts = (data.starts.get(us.volume) ?? []).filter((x) => x < us.page);
  const around = starts.length ? data.byCite.get(`${us.volume} U ${starts.at(-1)}`) : [];
  const same = around.filter((x) => found.name && sameName(found.name, x.name) !== "none");
  if (same.length) return { status: "inside", case: closest(same, found.year) };
  return { status: "not found" };
}

/** Everything the page shows: one entry for each decision, in the order of the text. */
export function checkText(text, data) {
  const results = findCitations(text).map((x) => ({ ...x, result: check(x, data) }));
  // "347 U.S., at 490" belongs to the last full citation of the same volume.
  results.forEach((x, i) => {
    if (x.result.status !== "short") return;
    const { volume, kind } = x.cites[0];
    const full = results.slice(0, i).reverse().find((y) =>
      y.result.status !== "short" && y.cites.some((c) => c.volume === volume && c.kind === kind));
    if (full) x.of = results.indexOf(full);
  });
  return results;
}
