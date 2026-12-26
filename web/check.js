// Finds the Supreme Court citations in a text and checks each one. No page code here, so that
// Node can test it. Everything runs in the visitor's browser: the text is never sent anywhere.

// Early volumes are often cited by the name of the reporter: "1 Cranch 137" is 5 U.S. 137.
const REPORTERS = { dall: 0, cranch: 4, wheat: 13, pet: 25, how: 41, black: 65, wall: 67 };
const LENGTHS = { dall: 4, cranch: 9, wheat: 12, pet: 16, how: 24, black: 2, wall: 23 };

// Some people and databases leave out the full stops: "163 US 537".
const REPORTER = String.raw`(?<us>U\.?\s?S\.?)|(?<sct>S\.?\s?Ct\.?)|(?<led>L\.?\s?Ed\.?(?<second>\s?2d)?)` +
  String.raw`|(?<early>Dall|Cranch|Wheat|Pet|How|Black|Wall)\b\.?`;
const CITE = new RegExp(
  String.raw`(?<![\w.§$-])(?<volume>\d{1,3})\s+(?:${REPORTER})\s*(?:\(\d+\s+[A-Z][a-z]+\.?\)\s*)?` +
  String.raw`(?:(?<short>,?\s*at\s+)|,?\s*(?<blank>_{2,}|-{3,}|[–—]{2,}|—)|)(?<page>\d{1,4})?(?![\d]|\s*U\.\s?S\.)`,
  "g",
);

// How law reviews and courts shorten words (Bluebook, table T6), where the short form is not simply
// the start of the word. Short forms of names of states are here only to know their full stop.
const SHORT = {
  assn: "association", assocs: "associates", bhd: "brotherhood", bldg: "building", broad: "broadcasting", cmty: "community",
  cnty: "county", commn: "commission", commr: "commissioner", comm: "committee", contl: "continental", dept: "department",
  enters: "enterprises", engg: "engineering", envtl: "environmental", exch: "exchange", fedn: "federation", fedl: "federal",
  govt: "government", grp: "group", hosp: "hospital", intl: "international", invs: "investors", mfg: "manufacturing", mfr: "manufacturer",
  mfrs: "manufacturers", mgmt: "management", mkt: "market", mktg: "marketing", natl: "national", pship: "partnership", prods: "products",
  props: "properties", publg: "publishing", regl: "regional", rels: "relations", ry: "railway", savs: "savings", schs: "schools",
  rr: "railroad", servs: "services", socy: "society", sys: "systems", tpk: "turnpike", trs: "trustees", twp: "township", bd: "board", co: "company",
  // States whose short form is not the start of their name
  ga: "georgia", ky: "kentucky", la: "louisiana", md: "maryland", mo: "missouri", nc: "north carolina", nd: "north dakota",
  nh: "new hampshire", nj: "new jersey", nm: "new mexico", ny: "new york", pa: "pennsylvania", ri: "rhode island",
  sc: "south carolina", sd: "south dakota", va: "virginia", vt: "vermont",
};
const SHORTENED = new Set([...Object.keys(SHORT), ...("acad accts adver agric appar assoc atl balt cath chem chems condo cong conserv " +
  "consol constr coop corp corps corr def dev dist distrib dists div econ educ elec equip exec fed fin found gen guar hous " +
  "imp imps indem indus info ins inst insts lab labs legis liab litig loc mach med merch metro mfrs mort mortg mun mut org orgs " +
  "pac pers pharm phila pres prob proc prof prot rec refin rehab rest ret sav sch sci sec solic sols subcomm sur tech tel telecomm " +
  "temp transp treas unif univ util utils vill wholes " +
  "ala ariz ark calif cal colo conn del fla ill ind kan mass mich minn miss mont neb nev okla ore penn penna tenn tex wash wis wyo")
  .split(" ")]);

const COMMON = new Set(
  ("the of and v vs in re ex parte rel et al inc co corp ltd llc united states state states city county " +
    "people board commission commissioner department dept company corporation association assn " +
    "secretary attorney general director warden us usa america american national bank railroad " +
    "railway ry insurance ins").split(" "),
);

const LAST_VOLUME = 591; // the last volume that the collection covers
const LAST_ORDERS = 572; // the last volume whose orders we know. Later ones start on page 801 or 901.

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
    const joined = before && !cite.short && !before.cites[0].short && /^[\s,\d_–—-]*(?:n\.\s*\d+)?[\s,]*$/.test(gap) &&
      gap.includes(",") && !before.cites.some((x) => x.kind === kind);
    if (joined) {
      before.cites.push(cite);
      before.end = end;
      before.text = text.slice(before.start, end);
      continue;
    }
    // "5 U.S. (1 Cranch) 137" and "(1 Cranch) 137" are one citation.
    if (before && start < before.end) continue;
    const name = cite.short ? "" : nameBefore(text, start);
    // There may be a name that we could not read. Then no other citation can speak for this one.
    const unread = !name && /\sv(?:s)?\.?\s/.test(text.slice(Math.max(before?.end ?? 0, start - 150), start));
    found.push({ start, end, text: m[0], cites: [cite], name, unread });
  }
  for (const [n, x] of found.entries()) {
    // The year in brackets, but not that of the next sentence or the next citation.
    const after = text.slice(x.end, Math.min(x.end + 60, found[n + 1]?.start ?? text.length)).split(/\.\s+(?=[A-Z])/)[0];
    const year = after.match(/^[^();]{0,40}\((?:[^()]{0,20}\s)?(1[789]\d\d|20\d\d)\)/);
    x.year = year ? Number(year[1]) : null;
  }
  // "At mile 132 US 26 closes". Without full stops, there must be more that makes it a citation.
  return found.filter((x) => x.cites.length > 1 || x.cites[0].short || x.name || x.unread || x.year || /[._–—-]/.test(x.text) || !/US/.test(x.text));
}

const SMALL = new Set("of the for and ex rel. rel et al. al on in de la du von & to".split(" "));
// Words that stand in front of a name and are not part of it.
const LEADING = new Set(
  ("see cf but accord compare in under and also e.g. the as since from by to of on for that with when while " +
    "although because if both unlike like overruling overruled citing quoting following applying at justice " +
    "id ibid supra").split(" "),
);
const ABBREVIATION = /^(?:[A-Z][\w'’&-]{0,5}\.|(?:[A-Z]\.)+)$/;
const isShort = (word) => ABBREVIATION.test(word) || SHORTENED.has(word.toLowerCase().replace(/[^a-z]/g, ""));
/** Whether a text that should be part of a name holds something else, such as the end of a sentence. */
const endsInside = (text) => /[;:“”"?]|\d{2,}\s+(?:U\.|S\.|L\.)/.test(text) ||
  [...text.matchAll(/([A-Za-z'’]*[a-z)]{4,}\.)\s+[A-Z]/g)].some((m) => !SHORTENED.has(m[1].toLowerCase().replace(/[^a-z]/g, "")));
const SENTENCE_END = /^(?:Court|Act|State|States|Clause|Rule|Case|Id|Ibid|See)\.$/;

/** The words of a party, read backwards from the end of a list. */
function partyBefore(words) {
  let first = words.length;
  while (first > 0 && words.length - first < 14) {
    const word = words[first - 1];
    if (/[;:”"!?]$/.test(word) || SENTENCE_END.test(word)) break;
    if (word.endsWith(".") && first < words.length && !isShort(word) && !SMALL.has(word)) break;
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
  const matter = before.match(/^(?:.*[^\w])?((?:In re|Ex parte|Matter of) [A-Z][^;:“”"()]{0,60})$/i)?.[1];
  if (matter && /^[IEM]/.test(matter) && !/\sv\.?\s/.test(matter) && !endsInside(matter)) return matter;
  const versus = [...before.matchAll(/\sv(?:s)?\.?\s/g)].at(-1);
  if (versus) {
    const right = before.slice(versus.index + versus[0].length).trim();
    const left = partyBefore(before.slice(0, versus.index).split(" "));
    if (left.length && /^[A-Z0-9]/.test(right) && right.length < 130 && !endsInside(right)) {
      return `${left.join(" ").replace(/^[(“"]|,$/g, "")} v. ${right}`;
    }
  }
  return "";
}

const COMBINING = /[\u0300-\u036f]/g;
// Some PDFs lose letters that are printed as one: "Chafn" is Chafin.
const wordsOf = (name) => new Set(
  name.replace(/\bU\.\s?S\.?(?=\s|$)/g, "United States").replace(/\bM['’](?=[A-Za-z])/g, "Mc").toLowerCase().normalize("NFD").replace(COMBINING, "")
    .replace(/['’.]/g, "").replace(/f(?:f?[il]|f)/g, "f").split(/[^a-z0-9]+/).filter((x) => x.length > 1)
    .flatMap((x) => (SHORT[x] ?? x).split(" ")),
);

// "NBC" counts the "Company" of its name, and "NRDC" does not count the "Inc."
const LITTLE_WORDS = new Set("of the and for".split(" "));
const COMPANY_WORDS = new Set("of the and for inc company corp corporation llc ltd".split(" "));
const alike = (x, y) => x === y || (x.length > 2 && y.startsWith(x)) || (y.length > 2 && x.startsWith(y));

function sameParty(a, b) {
  const [left, right] = [wordsOf(a), wordsOf(b)];
  const shared = [...left].filter((x) => [...right].some((y) => alike(x, y)));
  if (shared.some((x) => !COMMON.has(x))) return "yes";
  // "NLRB" and "National Labor Relations Board"
  const initials = (words) => [LITTLE_WORDS, COMPANY_WORDS].map((out) => [...words].filter((x) => !out.has(x)).map((x) => x[0]).join(""));
  if ([[left, right], [right, left]].some(([x, y]) => y.size > 1 && [...x].some((w) => w.length > 2 && initials(y).includes(w)))) return "yes";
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

/** The overrulings known for one decision. */
function recordsOf(x, data) {
  const records = (x.us && data.records.get(x.us.replace(" U.S. ", " U "))) || [];
  return records.filter((r) => sameName(r.name, x.name) !== "none");
}

/** What is known about one citation. The answer never says that a decision is still good law.
 * `cases` are the decisions it could mean, each with its overrulings. */
export function check(found, data) {
  const answer = (status, cases = [], problems = []) =>
    ({ status, cases: cases.map((x) => ({ ...x, records: recordsOf(x, data) })), problems });
  const full = found.cites.filter((x) => x.page !== null);
  if (!full.length) return answer("no page");
  const us = full.find((x) => x.kind === "U");
  if (found.cites[0].short) return answer("short", us && !order(us, data) ? around(us, data) : []);
  const matches = full.map((x) => data.byCite.get(`${x.volume} ${x.kind} ${x.page}`) ?? []);
  const all = [...new Set(matches.flat())];
  if (!all.length) return answer(...notFound(found, us, data));
  const named = found.name ? bestNamed(found.name, all) : all;
  if (!named.length) return answer("other name", all);
  // Without a name, a page with several decisions could mean the overruled one.
  const one = (!found.name && named.find((x) => recordsOf(x, data).length)) || closest(named, found.year);
  const problems = [];
  if (!found.name) problems.push(new Set(named.map((x) => x.name)).size > 1 ? "shared" : "no name");
  if (found.year && Math.abs(found.year - Number(one.decided.slice(0, 4))) > 1) problems.push("year");
  if (matches.some((x) => !x.includes(one))) problems.push("parallel");
  if (found.name && sameName(found.name, one.name) === "one") problems.push("name");
  return answer(recordsOf(one, data).length ? "overruled" : "found", [one], problems);
}

/** The decisions that start last before a page, so that the page is probably in one of them. */
function around(us, data) {
  const starts = (data.starts.get(us.volume) ?? []).filter((x) => x <= us.page);
  return starts.length ? data.byCite.get(`${us.volume} U ${starts.at(-1)}`) : [];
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

function order(us, data) {
  if (data.orders.get(us.volume)?.has(us.page)) return "order";
  return us.volume > LAST_ORDERS && us.page > 800 ? "maybe order" : "";
}

function notFound(found, us, data) {
  if (!us) return ["unknown reporter page"];
  if (us.volume > LAST_VOLUME) return ["after the end"];
  if (us.volume < 1) return ["not found"];
  const kind = order(us, data);
  if (kind) return [kind];
  const same = around(us, data).filter((x) => found.name && sameName(found.name, x.name) !== "none");
  return same.length ? ["inside", [closest(same, found.year)]] : ["not found"];
}

/** Everything the page shows: one entry for each decision, in the order of the text. */
export function checkText(text, data) {
  const results = findCitations(text).map((x) => ({ ...x, result: check(x, data) }));
  // A citation without a name needs no remark if the text names the same decision elsewhere.
  for (const x of results) {
    const alone = !x.unread && x.result.problems.join() === "no name" && x.result.cases[0].us;
    if (alone && results.some((y) => y.name && !y.result.problems.length && y.result.cases[0]?.us === alone && y.result.status === x.result.status)) {
      x.result.problems = [];
    }
  }
  // "347 U.S., at 490" belongs to the last full citation of the same volume, if there is one.
  results.forEach((x, i) => {
    if (x.result.status !== "short") return;
    const { volume, kind } = x.cites[0];
    const full = results.slice(0, i).reverse().find((y) =>
      y.result.status !== "short" && y.cites.some((c) => c.volume === volume && c.kind === kind));
    if (full) x.of = results.indexOf(full);
  });
  return results;
}
