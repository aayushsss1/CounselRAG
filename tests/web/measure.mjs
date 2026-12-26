// How good is the checker? node tests/web/measure.mjs BRIEFS.jsonl
//
// The first part runs it over real opinions, which `python -m counselrag.demo.sample BRIEFS.jsonl` draws. Nearly all their
// citations are right, so most warnings are false alarms. The second part makes up citations.
import fs from "node:fs";

import { check, checkText, findCitations, load } from "../../web/check.js";

const read = (name) => fs.readFileSync(new URL(`../../web/data/${name}`, import.meta.url), "utf8");
const data = load(read("cases.txt"), read("orders.txt"), JSON.parse(read("overruled.json")));
const count = (list) => Object.fromEntries(
  [...list.reduce((m, x) => m.set(x, (m.get(x) ?? 0) + 1), new Map())].sort((a, b) => b[1] - a[1]));

if (process.argv[2]) {
  const texts = fs.readFileSync(process.argv[2], "utf8").trim().split("\n").map((x) => JSON.parse(x).text);
  const start = performance.now();
  const all = texts.flatMap((x) => checkText(x, data)).map((x) => x.result).filter((x) => x.status !== "short");
  console.log(`${texts.length} opinions, ${all.length} full citations, ${Math.round(performance.now() - start)} ms`);
  console.log(count(all.map((x) => (x.status === "overruled" ? "found" : x.status))));
  console.log("remarks on found ones", count(all.flatMap((x) => x.problems)));
  const warned = all.filter((x) => ["not found", "other name", "inside"].includes(x.status) || x.problems.some((p) => p !== "no name"));
  console.log(`${warned.length} get a warning of any kind, ${(100 * warned.length / all.length).toFixed(1)}%`);
}

let seed = 20261226;
const random = (n) => {
  seed = (seed * 48271) % 2147483647;
  return seed % n;
};
const cases = read("cases.txt").split("\n").filter((x) => /^\d/.test(x)).map((x) => {
  const [us, decided, , name] = x.split("|");
  const [volume, page] = us.split(" ").map(Number);
  return { volume, page, year: decided.slice(0, 4), name };
}).filter((x) => x.volume <= 572 && / v\. /.test(x.name));
const pick = () => cases[random(cases.length)];
const party = (x, side) => x.name.split(" v. ")[side];
// As lawyers write names (Bluebook, table T6). Kept apart from the list in check.js on purpose.
const BLUEBOOK = {
  Association: "Ass'n", Board: "Bd.", Building: "Bldg.", Commission: "Comm'n", Commissioner: "Comm'r", Company: "Co.", Construction: "Constr.",
  Corporation: "Corp.", County: "Cnty.", Department: "Dep't", Development: "Dev.", Distributing: "Distrib.", District: "Dist.", Education: "Educ.",
  Electric: "Elec.", Environmental: "Env't", Equipment: "Equip.", Federal: "Fed.", Government: "Gov't", Hospital: "Hosp.", Industries: "Indus.",
  Insurance: "Ins.", International: "Int'l", Manufacturing: "Mfg.", National: "Nat'l", Products: "Prods.", Protection: "Prot.", Railroad: "R.R.",
  Railway: "Ry.", Relations: "Rels.", School: "Sch.", Schools: "Schs.", Service: "Serv.", Services: "Servs.", Society: "Soc'y", System: "Sys.",
  Telephone: "Tel.", Transportation: "Transp.", University: "Univ.",
  Alabama: "Ala.", Arizona: "Ariz.", Arkansas: "Ark.", California: "Cal.", Colorado: "Colo.", Connecticut: "Conn.", Delaware: "Del.",
  Florida: "Fla.", Georgia: "Ga.", Illinois: "Ill.", Indiana: "Ind.", Kansas: "Kan.", Kentucky: "Ky.", Louisiana: "La.", Maine: "Me.",
  Maryland: "Md.", Massachusetts: "Mass.", Michigan: "Mich.", Minnesota: "Minn.", Mississippi: "Miss.", Missouri: "Mo.", Montana: "Mont.",
  Nebraska: "Neb.", Nevada: "Nev.", "New Hampshire": "N.H.", "New Jersey": "N.J.", "New Mexico": "N.M.", "New York": "N.Y.",
  "North Carolina": "N.C.", "North Dakota": "N.D.", Oklahoma: "Okla.", Oregon: "Or.", Pennsylvania: "Pa.", "Rhode Island": "R.I.",
  "South Carolina": "S.C.", "South Dakota": "S.D.", Tennessee: "Tenn.", Texas: "Tex.", Vermont: "Vt.", Virginia: "Va.",
  Washington: "Wash.", Wisconsin: "Wis.", Wyoming: "Wyo.",
};
// A state that is a party by itself is written out: "Smith v. Pennsylvania".
const shorten = (name) => name.split(" v. ").map((side) => (side in BLUEBOOK ? side
  : side.replace(/(?:New|North|South|Rhode) [A-Z][a-z]+|[A-Z][a-z]+/g, (x) => BLUEBOOK[x] ?? x.split(" ").map((y) => BLUEBOOK[y] ?? y).join(" ")))).join(" v. ");
const long = cases.filter((x) => shorten(x.name) !== x.name);
const MADE_UP = {
  "invented name, volume and page": () => {
    const [a, b, c] = [pick(), pick(), pick()];
    return `${party(a, 0)} v. ${party(b, 1)}, ${c.volume} U.S. ${1 + random(900)} (${c.year})`;
  },
  "invented name on the page of a real decision": () => {
    const [a, b, c] = [pick(), pick(), pick()];
    return `${party(a, 0)} v. ${party(b, 1)}, ${c.volume} U.S. ${c.page} (${c.year})`;
  },
  "the same with a name in short form": () => {
    const [a, b, c] = [long[random(long.length)], long[random(long.length)], pick()];
    return `${shorten(`${party(a, 0)} v. ${party(b, 1)}`)}, ${c.volume} U.S. ${c.page} (${c.year})`;
  },
  "real name and year, wrong page": () => {
    const [a, b] = [pick(), pick()];
    return `${a.name}, ${a.volume} U.S. ${b.page === a.page ? b.page + 1 : b.page} (${a.year})`;
  },
  "real decision, year off by 5": () => {
    const a = pick();
    return `${a.name}, ${a.volume} U.S. ${a.page} (${Number(a.year) + 5})`;
  },
  "real and correct": () => {
    const a = pick();
    return `${a.name}, ${a.volume} U.S. ${a.page} (${a.year})`;
  },
  "real and correct, name in short form": () => {
    const a = long[random(long.length)];
    return `${shorten(a.name)}, ${a.volume} U.S. ${a.page} (${a.year})`;
  },
};
for (const [kind, make] of Object.entries(MADE_UP)) {
  const results = Array.from({ length: 5000 }, () => {
    const found = findCitations(`As held in ${make()}, this is so.`);
    if (found.length !== 1) return "not read as one citation";
    const x = check(found[0], data);
    if (x.status === "overruled" || x.status === "found") return x.problems.length ? (x.problems.join() === "no name" ? "found, says that no name was read" : "found, with a warning") : "found, no warning";
    return x.status;
  });
  console.log(kind, count(results));
}
