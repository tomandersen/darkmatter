const KINDS = { curve: "Rotation curve", dm: "Dark matter density", gas: "Gas density" };
const byId = id => document.getElementById(id);
const plain = text => text.toLowerCase().replace(/[\s-]/g, "");

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

// "ngc55" and "ugc 731" both work: SPARC pads its numbers with zeros, people don't
function matches(name, search) {
  const wanted = plain(search);
  return plain(name).includes(wanted) || plain(name).replace(/([a-z])0+(?=\d)/, "$1").includes(wanted);
}

const hasImage = (run, kind) => !(run === "Newton" && kind === "dm");
const imagePath = (run, kind, name) => `images/${run}/${kind}/${name}.webp`;
const galaxyLink = name => `galaxy.html?g=${encodeURIComponent(name)}`;

function plot(run, kind, name) {
  const size = { curve: [1151, 823], dm: [1288, 1082], gas: [1233, 1050] }[kind];
  return element("img", { loading: "lazy", width: size[0], height: size[1], src: imagePath(run, kind, name), alt: `${KINDS[kind]} of ${name}` });
}

function mass(value) {
  return value === null ? "–" : value.toLocaleString("en", { minimumSignificantDigits: 3, maximumSignificantDigits: 3 });
}

function showRuns() {
  for (const run of RUNS) {
    const cells = [run.name, run.params, run.k === null ? "–" : run.k.toFixed(2), run.chi2.toFixed(2), run.mond === null ? "–" : run.mond.toFixed(2)];
    byId("runs").tBodies[0].append(element("tr", {}, ...cells.map(text => element("td", {}, String(text)))));
  }
}

function showGallery() {
  const controls = ["search", "run", "kind", "sort"].map(byId);
  const [search, runs, kinds, sort] = controls;
  runs.append(...RUNS.map(run => element("option", { value: run.id }, run.name)));

  // the choices are kept in the address, so a view can be linked to and Back returns to it
  const query = new URLSearchParams(location.search);
  for (const control of controls) if (query.has(control.id)) control.value = query.get(control.id);
  if (!runs.value) runs.selectedIndex = 0;
  if (!kinds.value) kinds.selectedIndex = 0;
  if (!sort.value) sort.selectedIndex = 0;

  function draw() {
    const run = runs.value;
    kinds.querySelector("[value=dm]").disabled = !hasImage(run, "dm");
    if (!hasImage(run, kinds.value)) kinds.value = "curve";
    const orders = {
      name: (a, b) => a.name.localeCompare(b.name),
      best: (a, b) => a.chi2[run] - b.chi2[run],
      worst: (a, b) => b.chi2[run] - a.chi2[run],
      light: (a, b) => a.mass - b.mass,
      heavy: (a, b) => b.mass - a.mass,
    };
    const shown = GALAXIES.filter(galaxy => matches(galaxy.name, search.value)).sort(orders[sort.value]);
    byId("grid").replaceChildren(...shown.map(galaxy => element("a", { href: galaxyLink(galaxy.name) },
      element("p", { className: "label" }, galaxy.name),
      element("p", { className: "meta", style: "margin: 0 0 6px" }, `χ² per point ${galaxy.chi2[run].toFixed(2)}, baryons ${mass(galaxy.mass)} × 10⁹ M☉`),
      plot(run, kinds.value, galaxy.name))));
    byId("count").textContent = shown.length ? `${shown.length} of ${GALAXIES.length}` : "No galaxy has that name";
    const state = new URLSearchParams(controls.filter(control => control.value).map(control => [control.id, control.value]));
    history.replaceState(null, "", `?${state}`);
  }
  controls.forEach(control => control.addEventListener("input", draw));
  draw();
}

function showGalaxy() {
  const name = new URLSearchParams(location.search).get("g");
  const index = GALAXIES.findIndex(galaxy => galaxy.name === name);
  if (index < 0) {
    byId("name").textContent = "Galaxy not found";
    byId("detail").append("Pick one from the ", element("a", { href: "galaxies.html" }, "list of galaxies"), ".");
    return;
  }
  const galaxy = GALAXIES[index];
  document.title = `${name}: rotation curves and densities`;
  byId("name").textContent = name;
  for (const [id, other, label] of [["previous", GALAXIES[index - 1], "Previous: "], ["next", GALAXIES[index + 1], "Next: "]])
    if (other) Object.assign(byId(id), { href: galaxyLink(other.name), textContent: label + other.name });

  const facts = [
    ["Distance", `${galaxy.distance} Mpc`], ["Inclination", `${galaxy.inc}°`], ["SPARC quality", galaxy.q], ["Data points", galaxy.points],
    ["Flat velocity", galaxy.vflat ? `${galaxy.vflat} km/s` : "–"], ["Baryons (SPARC)", mass(galaxy.mass)], ["Added gas in Rmax", mass(galaxy.added)],
    ["Dark matter in Rmax", mass(galaxy.dmRmax)], ["Dark matter in R200", mass(galaxy.dmR200)], ["R200", `${galaxy.r200} kpc`],
  ];
  byId("detail").append(element("div", { className: "scroll" }, element("table", {},
    element("thead", {}, element("tr", {}, ...facts.map(fact => element("th", {}, fact[0])))),
    element("tbody", {}, element("tr", {}, ...facts.map(fact => element("td", {}, String(fact[1]))))))),
    element("p", { className: "meta" }, "Masses are in 10⁹ solar masses. Added gas and dark matter are from the Add gas fit run."));

  for (const run of RUNS) {
    const mond = run.mond === null ? "" : `, MOND ${galaxy.mond[run.id].toFixed(2)}`;
    byId("detail").append(element("section", { className: "run" },
      element("h2", {}, run.name),
      element("p", { className: "meta" }, `χ² per point ${galaxy.chi2[run.id].toFixed(2)}${mond}`),
      element("div", { className: "plots" }, ...Object.keys(KINDS).filter(kind => hasImage(run.id, kind)).map(kind =>
        element("a", { href: imagePath(run.id, kind, name) }, plot(run.id, kind, name))))));
  }
}

function showTable() {
  const fit = RUNS[0].id;
  const columns = [
    ["Galaxy", galaxy => galaxy.name], ["Baryons", galaxy => galaxy.mass], ["Rmax (kpc)", galaxy => galaxy.rmax],
    ["Added gas in Rmax", galaxy => galaxy.added], ["Dark matter in Rmax", galaxy => galaxy.dmRmax], ["R200 (kpc)", galaxy => galaxy.r200],
    ["Dark matter in R200", galaxy => galaxy.dmR200], ["Total in R200", galaxy => galaxy.totR200],
    ["χ² per point", galaxy => galaxy.chi2[fit]], ["χ² per point (MOND)", galaxy => galaxy.mond[fit]],
  ];
  let sorted = 0, direction = 1;
  const headings = columns.map(([title], column) => {
    const button = element("button", { type: "button" }, title);
    button.addEventListener("click", () => {
      direction = sorted === column ? -direction : 1;
      sorted = column;
      draw();
    });
    return element("th", {}, button);
  });
  byId("table").tHead.append(element("tr", {}, ...headings));

  function draw() {
    const value = columns[sorted][1];
    const order = (a, b) => direction * (sorted ? value(a) - value(b) : value(a).localeCompare(value(b)));
    const shown = GALAXIES.filter(galaxy => matches(galaxy.name, byId("search").value)).sort(order);
    byId("table").tBodies[0].replaceChildren(...shown.map(galaxy => element("tr", {}, ...columns.map(([, read], column) =>
      element("td", {}, column ? mass(read(galaxy)) : element("a", { href: galaxyLink(galaxy.name) }, galaxy.name))))));
    headings.forEach((heading, column) => heading.ariaSort = column !== sorted ? "none" : direction > 0 ? "ascending" : "descending");
    byId("count").textContent = shown.length ? `${shown.length} of ${GALAXIES.length}` : "No galaxy has that name";
  }
  byId("search").addEventListener("input", draw);
  draw();
}
