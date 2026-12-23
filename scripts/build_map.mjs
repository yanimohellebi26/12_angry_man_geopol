// Builds frontend/assets/polar-map.svg: coastlines and graticule seen from the North Pole.
//
//   npm install --prefix /tmp/map world-atlas@2 topojson-client@3 d3-geo@3
//   node scripts/build_map.mjs /tmp/map frontend/assets/polar-map.svg
//
// Coastlines: Natural Earth 1:50m (public domain), through world-atlas.
// Azimuthal equidistant projection, 4 units per degree from the pole, longitude 0 downwards.
// frontend/assets/app.js places the seats and the routes with the same formula.
import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [deps, out] = process.argv.slice(2);
const require = createRequire(pathToFileURL(resolve(deps, "package.json")));
const { feature } = require("topojson-client");
const { geoAzimuthalEquidistant, geoPath } = require("d3-geo");
const atlas = require("world-atlas/land-50m.json");

const UNITS_PER_DEGREE = 4;
const EDGE = 148; // degrees from the pole: leaves Antarctica out
const MIN_STEP = 1.6; // drop points closer than this to the previous one
const MIN_AREA = 9; // drop islets smaller than this (square units)

const projection = geoAzimuthalEquidistant()
  .rotate([0, -90])
  .clipAngle(EDGE)
  .scale((UNITS_PER_DEGREE * 180) / Math.PI)
  .translate([0, 0]);

const rings = [];
let ring = [];
const sink = {
  moveTo: (x, y) => { ring = [[x, y]]; },
  lineTo: (x, y) => { ring.push([x, y]); },
  closePath: () => { rings.push(ring); },
  arc: () => {},
};
geoPath(projection, sink)(feature(atlas, atlas.objects.land));

const area = (r) => Math.abs(r.reduce((s, [x, y], i) => {
  const [u, v] = r[(i + 1) % r.length];
  return s + x * v - u * y;
}, 0) / 2);
const thin = (r) => r.reduce((kept, p) => {
  const last = kept.at(-1);
  if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) >= MIN_STEP) kept.push(p);
  return kept;
}, []);

const land = rings
  .filter((r) => area(r) >= MIN_AREA)
  .map(thin)
  .filter((r) => r.length > 3)
  .map((r) => "M" + r.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L") + "Z")
  .join("");

// Parallels every 30 degrees (the equator apart), meridians every 30 degrees: one per seat.
const circle = (deg) => {
  const r = deg * UNITS_PER_DEGREE;
  return `M0 ${-r}A${r} ${r} 0 1 1 0 ${r}A${r} ${r} 0 1 1 0 ${-r}Z`;
};
const spokes = Array.from({ length: 12 }, (_, i) => {
  const a = (i * Math.PI) / 6;
  const [s, c] = [Math.sin(a), Math.cos(a)];
  const [from, to] = [10 * UNITS_PER_DEGREE, EDGE * UNITS_PER_DEGREE];
  return `M${(s * from).toFixed(1)} ${(c * from).toFixed(1)}L${(s * to).toFixed(1)} ${(c * to).toFixed(1)}`;
}).join("");

const size = EDGE * UNITS_PER_DEGREE;
const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${-size} ${-size} ${2 * size} ${2 * size}">
<g id="map" fill="none">
<path class="graticule" d="${[10, 30, 60, 120].map(circle).join("")}${spokes}"/>
<path class="land" d="${land}"/>
<path class="equator" d="${circle(90)}"/>
</g>
</svg>
`;
writeFileSync(out, svg);
console.log(`${out}: ${Math.round(svg.length / 1024)} KB, ${rings.length} rings`);
