// What is inside the buildings: rooms, their codes and their floors, as the project owner listed them in January 2027.
// Where on its floor a room lies was not in that list. `plans.js` fits the rooms into the true outline, which is an estimate.

import { floorOf } from "../utils/floors";

// A room is [arm, kind, code, name, more]. `arm` is the part of the building, see ARMS. `more`: { note, size: metres along the
// corridor, open: without walls, turned: its courts lie along the corridor, full: over the whole width, words: other ways to write it }
export const KINDS = {
  classroom: { label: "Classroom", tone: "class", size: 11 }, tiered: { label: "Tiered lecture hall", tone: "class", size: 20 }, auditorium: { label: "Auditorium", tone: "class", size: 34, full: true },
  seminar: { label: "Tutorial or seminar room", tone: "class", size: 9 }, lab: { label: "Lab", tone: "lab", size: 11 }, computers: { label: "Computer lab", tone: "lab", size: 12 },
  office: { label: "Office", tone: "office", size: 4.2 }, offices: { label: "Offices", tone: "office", size: 12 }, lobby: { label: "Lobby", tone: "open", size: 12 },
  desk: { label: "Desk", tone: "open", size: 9 }, stacks: { label: "Book stacks", tone: "study", size: 14 }, reading: { label: "Reading hall", tone: "study", size: 14 }, lounge: { label: "Lounge", tone: "study", size: 9 }, pods: { label: "Discussion pods", tone: "study", size: 10 },
  dining: { label: "Dining hall", tone: "food", size: 24 }, cafe: { label: "Cafeteria", tone: "food", size: 12 }, kitchen: { label: "Kitchen", tone: "food", size: 9 }, shop: { label: "Shop", tone: "food", size: 7 }, atm: { label: "ATM", tone: "food", size: 4 },
  club: { label: "Club rooms", tone: "play", size: 10 }, music: { label: "Music room", tone: "play", size: 9 }, art: { label: "Art room", tone: "play", size: 9 }, games: { label: "Indoor games", tone: "play", size: 16 }, council: { label: "Meeting room", tone: "play", size: 10 },
  pool: { label: "Swimming pool", tone: "water", size: 31 }, badminton: { label: "Badminton courts", tone: "play", size: 26 }, squash: { label: "Squash courts", tone: "play", size: 15 }, tabletennis: { label: "Table tennis", tone: "play", size: 15 }, snooker: { label: "Snooker and pool", tone: "play", size: 11 }, gym: { label: "Gymnasium", tone: "play", size: 20 }, yoga: { label: "Yoga studio", tone: "play", size: 14 },
  bedroom: { label: "Room", tone: "living", size: 3.5 }, guest: { label: "Guest room", tone: "living", size: 7 }, home: { label: "Apartment", tone: "living", size: 12 }, clinic: { label: "Health centre", tone: "health", size: 14 },
  plant: { label: "Plant room", tone: "service", size: 12 }, control: { label: "Control room", tone: "service", size: 9 },
  stairs: { label: "Stairs", tone: "service", size: 3.2 }, lift: { label: "Lift", tone: "service", size: 2.6 }, toilets: { label: "Washrooms", tone: "service", size: 5 }, store: { label: "Store room", tone: "service", size: 7 }, walkway: { label: "Walkway", tone: "open", size: 2 }, void: { label: "No floor here", tone: "blank", size: 60 }, blank: { label: "Not described", tone: "blank", size: 1 },
};
export const isService = (kind) => ["stairs", "lift", "toilets", "walkway", "void", "blank"].includes(kind);

/* The parts of each building: a corridor from one point to the next, in metres like all places, with rooms on both sides. `half`: half the
   width of the corridor, 0 where a room fills the whole width. `left`, `right`: how deep the rooms are, seen along the line. Arms that
   meet at a point share it. `seeds`: instead a floor divided around points. */
const arm = (id, line, half, left, right, more) => ({ id, line, half, left, right, ...more });
export const ARMS = {
  "old-academic-block": [
    arm("A", [[14.3, -169.6], [46, -172.5]], 1.1, 9, 8), arm("B", [[46, -172.5], [81, -167]], 1.1, 8, 8),
    arm("L", [[50.6, -180.3], [47.6, -192.6]], 0, 7, 7), arm("C", [[22.9, -193.7], [53.7, -207.9]], 1.2, 9.3, 11.3), arm("W", [[8.8, -187], [8.8, -152]], 0, 4.7, 4.7, { floors: [0, 1] }),
  ],
  "lecture-hall-complex": [arm("S", [[73, -150.5], [86.3, -112.5]], 1.4, 12, 12), arm("N", [[86.3, -112.5], [114.2, -32]], 1.4, 17, 11.5)],
  "rd-block": [arm("A", [[-92.5, -238.9], [-36.5, -258.6]], 1.2, 12, 14), arm("L", [[-36.5, -258.6], [-25.5, -262.4]], 0, 12, 14), arm("B", [[-25.5, -262.4], [28.7, -281.5]], 1.2, 12, 14)],
  library: [arm("N", [[30.6, -233], [47.5, -237.9]], 0, 4.6, 4.6), arm("M", [[28.1, -244.2], [43.1, -248.4]], 0, 4.4, 4.4), arm("S", [[25.35, -255], [40.8, -259.5]], 0, 3.8, 3.8), arm("E", [[41.3, -267.1], [51.5, -232]], 0, 4, 4.5)],
  "service-block": [arm("M", [[61.4, -222.4], [73.4, -186.4]], 0.9, 6.2, 6.2)],
  "student-centre": [arm("M", [[109.9, -14.2], [123.2, 25.2]], 1.6, 21, 19)],
  "girls-hostel": [arm("A", [[96.8, 70.3], [145.2, 64.5]], 0.9, 7.5, 6), arm("B", [[145.2, 64.5], [153.3, 92.8]], 0.9, 0, 7), arm("C", [[153.3, 92.8], [107.6, 109.6]], 0.9, 6, 8)],
  "old-boys-hostel": [arm("A", [[138.8, 175], [180.2, 150]], 0.9, 7, 6), arm("E", [[180.2, 150], [164.2, 124.5]], 0.9, 7, 0), arm("B", [[164.2, 124.5], [115, 143.2]], 0.9, 6, 8)],
  "new-boys-hostel": [arm("H1", [[204.4, 165.6], [173, 211.3]], 1, 8.5, 8.5), arm("H2", [[173, 211.3], [221.6, 244.9]], 1, 9, 9)],
  "sports-block": [arm("M", [[21.9, 118.2], [40, 178]], 1.3, 26, 16, { floors: [0, 1, 2] }), arm("H", [[21.9, 118.2], [40, 178]], 1.3, 0, 16, { floors: [-1] })],
  "faculty-residence": { seeds: [["1", [-192.5, -197.5]], ["2", [-186, -213.5]], ["3", [-169, -199]], ["L", [-180, -201.5]]] },
  "old-faculty-residence": { seeds: [["1", [-148, -222.5]], ["2", [-132, -231.5]], ["3", [-114.5, -224]], ["L", [-131, -221.5]]] },
};

const codes = (arm, kind, list, name = "", more) => list.split(" ").map((code) => [arm, kind, code, name, more]);
const SAME = (floors, make) => Object.fromEntries(floors.map((n) => [n, make(n)]));
const EITHER = (a, b) => ({ note: `On the ${a} or ${b} floor; which one was not said.` });

const students = (arms) => arms.map(([arm, name, note]) => [arm, "bedroom", "", name, { fill: true, note }]);
const reading = (n) => [
  ["E", "lobby", "", "Stairs and lift lobby", { size: 9 }], ["E", "pods", "", "Group discussion pods", { size: 12 }], ["E", "lounge", "", "Quiet corner", { size: 9 }],
  ["N", "reading", `L${n}`, "Quiet reading hall", { words: [`library l${n}`] }], ["M", "computers", "", "Digital library terminals"], ["S", "computers", "", "Computing and electronics lab", { note: "The timetable also lists L1 to L3 as labs and tutorial rooms." }],
];
const DOUBLE = "Single, double and triple rooms. They are not numbered here, and their number is an estimate.";

// What every floor has, and then the rooms floor by floor; 0 is the ground floor
export const INSIDE = {
  "old-academic-block": {
    about: "Classrooms in the C series, and the faculty and administrative wings A and B.",
    every: [["A", "stairs"], ["A", "toilets"], ["B", "lift"], ["B", "stairs"], ["C", "stairs"], ["C", "toilets"], ["L", "lobby", "", "", { size: 12 }]],
    floors: {
      0: codes("C", "classroom", "C01 C02 C03"),
      1: [...codes("C", "classroom", "C11 C12 C13"), ...codes("A", "office", "A-103 A-106 A-108", "Store and Purchase", { size: 6 }), ["B", "offices", "", "Operations"]],
      2: [...codes("C", "classroom", "C21 C22 C23 C24", "Classroom or studio"), ["A", "office", "", "Faculty and administration, wing A", { fill: true }], ["B", "office", "", "Faculty and administration, wing B", { fill: true }]],
      3: [...codes("A", "office", "A-306 A-307", "Office of Faculty Affairs", { size: 6 }), ["B", "office", "B-301", "Faculty office", { size: 5 }], ["B", "offices", "B-309", "Research and Development (IRD), Administration and Accounts", { size: 9 }], ["B", "office", "B-311", "Innovation, Research and Development (IRD)", { size: 6 }], ["A", "office", "", "Offices, wing A", { fill: true }], ["B", "office", "", "Offices, wing B", { fill: true }]],
      4: [...codes("A", "office", "A-403 A-406", "Faculty office", { size: 5 }), ["A", "office", "", "Faculty offices, wing A", { fill: true }], ["B", "office", "", "Visiting Faculty and Professors of Practice", { fill: true }]],
      5: [["A", "office", "", "Faculty offices, wing A", { fill: true }], ["B", "office", "", "Visiting Faculty and Professors of Practice, wing B", { fill: true }]],
    },
  },
  "lecture-hall-complex": {
    about: "Lecture halls for large classes, exams and events of the whole institute.",
    every: [["S", "stairs"], ["S", "toilets"], ["N", "stairs"], ["N", "lift"], ["N", "toilets"]],
    floors: {
      0: [["S", "lobby", "", "Foyer and exhibition space", { full: true, size: 38 }], ["N", "auditorium", "", "Main Auditorium", { size: 42, note: "500 seats.", words: ["auditorium"] }]],
      1: [["S", "tiered", "C101", "", { note: "Large tiered hall, up to 300 seats.", full: true, size: 26 }], ["N", "tiered", "C102", "", { note: "Large tiered hall, up to 300 seats.", full: true, size: 30 }]],
      2: [...codes("N", "tiered", "C201 C208", "Lecture hall", { size: 17 }), ...codes("N", "classroom", "C209 C210 C211 C212", "Lecture hall", { size: 13 }), ...codes("S", "classroom", "C213 C214 C215 C216", "Lecture hall", { size: 13 })],
      3: [...codes("S", "seminar", "301 302"), ["S", "office", "303", "Technical office, Seminar Block", { size: 8 }], ["S", "seminar", "304"], ["S", "office", "305", "Technical office, Seminar Block", { size: 8 }], ["S", "seminar", "306"], ...codes("N", "seminar", "315 316 317 318 319 320 321", "Studio, tutorial or seminar room")],
    },
  },
  "rd-block": {
    about: "Research labs, PhD scholars and faculty in the wings A and B. Also here: the Infosys Centre for Artificial Intelligence, the Centre for Design and New Media, the Centre for Quantum Technologies, the Centres of Excellence in Healthcare, Sustainable Mobility and LiFi, the DataKart Centre of Excellence and the Centre for Intelligent Product Development.",
    every: [["L", "lobby", "", "", { size: 11 }], ["A", "stairs"], ["A", "toilets"], ["B", "stairs"], ["B", "toilets"]],
    floors: {
      0: [...codes("A", "computers", "A006 A007", "Teaching lab, computing and electronics", { size: 16 }), ...codes("B", "computers", "B001 B002", "Teaching lab, computing and electronics", { size: 16 }), ["B", "offices", "B-004", "Research Technical Support", { size: 10 }]],
      1: [...codes("A", "lab", "A102 A106", "Electronics, VLSI and instrumentation lab", { size: 17 }), ["B", "lab", "B105", "Electronics, VLSI and instrumentation lab", { size: 17 }]],
      2: [["B", "office", "B-202", "Faculty office", { size: 5 }], ["A", "lab", "", "Urban Research Lab"], ["A", "lab", "", "Ethnography Lab"], ["B", "lab", "", "Design and Innovation Lab"], ["A", "office", "", "Social Sciences and Humanities", { fill: true }], ["B", "office", "", "Human-Centred Design", { fill: true }]],
      3: [["A", "computers", "", "Raghava Lab", EITHER("3rd", "4th")], ["A", "computers", "", "Sengupta Lab", EITHER("3rd", "4th")], ["B", "computers", "", "Reggenlab", EITHER("3rd", "4th")], ["A", "office", "", "Computational Biology and Mathematics", { fill: true }], ["B", "office", "", "Computer Science faculty", { fill: true }]],
      4: [["B", "office", "B-405", "Faculty office", { size: 5 }], ["A", "computers", "", "Ray Lab", EITHER("3rd", "4th")], ["A", "computers", "", "Tav Lab", EITHER("3rd", "4th")], ["B", "computers", "", "Systems labs", EITHER("3rd", "4th")], ["A", "office", "", "Computational Biology and Mathematics", { fill: true }], ["B", "office", "", "Computer Science faculty", { fill: true }]],
      5: [["B", "lab", "B-515", "WISE Lab"], ["A", "lab", "", "Quantum Computing and Electronics Labs", EITHER("5th", "6th")], ["B", "lab", "", "Space Systems Lab", EITHER("5th", "6th")], ["A", "office", "", "Electronics faculty", { fill: true }], ["B", "office", "", "AI and Signal Processing faculty", { fill: true }]],
      6: [...codes("A", "office", "A-605 A-606", "Electronics, AI and Signal Processing", { size: 5 }), ["A", "lab", "", "Nanoscale Devices Lab", EITHER("5th", "6th")], ["B", "lab", "", "Signal Processing and Biomedical Imaging (SBI) Lab", { ...EITHER("5th", "6th"), words: ["sbi lab"] }], ["A", "office", "", "Electronics faculty", { fill: true }], ["B", "office", "", "AI and Signal Processing faculty", { fill: true }]],
    },
  },
  library: {
    about: "Library and Information Centre, with quiet reading halls on the upper floors.",
    every: [["E", "stairs", "", "", { size: 4 }]],
    floors: {
      0: [["E", "desk", "", "Circulation desk", { size: 16 }], ["E", "lobby", "", "Entrance", { size: 12 }], ["N", "stacks", "", "Book stacks"], ["M", "stacks", "", "Book stacks"], ["S", "lounge", "", "Newspapers and periodicals", { words: ["newspaper lounge", "periodical lounge"] }]],
      ...SAME([1, 2, 3], reading),
    },
  },
  "student-centre": {
    about: "Dining and recreation: the mess, the canteens, shops and the rooms of the clubs.",
    every: [["M", "stairs"], ["M", "lift"], ["M", "toilets"]],
    floors: {
      0: [["M", "dining", "", "Dining mess", { note: "Air-conditioned during lunch." }], ["M", "desk", "", "Security desk", { note: "Main collection point for lost items.", size: 6 }], ["M", "cafe", "", "Cafeteria"], ["M", "atm", "", "ATM"], ["M", "shop", "", "Stationery and print shop", { words: ["print shop", "stationery"] }], ["M", "shop", "", "Daily-needs store"]],
      1: [["M", "dining", "", "Dining mess, upper hall"], ["M", "kitchen", "", "Kitchen"], ["M", "cafe", "", "Night canteen"]],
      2: [["M", "games", "", "Indoor games", { note: "Table tennis, pool, carrom and chess." }], ["M", "music", "", "Music room"], ["M", "art", "", "Art room"], ["M", "club", "", "Student clubs"]],
      3: [["M", "council", "", "Student council"], ["M", "club", "", "Student clubs", { size: 16 }], ["M", "lounge", "", "Common room", { size: 14 }]],
    },
  },
  "sports-block": {
    about: "Indoor sports, with four guest rooms on the upper floor.",
    every: [["M", "stairs", "", "", { side: "left" }]],
    // The order of the rooms on the left is the project owner's. The other half is a hall as high as the building, with its floor one
    // level below the ground floor. A bridge leads over it from the door at the football ground.
    floors: {
      [-1]: [["badminton", "Indoor badminton courts", 21.6], ["pool", "Indoor swimming pool", 27, { note: "Heated.", words: ["swimming pool"] }], ["walkway", "", 2], ["squash", "Squash courts", 11.9, { open: true, turned: true }]].map(([kind, name, size, more]) => ["H", kind, "", name, { size, ...more }]),
      0: [["M", "void", "", "Open to the courts below", { size: 30.6, side: "right" }], ["M", "walkway", "", "", { size: 2.4, side: "right" }], ["M", "void", "", "Open to the pool below", { size: 29.5, side: "right" }],
        ...[["desk", "Reception", 8], ["squash", "Squash courts", 17], ["store", "Store room", 7], ["toilets", "", 8], ["store", "Store room", 8]].map(([kind, name, size]) => ["M", kind, "", name, { size, side: "left" }])],
      1: [["M", "void", "", "Open to the pool and courts below", { side: "right" }],
        ...[["toilets", "", 4], ["gym", "Gymnasium", 11], ["walkway", "", 2], ["tabletennis", "Table tennis arena", 11], ["yoga", "Yoga and aerobics studio", 11], ["snooker", "Snooker and pool tables", 11], ["walkway", "", 2], ["gym", "Gymnasium", 9]]
          .map(([kind, name, size]) => ["M", kind, "", name, { size, side: "left", ...(kind === "gym" && { words: ["gym"] }), ...(kind === "snooker" && { words: ["billiards", "pool table"] }) }])],
      2: [["M", "toilets", "", "", { side: "right" }], ...[1, 2, 3, 4].map((n) => ["M", "guest", "", `Guest room ${n}`, { note: "For visiting speakers and official guests.", side: "right" }])],
    },
  },
  "girls-hostel": {
    about: "More than 380 places, and the Health Centre, which is open day and night.",
    every: [["A", "stairs"], ["A", "toilets"], ["B", "stairs"], ["C", "stairs"], ["C", "toilets"]],
    floors: {
      0: [["A", "clinic", "", "Health Centre", { note: "Infirmary, open 24 hours on all days.", words: ["infirmary", "health center"] }], ["A", "lounge", "", "Common room"], ...students([["A", "Student rooms", "Single and double rooms. They are not numbered here."], ["B", "Student rooms, middle", "Single and double rooms. They are not numbered here."], ["C", "Student rooms, far wing", "Single and double rooms. They are not numbered here."]])],
      ...SAME([1, 2, 3, 4], () => students([["A", "Student rooms", "Single and double rooms. They are not numbered here."], ["B", "Student rooms, middle", "Single and double rooms. They are not numbered here."], ["C", "Student rooms, far wing", "Single and double rooms. They are not numbered here."]])),
    },
  },
  "old-boys-hostel": {
    about: "Wing A, wing B and the extension between them, with 508 beds.",
    every: [["A", "stairs"], ["A", "toilets"], ["E", "stairs"], ["B", "stairs"], ["B", "toilets"]],
    floors: SAME([0, 1, 2, 3, 4, 5], (n) => [...(n ? [] : [["A", "lounge", "", "Common room"]]), ...students([["A", "Wing A", DOUBLE], ["E", "Extension", DOUBLE], ["B", "Wing B", DOUBLE]])]),
  },
  "new-boys-hostel": {
    about: "Two blocks: H1 with 416 beds and H2 with 454.",
    every: [["H1", "stairs"], ["H1", "lift"], ["H1", "toilets"], ["H2", "stairs"], ["H2", "lift"], ["H2", "toilets"]],
    floors: SAME([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], (n) => [...(n ? [] : [["H1", "lounge", "", "Common room"]]), ...students([["H1", "Block H1", DOUBLE], ["H2", "Block H2", DOUBLE]])]),
  },
  "faculty-residence": {
    about: "Homes of the faculty and staff. The two towers have 72 apartments together.",
    every: [["L", "lobby", "", "Lifts and stairs"]],
    floors: SAME([...Array(12).keys()], () => ["1", "2", "3"].map((n) => [n, "home", "", "Apartment"])),
  },
  "old-faculty-residence": {
    about: "Homes of the faculty and staff. The two towers have 72 apartments together.",
    every: [["L", "lobby", "", "Lifts and stairs"]],
    floors: SAME([...Array(12).keys()], () => ["1", "2", "3"].map((n) => [n, "home", "", "Apartment"])),
  },
  "service-block": {
    about: "Power, cooling and water for the campus, and the control rooms.",
    every: [["M", "stairs"]],
    floors: {
      0: [["M", "plant", "", "Electrical substation"], ["M", "plant", "", "Sewage treatment plant"], ["M", "control", "", "Security and maintenance control room"]],
      1: [["M", "plant", "", "Chiller plant", { size: 20 }], ["M", "offices", "", "Maintenance"]],
    },
  },
};

// The rooms of a floor: { id, arm, kind, code, name, title, ...more }. Service rooms come first, so that stairs are at the ends.
const made = new Map();
export function roomsOn(id, floor) {
  const key = `${id} ${floor}`;
  if (!made.has(key)) {
    const own = INSIDE[id], read = ([arm, kind, code = "", name = "", more = {}], n) => ({ ...more, id: `${floor}-${n}`, floor, arm, kind, code, name, title: code || name || KINDS[kind].label, full: more.full ?? KINDS[kind].full, size: more.size ?? KINDS[kind].size });
    made.set(key, [...(floor < 0 ? [] : own.every), ...(own.floors[floor] || [])].map(read));
  }
  return made.get(key);
}
// The lowest floor: 0, or -1 where there is a level below the ground floor
export const lowestOf = (id) => (INSIDE[id]?.floors[-1] ? -1 : 0);
export const isDescribed = (id, floor) => Boolean(INSIDE[id]?.floors[floor]);
// What the list and the search show of a floor
export const listOn = (id, floor) => roomsOn(id, floor).filter((r) => !isService(r.kind) && (r.kind !== "lobby" || r.name));
export const textOf = ({ code, name, kind }) => {
  const label = KINDS[kind].label;
  if (code && name) return name;
  return code || !(["lobby", "desk", "bedroom"].includes(kind) || name.toLowerCase() === label.toLowerCase()) ? label : "";
};

// "C-101", "c 101" and "C101" are the same
const plain = (s) => s.toLowerCase().replace(/&/g, " and ").replace(/[^a-z0-9]+/g, " ").replace(/\b([abcl]) (?=\d)/g, "$1").trim();
let all;
const everyRoom = () => (all ??= Object.keys(INSIDE).flatMap((place) => Object.keys(INSIDE[place].floors).flatMap((n) => listOn(place, Number(n))
  .map((room) => ({ place, room, code: plain(room.code), names: [room.name, ...(room.words || [])].filter(Boolean).map(plain), isMany: room.fill || room.kind === "home" })))));
// Rooms for what somebody types in the search of the map
export function findRooms(text, most = 8) {
  const words = plain(text).split(" ").filter(Boolean);
  if (!words.length || words.join("").length < 2) return [];
  const rank = (r) => (r.code && r.code.startsWith(words[0]) ? 0 : 1);
  return everyRoom().filter((r) => !r.isMany && words.every((w) => [r.code, ...r.names].some((n) => n.split(" ").some((part) => part.startsWith(w))))).sort((a, b) => rank(a) - rank(b)).slice(0, most);
}
// The room of this building that a written location names, or null. A name that stands on several floors needs the floor too.
export function roomIn(place, text, floor) {
  const own = ` ${plain(text || "")} `, here = everyRoom().filter((r) => r.place === place && !r.isMany && (floor === null || r.room.floor === floor));
  const byCode = here.find((r) => r.code && own.includes(` ${r.code} `));
  if (byCode) return byCode.room;
  const named = here.filter((r) => r.names.some((n) => n && own.includes(` ${n} `)));
  return named.length === 1 ? named[0].room : null;
}

const inFloors = (n, { id, levels }) => (n !== null && n < levels && n >= lowestOf(id) ? n : null);
// Where an item lies in a building, as far as its written location says: { floor, room }, each of them or null
export function insideOf(item, place) {
  const said = inFloors(floorOf(item.location), place), room = INSIDE[place.id] ? roomIn(place.id, item.location, said) : null;
  return { floor: said ?? room?.floor ?? null, room };
}
