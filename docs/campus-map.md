# Campus map: data report (phases 1 to 5)

OpenStreetMap data taken 1 January 2027. No map service is contacted when the map opens; the data is part of the site.

## How it was checked

1. Shapes come from OpenStreetMap through the Overpass API, unchanged.
2. The labelled site plan in IIITD's 2023 growth study was laid over them using only four corners of the campus wall. The 11 mapped buildings on that plan then landed 0 to 6 m from their OpenStreetMap position, with a middle value of about 3 m, measured in 2 m steps. Much of that is the plan itself: it is a small drawing, and even the wall corners are 2 to 10 m off.
3. The outlines were compared by eye with satellite pictures, which were used for looking only.
4. The mapped wall encloses 21.9 acres. IIITD's 2025 notice says 22.4 of its 25 acres are in its clear possession.

## Decided by the project owner

- Names and shapes follow OpenStreetMap, with two exceptions asked for by the owner: its "Academic Block" is called Lecture Hall Complex, as on IIITD's plan, and its cricket ground is called Cricket Nets. The old names still work in search.
- Gate names follow the Odyssey map, without its West Gate, and without New Gate and Gate 5, which the college has closed (January 2027). Faculty Gate, where the road of the faculty homes leaves the campus, is named by the owner.
- Students collect items from security in the Student Centre. Every other building has its own collection point for lost items.
- The estimates below are accepted. More footpaths and parking outlines are not needed, and there are no bridges. Greenery was asked for later and is decorative (see below).
- Building entrances are added only where the project owner marks them.
- The cricket place is no full ground: it has two practice nets side by side. Its green fills the whole block between the four roads. OpenStreetMap's outline does not: one corner crosses a road and another side stops short of one. So this outline is taken from the roads around it, 1 m inside their middle lines (`shapeFrom: owner`).

## Buildings

Heights are estimates: no source gives them. A floor is taken as 3.9 m in halls and offices and 3.1 m in hostels and homes.

| Place | Map id | Floors | Floors from | Height |
|---|---|---|---|---|
| Lecture Hall Complex | `lecture-hall-complex` | 6 | OpenStreetMap | 23.4 m |
| Old Academic Block | `old-academic-block` | 6 | OpenStreetMap | 23.4 m |
| R&D Block | `rd-block` | 7 | OpenStreetMap (IIITD 2018 says 8) | 27.3 m |
| Library | `library` | 4, estimated | Photograph in the IIITD architect notice; Odyssey also says 4 | 15.6 m |
| Service Block | `service-block` | 3, estimated | Photograph (Odyssey says 2) | 11.7 m |
| Student Centre | `student-centre` | 4 | OpenStreetMap (IIITD 2014 says 3) | 15.6 m |
| Girls Hostel | `girls-hostel` | 5 | OpenStreetMap | 15.5 m |
| Old Boys Hostel | `old-boys-hostel` | 6 | OpenStreetMap | 18.6 m |
| New Boys Hostel (H1, H2) | `new-boys-hostel` | 10 | OpenStreetMap (IIITD 2018 says 11) | 31.0 m |
| Faculty Residence | `faculty-residence` | 12 | IIITD 2018 | 37.2 m |
| Old Faculty Residence | `old-faculty-residence` | 12, estimated | Photographs (Odyssey says 4) | 37.2 m |
| Sports Block | `sports-block` | 3 | OpenStreetMap (IIITD 2018 says 4) | 15 m, from a photograph |
| Nescafe (Hostels) | `nescafe` | 1, estimated | Odyssey map; it is a kiosk | 3.9 m |
| Nescafe (Library) | `nescafe-library` | 1, estimated | Project owner; it is a kiosk | 3.9 m |
| Tapri | `tapri` | 1, estimated | Project owner; it is a small stall | 2.8 m |
| Bio Waste Manager | `bio-waste` | 1, estimated | Project owner | 3.5 m |

The height is that of the main roof. Lower wings and higher towers follow photographs, so their heights are estimates.

## Height of the ground

No source gives heights. The project owner described them, and every number here is an estimate. They are in `frontend/src/campus/levels.js`. Only the 3D map shows them; walking times do not count them.

- **Whole campus:** climbs 6 m from the front to the road along the back (east) wall, over 120 m.
- **Hostels:** up to 2 m above the slope around them, but no higher than the back road.
- **Sports area:** the football, volleyball, basketball and tennis grounds lie level, all at one height (1.2 m below the front of the campus), as the project owner says that courts are flat. At the roads a wall of rocks set in cement holds the ground; towards the Sports Block there is a slope of grass. Stairs with rails go down from the road past the hostels to the football ground, near the IIITD sign. A fence runs around the basketball and tennis courts, on top of the wall and along the other two grounds, with one entry from the football ground. All asked for by the project owner; heights, sizes and exact spots are estimates (`sports.js`, drawn by `sports3d.js`). The cricket nets follow the slope.
- **Road between the New and the Old Boys Hostel:** goes down steeply to the courts, from 6 m to 1.7 m. The ground between it and the Old Boys Hostel is rocky and uneven. Both as the project owner describes them; the steepness, the rocks and the exact edge of the rocky ground are estimates.
- **Library:** level with the top row of the amphitheatre (3.6 m above its floor), together with the path along its front. Concrete stairs go down from there.

## Railway and metro

The four railway tracks east of the campus, the metro tracks, the stations Harkesh Nagar Okhla and Govind Puri with their entrances, and the ways to them come from OpenStreetMap (`scripts/campus/build-railways.mjs` writes `railways.geo.json`). Nothing else of the city is shown. The tracks fade out at the ends, and none of this is part of reports. Small labels at the edge of the map point to the stations.

- **To Govind Puri:** a road from Gate 1 (about 960 m), one from North Gate and one from Faculty Gate (about 635 m), which all join.
- **To Harkesh Nagar Okhla:** a footpath from East Gate (about 305 m), for people on foot only.

Estimates, marked `estimated` in the file where they are a line of their own: the first 196 m from Gate 1 (the project owner says the cabs leave through Gate 1; OpenStreetMap has no road that joins that opening to the road to Govind Puri), and the last metres to the entrances (26 m and 10 m), where OpenStreetMap ends its lines. Inside, the road past the corner of the Lecture Hall Complex is led up to 3.2 m aside, because OpenStreetMap has the corner 0.4 m from its middle. Bends are drawn rounder than they are mapped. The houses at the entrances and the bridges to the stations are made up.

## Building details

The outlines stay OpenStreetMap's. What stands on them follows photographs in IIITD's gallery and building documents. Window numbers and sizes, tower heights and colours are estimates.

| Building | Taken from photographs | Not seen, or a guess |
|---|---|---|
| Old Academic Block | Six-floor slab with sunshades, tower with sign, lower south wing with solar panels, low front wing | The front wing is not in OpenStreetMap; its position and size are estimates |
| Lecture Hall Complex | Curved glass and stone front, colonnade, higher end blocks | Back, towards the boundary wall |
| R&D Block | Glass and stone north front, thin roof, solar panels, west end | South and east sides |
| Library | Three blank stone arms with glass between, raised north arm, water tank | Back wall |
| Service Block | Grey stone, window rows, chimneys | Exact place of the chimneys |
| Student Centre | Green sails, brown stone, two domes, stair tower | That the sails face west |
| Girls and Old Boys Hostels | Brown walls with cream floor lines, open stairs at the arm ends | Which arm end has the stair drawn here |
| New Boys Hostel | Ribs between windows, upper band, stair towers | Sides not in the photographs |
| Faculty Residence, Old Faculty Residence | Balconies, white strips and stair towers | Which of the two photographed towers stands on which outline |
| Sports Block | Terracotta frame, stepped seating, yellow entrance | Other three sides |

Sides not seen have plain rows of windows, one row for each floor.

## Entrances

Marked by the project owner on pictures of the 3D map, so each may be a few metres off along its wall. They are kept as `entrances` in `places.json`. The 3D map draws a door under a green canopy and the flat map a small green arrow; these are markers, not how the real doors look.

- **Lecture Hall Complex:** the long back wall facing the boundary road, just north of the step in it.
- **Student Centre:** the narrow side with green sails, facing the Lecture Hall Complex, near its inner corner; the opposite side, facing the Girls Hostel; and the middle of the two walls that stand out next to these, one on each side. All four are for entry and exit. The owner's picture shows only the one towards the Girls Hostel; the other was taken as its counterpart.
- **Old Academic Block:** both ends of the low front wing, and the back wall where the footpaths by the Nescafe and the Library meet.
- **R&D Block:** middle of the glass front, where the footpath on the map meets it, and middle of the back.
- **Sports Block:** the yellow doorway on the football side, with a balcony above it, and the inner corner facing North Gate.
- **Girls Hostel:** middle of the long wall facing the boundary road, and middle of the back wall of its courtyard.
- **Old Boys Hostel:** middle of the long wall facing the boundary road, and middle of the back wall of its courtyard.
- **New Boys Hostel:** middle of the long wall facing the boundary road, and the wall facing the Cricket Nets, about 8 m from the stair tower.

## Estimated

- **Front wing of the Old Academic Block:** not in OpenStreetMap. Placed from photographs as a 35 x 9.2 m rectangle across the west end.
- **IIITD board on the tower of the Old Academic Block:** the look follows the project owner's picture (white board, black letters, green D); the owner marked the tower. Drawn as wide as the tower, as the owner asked, with its upper edge level with the tower's.
- **Air conditioning units on the Lecture Hall Complex:** the project owner asked for big outdoor units on both ends. Their number (one on each upper floor, in two columns), size (1.6 by 2.3 m) and brackets are estimates.
- **Service Block:** not in OpenStreetMap. Placed from the official plan as a 38 x 12 m rectangle beside the east wall. It may be a few metres off.
- **Generators, chillers and plantation at the Service Block:** asked for by the project owner: diesel generators at its south end, chillers on its roof and a dense mixed plantation at its north end. Numbers, sizes and exact spots are estimates.
- **Air duct at the Student Centre:** the owner marked the corner. Drawn on the long wall facing the boundary road, 8 m from the corner near the Lecture Hall Complex, going up from the ground into the building.
- **Footpaths around the Library:** one along its front and side, and one from the amphitheatre's path to the back of the Old Academic Block. Not in OpenStreetMap; drawn by the project owner on a picture of the 3D map, so they may be a few metres off.
- **Footpath along the Lecture Hall Complex:** on its curved side, between the two roads at its ends. Not in OpenStreetMap; the project owner says it is there. Drawn 3 m from the wall, which is an estimate.
- **Nescafe (Library):** not in OpenStreetMap. The project owner says it stands between the Old Academic Block and the Library. Drawn in the middle of that gap, 10 x 6 m like the other Nescafe; its exact spot and size are not measured. Its counter faces the amphitheatre, because the other sides stand close to walls; that is an estimate.
- **Tapri:** the snacks and tea stall, not in OpenStreetMap. The project owner says it stands behind the Library, near the footpath at the south end. Drawn there as a 6 x 3.5 m stall; its exact spot and size are not measured.
- **Looks of the kiosks and the tapri** (`kiosks.js`, `kiosks3d.js`): after the project owner's photographs of a Nescafe kiosk and of the tapri. The bench in front of the tapri and the one on its right, and that students have snacks, coffee and tea there, are the project owner's words. Sizes, goods, the other tables and seats, and the writing on the boards are estimates; the packets show no real brands. `kiosks.js` says which way each front looks and where its tables and guests are; nothing grows there. `guests.js` moves the students who order and drink.
- **Bio Waste Manager:** not in OpenStreetMap. The project owner says it stands in the empty northern tip, beyond the Cricket Nets. Drawn as a 10 x 6 m building; its exact spot, size and height are not measured. No collection point is given for it.
- **Amphitheatre:** the outline replaces OpenStreetMap's. The project owner drew on a picture of the 3D map where the seats begin and end and where the stage is, and later asked for the seats to face the stage. So the seats lie between the same two directions as in the drawing, but every row curves around the middle of the stage. The outline clears every mapped footpath. The look follows a drawing chosen by the owner: four broad curved concrete terraces with stairs between the blocks. Sizes and heights (terraces 2.5 m deep and 0.85 m high each, the first 26 m from the middle of the stage) are estimates.
- **Amphitheatre stage:** follows the owner's photograph: a round stone platform, a curved wall with plants behind it, low walls at both ends, and rings of grass and paving in front. The platform is drawn 16 m across and 0.9 m high, and the wall 3.4 m high; these sizes are estimates.
- **IIITD Sign:** not in OpenStreetMap. The project owner marked the place on a picture of the 3D map: the lawn between the football ground, the road from Gate 1 and the Girls Hostel. Drawn in the middle of that lawn. The look follows the owner's photograph: tall letters on a round planter with red stone steps. The letters face away from the courtyard of the Girls Hostel, which is what the photograph seems to show behind them. Sizes (planter 17 m across, letters 5.6 m high) are guesses, a little large so that the sign can be read on the map.
- **Volleyball Courts:** not in OpenStreetMap. Drawn in the gap OpenStreetMap leaves in the football ground, where satellite pictures show sand. The project owner says there are two courts side by side; they are drawn as sand courts of the usual 16 x 8 m, because two of 18 x 9 m do not fit there. Both run along the ground, as the owner asked.
- **Parking areas:** OpenStreetMap has one point for each. The project owner says they are paved. The main one fills the block between its four roads; the Hostel Parking is bays beside the road at its point. The Lecture Hall Parking lies between its road and the wall, on the side away from the building, shaded by a row of trees, as the owner says. Outlines, bays and planters are estimates (`parking.js`).
- **Edge of the land:** OpenStreetMap's wall line cuts through or runs along the edge of a few roads inside the campus, by up to 5.5 m beside the Lecture Hall Parking. Both maps draw the land and the wall up to 8.7 m wider there, so that every campus road lies on it. Beside the Lecture Hall Parking both are drawn further out again, because the parking has no room inside the mapped wall. In the 3D map the roads through the gates end at the wall.
- **Road and path widths:** only one road has a mapped width. The others are drawn 5 m wide, and footpaths 2.2 m.
- **Walls and stairs at the hostels** (`banks.js`, `banks3d.js`): asked for by the project owner, who marked the places. Walls of rocks in cement hold up the ground between the Girls and the Old Boys Hostel, in front of the badminton court, and in the court of the Girls Hostel. One U-shaped staircase leads from the road and from the guard's landing of the Girls Hostel to the back door of Nescafe (Hostels), another one to the Old Boys Hostel. Their paths (`"stairs": true` in `places.json`) are laid by hand; `join-doors.mjs` leaves them alone. Exact spots and sizes are estimates.
- **Girls Hostel, door to the road:** named by the project owner; that it is in the middle of the short end wall beside the bronze plates, and at the level of the road, is an estimate.
- **Plants on the rocky ground beside the Old Boys Hostel:** asked for by the project owner; where each one stands is made up.
- **Stairs by the Library:** where the path to the Library and the one around the amphitheatre part, `levels.js` makes a level landing with an even flight of stairs on both sides. Their sizes are estimates.
- **Paths to the entrances:** asked for by the project owner. OpenStreetMap does not have them. `join-doors.mjs` works out the way from every marked entrance to the next road or path, clear of walls and courts, and writes it into `places.json` with "door". Real paths may run differently. Where one climbs a bank, the ground gets an even slope with steps (`ramps` in `levels.js`). After an entrance has changed, run `node scripts/campus/join-doors.mjs` and then `build-campus.mjs`. Buildings without a marked entrance have none: Library, Service Block, Bio Waste Manager, both faculty residences, Nescafe (Library) and Tapri. Nescafe (Hostels) has only its back door marked.
- **Rooms inside the buildings** (`rooms.js`, `plans.js`, `furniture.js`): the project owner gave the list of rooms and their use. There are no floor plans, so where a room lies on its floor, its size and its furniture are estimates, and so is the floor where the list names two. The view says so. Plain areas have no details yet. In the Sports Block the order of the rooms is the owner's too: on the 1st floor gym, walkway, snooker and pool tables, yoga, table tennis, walkway, gym on one half. The other half is a hall without floors of its own (`void`), which stands on a lower level under the ground floor (floor `-1`, written "lower level"): badminton courts, pool, walkway, two squash courts. The bridge from the football-side door over the hall, the sizes and the number of courts and tables are estimates. The building's 3 floors in the list do not count the lower level. Married Scholars' Housing (22 apartments) is on the list but not on the map, because its place is not known. The list gives the Lecture Hall Complex 4 floors, the map 6.
- **Look of the gates** (`gates3d.js`): the project owner asked for gates instead of open walls. Pillars, iron leaves and the raised barrier are estimates; no photograph was at hand.
- **Round bends and corners of roads:** asked for by the project owner. OpenStreetMap draws bends with a few straight pieces. `places.js` rounds them (at most 8 m from a corner on roads, 3 m on footpaths), and `corners.js` fills the inner corners where ways meet. Ways run as mapped otherwise. `mouths.js` joins the roads outside to the gates.
- **Gates:** North Gate, Gate 1, East Gate and Faculty Gate are OpenStreetMap's own points. New Gate and Gate 5 were on the map until January 2027.

## Decoration, not surveyed

These are in `frontend/src/campus/landscape.js`. They show no real position and must not be used as data.

- **Staff of the Facility Management Services** (`staff.js`): asked for by the project owner, who described their work. Sweepers stop to sweep up leaves and have a collection tricycle beside them; a small sweeping machine drives on the roads; gardeners water, prune, plant or mow. Their number, places and uniform are made up.
- **Guards** (`staff.js`): asked for by the project owner: two at North Gate and Gate 1, one at the other gates, and up to three on patrol. Numbers, places and uniform are made up, and show nothing about real security.
- **Trees, hedges and flower beds:** the project owner says the greenery is kept trimmed like the hedges on road dividers, with flower beds. Placed by a fixed rule in gardens, beside roads and along building walls. They keep clear of mapped roads, paths, buildings, entrances and the stage.
- **Where trees stand:** the project owner says the R&D Park and the Academic Park are open lawns with trees along their boundary, that the hostels have few trees, of one kind and in rows at the entrances, and that nothing grows between the Sports Block and the football ground. Spacing and exact spots are guesses.
- **Rocks and plants beside the Girls Hostel:** the project owner says the ground between the hostel and the Student Centre is a mix of rocky terrain and plantation. The bare patches are guesses (`rockyPatches` in `yards.js`).
- **Stairs of the Girls Hostel:** the project owner marked the wall that faces the road by the football ground: an entry up a flight of stairs, where a guard sits. The number of steps, the landing and the desk are guesses (`hostelEntry` in `yards.js`, drawn by `extras3d.js`).
- **Bronze plates of the batches:** from a photograph and the words of the project owner: a green rack near the Girls Hostel with an oval plate for every B.Tech. batch. The photograph shows 2008 to 2022. Later plates appear by themselves: `lastBatch` in `extras3d.js` adds one every July for the batch that came four years before. This rule is worked out from the photograph, so check it once a new plate is up. The exact spot is a guess.
- **Court and pitch lines, mown stripes:** the usual markings, fitted into the mapped grounds.
- **Surfaced ground around the courts:** the project owner says the whole plot of the tennis, basketball and volleyball courts is surfaced, not only where one plays. Its edges follow the roads and the next ground. OpenStreetMap has the courts alone.
- **Long jump, shot put and benches beside the cricket nets:** asked for by the project owner. Exact spots are made up; sizes are the usual ones, with a shorter runway and landing area to fit the ground (`pits`, `pads` and `fieldSeats` in `landscape.js`).
- **Clay in the cricket nets:** two strips of 3.2 m; colour and width are guesses.
- **Goals, baskets, nets and the two cricket nets:** usual sizes, placed on those markings. The project owner chose the corner of the plot for the cricket nets and the side their open end faces; the exact spot is fitted there, clear of the roads.
- **Court lights:** four floodlights at the corners of the football ground, one light to all sides between the tennis courts, and six around each of the volleyball and basketball grounds. Asked for by the project owner; heights, numbers and exact spots are guesses. In the dark look the light on the ground is worked out from each lamp (`lightAt` in `equipment3d.js`): brightest where it points, weaker with the distance, and added up where two beams meet, so darker places stay between and at the edges.
- **Park equipment:** swings, slides, seesaws, a roundabout, benches, a shelter and a walk, in Faculty Park and on the open lawn beside it. Asked for by the project owner; nothing was surveyed.
- **Benches in the parks:** asked for by the project owner; placed by a fixed rule along the edge of every park.
- **People and vehicles (3D only):** asked for by the project owner. Students, cars, autos, motorbikes and cycles move along the mapped roads and paths by chance (`traffic.js`, drawn by `Movers.jsx`, models in `vehicles3d.js`), and others stand in the parking bays. People walk with bending knees and swinging arms (`gait.js`), and their steps follow how far they really go. They show no real traffic and not how full a parking is. Like the animals they keep still where the device asks for less movement, and those that move are left out while somebody chooses a place.
  Vehicles speed up, slow down before bends, keep their distance, lean, give way to what crosses in front of them, leave out turns that are too sharp, and drive round whoever works or walks on the road (`drive` in `traffic.js`). People turn, pause, look around and make room (`walk`, `walkWith`). Players on the courts and the staff speed up and turn in the same soft way (`run` in `players.js`, `turnTo` in `gait.js`).
- **The two cabs to the metro (3D only):** asked for by the project owner: two 7-seaters go from the IIITD Sign to Govind Puri and back, out and in through Gate 1. Their look, where exactly they wait, and their times are guesses; they are not a timetable. That they serve Govind Puri is a guess, as the road from Gate 1 leads there. They carry a small label when one looks from close by.
- **Trains (3D only):** asked for by the project owner. The tracks are real (see "Railway and metro"); the trains, their times, the pillars, the wires and the look of the station are guesses (`trains.js`, `railways3d.js`). In the game they are heard softly nearby (`engines.js`).
- **Delivery riders and couriers (3D only):** asked for by the project owner; they move like the other traffic. Their colours belong to no real company.
- **Monkeys and birds (3D only):** asked for by the project owner. What they do and where is by chance, different on every visit (`wildlife.js`, drawn by `Animals.jsx`). Monkeys gallop between trees, jump over hedges, climb the trunk and sit in the side of the crown with leaves of that tree around them (`seatsIn` in `landscape3d.js` finds the places), and shake it. Small groups of pigeons, mynas, parakeets, crows and sparrows peck on open ground beside the roads or sit on the crowns, and fly off when a tree shakes or the player comes close; parakeets cross the sky. A tap makes a monkey climb or shake, and birds fly. Whatever stands on the ground takes its height from `surfaceAt` (`surface.js`), which knows that roads and courts lie above the ground. They are drawn larger than life. They keep still where the device asks for less movement, and are left out while somebody chooses a place for a report.
- **Solar panels:** the project owner says every building has them. Photographs show them on two roofs only, so their number and rows are guesses. Stalls have none.
- **Colours and lamps:** richer than the real materials, chosen to tell buildings, grounds and roads apart. Orange trees, street lamps and the lines behind the campus have no meaning.
- **Concrete colour and slab joints of roads and footpaths:** asked for by the project owner; the joints show no real ones.
- **Lawn and paving, roof edges, lit windows in the dark theme.**
- **Campus wall:** it follows OpenStreetMap's line, with openings at the gates and where a road goes through. Its height (1.7 m) and posts are guesses.

## How the 3D map is made

The 3D and 2D maps use the same file, `frontend/src/campus/campus.geo.json`. The 3D buildings stand on those outlines; every corner was checked and matches to within a millimetre. Their details are in `frontend/src/campus/buildings3d.js`. Without 3D support, or if 3D stops working, the flat map is shown.

What keeps it smooth:

- **The still campus is drawn once.** When the camera rests, `Painter.jsx` keeps a picture of everything that stands still and draws only what moves over it. Whatever changes the still part must call `isChanged()` (`stillness.js`), or the change is not seen.
- **One clock** for all that moves (`beat.js`). It slows down by itself where a device cannot keep up.
- **Simpler shapes from far away** (`detail.js`, `coarse.js`), and flat ground in big pieces (`terrain3d.js`).
- **The chosen place glows** (`Glow.jsx`): a bright line with a soft edge, green by day and white in the dark look (`--map-ring`), as the project owner chose. The place keeps its own colours.
- **Names** are moved with `transform` and `opacity` only. Values for the style sheet (`--name`) that change with every picture made turning the map slower and slower.

## Correcting something

Edit `frontend/scripts/campus/places.json`, then in `frontend` run `node scripts/campus/build-campus.mjs`. Add `--fetch` to take a fresh copy of OpenStreetMap first. The ids in the table must not change once items use them.

## Sources

- OpenStreetMap contributors, Open Database Licence. The credit on the map must stay.
- IIITD growth study, August 2023, page 6 (site plan).
- IIITD press release on the Phase II inauguration, August 2018 (floors).
- IIITD architect notice for Phase III, May 2025 (captioned photographs, land area).
- IIITD self-study report, 2014 (Student Centre floors, as quoted in a web search; the report itself was not opened).
- https://iiitd.ac.in/gallery/ and building photographs in IIITD documents (looked at for building details; no picture is used in the map).
- https://odyssey.iiitd.edu.in/map (gate names, three floor counts). No artwork or models were taken from it.

## How the app uses the map

- **Shared places.** An item keeps its location as written. `backend/places.py` and `frontend/src/utils/places.js` read which place it means, from the names, "also" names and `words` in `places.json`; unclear ones stay as written. `build-campus.mjs` writes the lists they use (`backend/campus_places.py`, `frontend/src/campus/place-names.json`). Both must read `backend/place_cases.json` the same way: run `pytest test_places.py` in `backend`, and `node scripts/campus/check-places.mjs` in `frontend`.
- **Choosing a place.** Report, edit, search and the QR scan page have a map button in the location box. The Telegram bot has buttons for the common places.
- **Map page.** `/campus-map`, linked from every menu and from Profile, counts open items at each place, with filters, and lists a place's items. `?place=library` opens a place and `?to=library` the way there.
- **Walking routes.** `frontend/src/campus/routes.js` takes the shortest way along the mapped roads and paths. A path that ends within 5 m of another is taken to meet it. Times assume 75 m a minute.
- **Staff.** "Kept at" on the map counts items where staff keep them, and Trends counts by place.
- **Browse.** The List and Map switch shows the same items, with the same search and filters, on the map (`CampusMap` with `part`).
- **Near you.** `frontend/src/campus/here.js` asks for the position only after a tap. It is used on the device and never sent to the server.
- **Small map.** `OnMap.jsx` shows a place in an item's details and opens the map there.
- **Alerts.** When an item can be collected, the email and Telegram message link to the way there (`way_to` in `backend/claims.py`). The address comes from `PUBLIC_FRONTEND_URL`.
- **Posters.** Admins print one for each building from Reports. Its code holds the address the site had when it was printed, so print again if the address changes.
- **Floor and exact spot.** In a report or an edit, the map also takes a floor and a spot. The floor is part of the written location ("Library, 2nd floor"); `floorOf` in `frontend/src/utils/floors.js` and `floor_of` in `backend/places.py` read it, both checked with `backend/floor_cases.json`. The spot is the `spot` column of an item ("latitude,longitude"). Both count when lost and found items are matched, and everybody who sees the location sees them.
- **Where did you go?** Students choose the places they visited; the map joins them along the paths and lists what was found there, or within 30 m of the way.
- **Places in a lost report.** The same choice is part of the report form (up to 8 places besides its own, column `visited`). New finds at any of them count as near, and the student hears about one of the same category there even if it is a weak match. Only the owner and staff see these places.
- **Alerts without a report.** "Tell me when a wallet is found", "anything from the Library" (table `watches`, 5 for each person). It looks only at the public category, description and place, tells once per item, and never the finder.
- **The walk in 3D.** "Play the walk in 3D" beside a way: a figure follows the line at street level, with the next turn and the distance left (`walk.js`, `WalkPanel.jsx`; the turns come from `turnsOn` in `routes.js`). It starts at the chosen place, or at `?from=` in the link.
- **The way of an item.** Where it was lost and found and where it waits (`journey.js`), only for its owner once the claim is approved. The line is the walking route between the places, not where the item really went.
- **Desks.** Marks every collection point. Admins set the opening hours on the map (table `desk_hours`); until then none are shown.
- **On the way.** From "My location" the distance, the next turn and the arrival follow the person. The position stays on the device.
- **Hotspots.** For guards and admins (`/campus-map?show=hotspots`): reports of each place in a week, a month or 6 months, with the items whose photos are already erased. Lost reports that were deleted after closing are not counted.
- **Look inside.** A building's floors in its true outline, with its rooms, their furniture and the items that name each floor, in 3D (`InsideView.jsx`) and 2D (`InsidePlan.jsx`). Rooms can be searched on the map. Which rooms there are comes from the project owner's list (`rooms.js`); see "Estimated" for the rest.
- **Evening.** Between sunset and sunrise, by the clock of the person's own device and with the sun times of the campus, the 3D map shows its dark look in the light theme too. Worked out on the device, without a service.
- **Play and pause.** A button on the 3D map stops or starts people, vehicles and animals (`moving.js`). Devices that ask for reduced motion start with a still map. The choice is kept in the browser (`campus-moves`).
- **Without signing in.** `/campus-map` shows places and ways only, and asks the server for nothing.

Rules: every request to the server needs a sign-in; counts are numbers only; students never see unblurred found-item photos, who reported an item, or where staff keep it, except the collection point of their own approved claim. The geometry file holds no item data.

## The explore game

"Explore game" on the map, or `/campus-map?play`. It needs the 3D map. One walks or rides (cycle, motorbike, auto, car) about the campus and finds its places. That is all one has to do. Errands are optional ("Start an errand"), can be ended at any time, and the next one never starts by itself: a lost thing goes to the nearest collection point, a parcel from a gate to a building.

- **All made up:** no errand is a real report. Played without signing in, the game sends nothing. The places found and the number of errands are kept in the browser only (`campus-explored`).
- **Three views** (the camera button, or V): from above, from behind the player, and through their eyes with the handlebar or dashboard in front. The last two have a perspective camera of their own (`streetCamera.js`, `Street.jsx` with the sky) and show about 100 m, which fades into the air, so that devices keep up. Vehicles are driven with a wheel there and can go back. Through the eyes each ride has a front of its own (`cockpits3d.js`, moved by `Cockpit.jsx`): the cycle a bar with bell and basket, the motorbike dials, mirrors and tank, the auto a scooter bar, fare meter and marigolds, the car a wheel and dashboard, with hands that hold on and a needle for the speed. On foot A and D step to the side there and S walks back. The choice is kept in the browser (`campus-look`).
- **Controls.** A joystick stays at the bottom left, and dragging anywhere else turns the camera, in all three views. Laptops are asked once whether to play with it or with the keyboard (W A S D move, arrow keys look around); a button changes it, and the browser keeps it (`campus-hands`). C or a double-click looks ahead again. On touch screens it is always the joystick.
- **Sideways on phones.** The card folds to one line and the buttons go to the edges. The full-screen button also turns the picture where the browser allows it; iPhones do not, so there it asks to turn the phone.
- **Horn.** Vehicles can honk (H), cycles ring. Players within 45 m hear it, quieter when further away and from the right side.
- **Others on the map.** Who is signed in sees the figures of everybody else who plays at that moment, on one shared map without rooms, up to 60 at once. The card says only how many there are. Who somebody is, one finds out by going there: the server tells a name only within 20 m. An emoji can be sent to all. Typed messages (80 characters) reach only players whose figures stand within 10 m, which the server decides; they show above the head for a few seconds and are kept nowhere. Anybody can be muted, which lasts until the server restarts.
- **What others get to know:** "Player 12", or the first name for who allows it (off until chosen, kept in the browser as `campus-live-name`); where the game figure is, never where the person is. No email, role or roll number. The connection (`/ws/map`) asks for the sign-in as its first message and sends nothing before it. Nothing is saved or logged.
- **Without a connection** one plays alone as before, and it is tried again quietly. `live_map.py` holds the players in the memory of one server process: with several processes each would have its own map.
- **Files:** the connection in `live.js`, the other figures in `Others.jsx`, number and names in `LivePlayers.jsx`, emojis, messages and muting in `Talk.jsx`; rules, collisions and the way-finder in `explore.js`; the player and the arrow in `Explorer.jsx`; what lies on the map in `ExplorePanel.jsx`; the hole in buildings that hide the player in `seeThrough.js`.
- **The arrow** looks for a way over open ground on a 2 m grid, with roads preferred. It is for the game only and not the walking route of the map.
- **Kept light:** only what lies near the player is given to the graphics chip (`near.js`: copies of plants, and the triangles of the ground), routes are worked out in small pieces (`think` in `explore.js`), and the picture gets a little less sharp by itself where a device cannot keep up (`Pace` in `CampusMap3D.jsx`).
- **Music and sounds** (`sound.js`): `mood` in `explore.js` says which track fits: `menu` until the first step, `explore` without an errand and on the way to a lost thing, `search` close to it, `roam` on the way to a known place, `home` after an errand. Nothing is loaded before the first press; it pauses while the page is hidden. How loud music and sounds are is kept in the browser (`campus-sound`). The tracks are CC0 (`music/LICENCES.md`), and the sounds are made in code. The game has no countdown, so there is no ticking.
- Traffic waits for the player. In the game everybody moves, also with reduced motion, because one has chosen to play.
- **Collisions:** nobody goes through walls, trunks, posts, rocks, parked or moving vehicles, or people (`meetCrowd` in `explore.js`, `awayFromMover` in `traffic.js`). Vehicles have a front and a back of their own. A vehicle that is hit stops for a moment.
- **The bag:** the player carries a bag. What is picked up goes into it and looks out of it, and is handed over from it (`me.act` in `explore.js`, the movements in `gait.js`).
