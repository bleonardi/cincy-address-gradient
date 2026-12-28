# Cincinnati house-number gradient

Pan/zoom map coloring each address by its house number, re-scaled to the current view. Live: https://bleonardi.github.io/cincy-address-gradient/

Sources: CAGIS / Hamilton County ECC CAD `Addresses_Points` (Hamilton); Kentucky 911 Site Structure Address Points (Kenton, Campbell, Boone).

Run: `python scripts/01_fetch_addresses.py`, then `python scripts/02_build_map_data.py` (numpy, in `.venv`).

Limits: units at one address are collapsed; street orientation is a PCA heuristic; the fit score is a linear fit in 500 m cells, so mixed municipal numbering systems within a cell lower it.

Street grid: `scripts/05_rename_roads.py` (which runs `04_build_address_grid.py`, a robust local fit to house numbers per municipality), then `scripts/06_bridge_river.py`.

Renamed roads (`scripts/05_rename_roads.py`): OpenStreetMap roads that run along the house-number contour are labelled with that street number or block. Road data © OpenStreetMap contributors (ODbL).

Rule violators: addresses more than ~3 blocks off same-direction neighbours on other streets, where a street has fewer than 10 of them. Left out of the grid and ringed on the map. West-side numbers are treated as negative so grids run smoothly through the dividing street.

River lines only join nearby north-south road ends on the two banks. They are drawn for continuity; the two sides' numbering need not agree (hover to see both).

Search and callouts (`docs/search.js`): address or street search (`?q=3330+erie` deep-links), and a hand-picked list of major streets highlighted where they run as a numbered street.

River cores (`?mode=core`): bold lines are the geometry of streets actually named that number; thin lines link each number around the river and are not streets. Build `scripts/07_core_contours.py` (loop shapes), then `scripts/09_core_roads.py`.

Cincinnati-wide (`?mode=city`, `scripts/08_city_lines.py`): a smooth fit of house number on north-south streets, Ohio side only, interpolated across Norwood, St. Bernard and Elmwood Place. Bold where a street, under whatever name, runs along the line; thin elsewhere. Streets far off the city-wide trend are left out of the fit.
