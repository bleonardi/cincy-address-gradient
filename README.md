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

River-core contour mode (`scripts/07_core_contours.py`, `?mode=core`): numbered-street iso-lines only, fitted to avenues that count away from the numbered streets (or the river). East/West blocks are left out.

The core contours are then turned into nested loops around the river (each loop is the one inside it plus a positive step, so they cannot cross). Bright stretches follow the address fit; faint ones are only the connecting loop.

City-wide numbered lines (`scripts/08_city_lines.py`, `?mode=city`): the river loops plus, beyond them, lines where the house numbers on streets running away from the river read N00. Hover a line or zoom in to see the real street names. Places that number on their own show out-of-sequence values.
