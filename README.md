# Cincinnati house-number gradient

Pan/zoom map coloring each address by its house number, re-scaled to the current view. Live: https://bleonardi.github.io/cincy-address-gradient/

Sources: CAGIS / Hamilton County ECC CAD `Addresses_Points` (Hamilton); Kentucky 911 Site Structure Address Points (Kenton, Campbell, Boone).

Run: `python scripts/01_fetch_addresses.py`, then `python scripts/02_build_map_data.py` (numpy, in `.venv`).

Limits: units at one address are collapsed; street orientation is a PCA heuristic; the fit score is a linear fit in 500 m cells, so mixed municipal numbering systems within a cell lower it.

Phantom grid (`scripts/03_build_phantom_grid.py`): straight lines fitted to each city's existing numbered streets near the core and extrapolated. It is a what-if, not a prediction of house numbers.

House-number grid (`scripts/04_build_address_grid.py`): contours every 100 of a robust local fit to house numbers, per municipality, plus a pooled version that bridges the river. Lines are least reliable where numbering systems meet.

Renamed roads (`scripts/05_rename_roads.py`): OpenStreetMap roads that run along the house-number contour are labelled with that street number. Road data © OpenStreetMap contributors (ODbL).

Rule violators: addresses more than ~3 blocks off same-direction neighbours on other streets, where a street has fewer than 10 of them. Left out of the house-number grids and ringed on the map. West-side numbers are treated as negative so grids run smoothly through the dividing street.
