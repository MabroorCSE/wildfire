import csv, sys
from pyproj import Transformer
# Usage: python3 cadmium_to_kepler.py <output.csv> <kepler.csv> [EPSG code of the map]
# Default 32618 = UTM zone 18N (Ottawa/Gatineau maps). Madrid is zone 30N: 32630.
src, dst = sys.argv[1], sys.argv[2]
epsg = sys.argv[3] if len(sys.argv) > 3 else "32618"
# map metres -> lat/lon; always_xy keeps (x, y) -> (lon, lat)
to_latlon = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
with open(src, newline="") as f, open(dst, "w", newline="") as out:
    reader = csv.DictReader(f)
    w = csv.DictWriter(out, fieldnames=["lat", "lon"] + reader.fieldnames)
    w.writeheader()
    for row in reader:
        lon, lat = to_latlon.transform(float(row["x"]), float(row["y"]))
        row["lat"], row["lon"] = round(lat, 6), round(lon, 6)
        w.writerow(row)
