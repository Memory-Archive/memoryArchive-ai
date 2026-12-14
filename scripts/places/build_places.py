"""Builds app/data/places.csv and app/data/places.json (DAW-98, v2).

Run from the repo root:  python scripts/places/build_places.py

v2: ~360 real places, mostly Cairo/Giza and Alexandria, heavy on restaurants,
cafes, desserts, parks, malls and entertainment. A smaller set of well-known
places elsewhere in Egypt (beaches, Sinai, oases, Luxor/Aswan) stays in.

Columns match the `places` table: name, lat, lng, city, category, description.
Extra columns:
  id               stable id for the import (DAW-101 can keep or remap it)
  popularity       1-5, hand-assigned, used for the "no saved places yet" fallback
  coord_precision  "site"  = the place itself (landmarks, parks, beaches, museums)
                   "area"  = right street/district, not the exact door
                             (restaurants, cafes, desserts, malls) -> geocode before
                             showing a pin on the map
"""
import csv
import json
from pathlib import Path

from places_cairo_alex import ALEX, ALEX_EXTRA, CAIRO, CAIRO_EXTRA

REST_OF_EGYPT = [
    ('El Alamein War Museum', 30.836, 28.946, 'El Alamein', 'museum', 'Museum of the WWII North Africa campaign with tanks and weapons on display.', 3),
    ('Marina El Alamein Beach', 30.825, 28.98, 'North Coast - Marina', 'beach', 'Summer resort beach with white sand, turquoise water and lively nightlife.', 4),
    ('Sidi Abdel Rahman Beach', 30.964, 28.74, 'North Coast', 'beach', 'Wide bay of powder-white sand and very clear turquoise Mediterranean water.', 4),
    ('Ras El Hekma Beach', 31.216, 27.866, 'North Coast - Ras El Hekma', 'beach', 'Quiet headland beaches with crystal-clear water and white sand.', 3),
    ('Agiba Beach', 31.402, 27.02, 'Marsa Matrouh', 'beach', 'Small cove beach beneath cliffs with very clear turquoise water.', 4),
    ('Cleopatra Beach', 31.38, 27.12, 'Marsa Matrouh', 'beach', "Rocky beach with the natural pool known as Cleopatra's Bath.", 3),
    ('Blue Hole', 28.5719, 34.5373, 'Dahab', 'dive site', 'World-famous deep sinkhole on the reef for snorkelling and freediving.', 5),
    ('Lighthouse Reef', 28.5005, 34.5185, 'Dahab', 'dive site', 'Easy shore dive and snorkel spot along the Dahab promenade.', 3),
    ('Dahab Lagoon', 28.472, 34.492, 'Dahab', 'beach', 'Shallow sandy lagoon, a top spot for windsurfing and kitesurfing.', 4),
    ('Eel Garden', 28.513, 34.517, 'Dahab', 'beach', 'Relaxed beach and reef with garden eels in the sandy shallows.', 3),
    ('Ras Abu Galum', 28.617, 34.552, 'Dahab', 'nature', 'Protected Bedouin coastline reached on foot, camel or boat, with reefs and huts.', 4),
    ("Ralph's German Bakery", 28.496, 34.517, 'Dahab', 'cafe', 'Beloved Dahab bakery-cafe for coffee, pastries and breakfast by the sea.', 3),
    ('Ras Mohammed National Park', 27.733, 34.254, 'Sharm El Sheikh', 'nature', "Marine park at Sinai's tip with world-class reefs, mangroves and beaches.", 5),
    ('Naama Bay', 27.914, 34.33, 'Sharm El Sheikh', 'beach', 'Sheltered bay with a sandy beach, promenade, cafes and dive centres.', 4),
    ("Shark's Bay", 27.965, 34.417, 'Sharm El Sheikh', 'beach', 'Beach with a reef drop-off right from the shore for snorkelling.', 3),
    ('Sharm Old Market', 27.864, 34.293, 'Sharm El Sheikh', 'market', 'Old town souq with spices, lanterns, shisha cafes and seafood restaurants.', 3),
    ('Mount Sinai', 28.5394, 33.975, 'Saint Catherine', 'nature', 'Sacred mountain climbed at night for a famous sunrise over the Sinai peaks.', 5),
    ("Saint Catherine's Monastery", 28.5559, 33.976, 'Saint Catherine', 'religious site', '6th-century Orthodox monastery at the foot of Mount Sinai with a famous library.', 4),
    ('Coloured Canyon', 29.09, 34.44, 'Nuweiba', 'nature', 'Narrow canyon with red, yellow and purple sandstone walls for hiking.', 4),
    ('Nuweiba Beach', 29.033, 34.665, 'Nuweiba', 'beach', 'Quiet Gulf of Aqaba beach with Bedouin camps and views of Saudi mountains.', 3),
    ('Ras Shitan', 29.16, 34.7, 'Nuweiba', 'beach', 'Laid-back beach of bamboo huts and camps with good snorkelling reefs.', 3),
    ("Pharaoh's Island", 29.464, 34.855, 'Taba', 'historical site', "Small island in the Gulf of Aqaba topped by Salah El-Din's crusader-era citadel.", 3),
    ('Ras Sudr Beach', 29.59, 32.71, 'Ras Sudr', 'beach', 'Windy beach on the Gulf of Suez known for kitesurfing.', 3),
    ('Ain Sokhna Beach', 29.6, 32.34, 'Ain Sokhna', 'beach', 'Red Sea beach closest to Cairo, popular for weekend escapes.', 4),
    ('Hurghada Marina', 27.228, 33.846, 'Hurghada', 'landmark', 'Waterfront promenade with yachts, cafes and restaurants.', 3),
    ('Giftun Island', 27.2, 33.95, 'Hurghada', 'beach', 'Protected island with white beaches and coral reefs, reached by boat.', 4),
    ('Mahmya Beach', 27.195, 33.964, 'Hurghada', 'beach', 'Eco beach on Giftun Island with shallow turquoise water and shade huts.', 4),
    ('Abu Tig Marina', 27.404, 33.679, 'El Gouna', 'landmark', "El Gouna's Italian-style marina with restaurants and bars along the canals.", 3),
    ('Mangroovy Beach', 27.419, 33.672, 'El Gouna', 'beach', 'Kitesurfing beach with steady wind and a chilled beach bar.', 3),
    ('Soma Bay Beach', 26.851, 33.985, 'Soma Bay', 'beach', 'Peninsula beach with reefs, kitesurfing and golf resorts.', 3),
    ('Abu Dabbab Bay', 25.336, 34.737, 'Marsa Alam', 'beach', 'Sandy bay where you can snorkel with sea turtles and sometimes a dugong.', 4),
    ('Sharm El Luli', 24.616, 35.11, 'Marsa Alam - Wadi El Gemal', 'beach', 'Postcard lagoon of white sand and turquoise water inside a national park.', 4),
    ('Wadi El Gemal National Park', 24.68, 35.08, 'Marsa Alam', 'nature', 'Desert-and-sea protected area with gazelles, mangroves and Bedouin culture.', 3),
    ('Wadi El Rayan Waterfalls', 29.196, 30.406, 'Fayoum', 'nature', "Small desert waterfalls between two lakes, Egypt's only natural waterfall.", 4),
    ('Wadi Al-Hitan', 29.27, 30.044, 'Fayoum', 'nature', "UNESCO 'Valley of the Whales' with fossil skeletons of ancient whales in the desert.", 4),
    ('Tunis Village', 29.41, 30.57, 'Fayoum', 'landmark', 'Village of pottery workshops and mud-brick houses overlooking Lake Qarun.', 4),
    ('Magic Lake', 29.15, 30.375, 'Fayoum', 'nature', 'Desert lake surrounded by dunes whose colour changes through the day; sandboarding nearby.', 3),
    ('Shali Fortress', 29.203, 25.519, 'Siwa', 'oasis', 'Ruins of a mud-brick kershef fortress town in the heart of Siwa Oasis.', 4),
    ("Cleopatra's Spring", 29.198, 25.547, 'Siwa', 'oasis', 'Round natural spring pool among palm groves where visitors swim.', 4),
    ('Siwa Salt Lakes', 29.23, 25.43, 'Siwa', 'oasis', 'Turquoise salt pools where you float effortlessly, surrounded by white salt.', 5),
    ('Great Sand Sea Dunes', 29.15, 25.4, 'Siwa', 'nature', 'Massive desert dunes for 4x4 safaris, sandboarding and hot springs.', 4),
    ('Fatnas Island', 29.204, 25.485, 'Siwa', 'oasis', "Palm-fringed spot by a salt lake known for Siwa's best sunsets.", 3),
    ('Bahariya Oasis', 28.35, 28.863, 'Bahariya', 'oasis', 'Oasis of springs and palm gardens, the gateway to the Black and White Deserts.', 3),
    ('Black Desert', 28.25, 28.92, 'Bahariya', 'nature', 'Desert of volcanic hills dusted with black stones.', 3),
    ('White Desert National Park', 27.35, 28.16, 'Farafra', 'nature', 'Surreal chalk rock formations; famous for overnight camping under the stars.', 5),
    ('Karnak Temple', 25.7188, 32.6573, 'Luxor', 'historical site', "Vast temple complex with the Great Hypostyle Hall's forest of giant columns.", 5),
    ('Luxor Temple', 25.6995, 32.6391, 'Luxor', 'historical site', 'Riverside temple beautifully lit at night in the centre of Luxor.', 5),
    ('Valley of the Kings', 25.7402, 32.6014, 'Luxor - West Bank', 'historical site', "Royal burial valley with painted tombs, including Tutankhamun's.", 5),
    ('Temple of Hatshepsut', 25.738, 32.6065, 'Luxor - West Bank', 'historical site', 'Terraced mortuary temple of the female pharaoh at Deir el-Bahari.', 5),
    ('Luxor Museum', 25.7076, 32.644, 'Luxor', 'museum', 'Small, beautifully displayed museum of Theban statues and treasures.', 4),
    ('Avenue of Sphinxes', 25.709, 32.645, 'Luxor', 'landmark', 'Restored sphinx-lined processional road linking Karnak and Luxor temples.', 4),
    ('Philae Temple', 24.0254, 32.8844, 'Aswan', 'historical site', 'Island temple of Isis reached by boat, with a night sound-and-light show.', 5),
    ('Abu Simbel', 22.3372, 31.6258, 'Abu Simbel', 'historical site', "Ramses II's giant rock-cut temples, relocated to save them from Lake Nasser.", 5),
    ('Nubian Museum', 24.079, 32.888, 'Aswan', 'museum', 'Award-winning museum of Nubian history and culture.', 4),
    ('Gharb Soheil Nubian Village', 24.144, 32.87, 'Aswan', 'landmark', 'Colourful Nubian village on the Nile with painted houses and guesthouses.', 5),
    ('Aswan Souq', 24.09, 32.899, 'Aswan', 'market', 'Lively market street for spices, hibiscus, baskets and Nubian crafts.', 3),
    ('Old Cataract Terrace', 24.082, 32.888, 'Aswan', 'cafe', 'Historic hotel terrace famous for afternoon tea above the Nile cataract.', 4),
]

AREA_LEVEL = {"restaurant", "cafe", "dessert", "mall"}


def main():
    out = Path(__file__).resolve().parents[2] / "app" / "data"
    places = CAIRO + CAIRO_EXTRA + ALEX + ALEX_EXTRA + REST_OF_EGYPT
    rows = []
    for i, (name, lat, lng, city, cat, desc, pop) in enumerate(places, start=1):
        rows.append({
            "id": i, "name": name, "lat": lat, "lng": lng, "city": city,
            "category": cat, "description": desc, "popularity": pop,
            "coord_precision": "area" if cat in AREA_LEVEL else "site",
        })
    names = [r["name"] for r in rows]
    dupes = {n for n in names if names.count(n) > 1}
    assert not dupes, f"duplicate names: {dupes}"
    with open(out / "places.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "places.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(rows)} places")


if __name__ == "__main__":
    main()
