from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class City:
    name: str
    kalshi_prefix: str
    nws_office: str
    nws_grid_x: int
    nws_grid_y: int
    lat: float
    lon: float
    ghcn_station_id: str
    iem_station_id: str
    kalshi_high_series: str = ""
    kalshi_low_series: str = ""


CITIES: List[City] = [
    City("New York",       "NY",   "OKX", 33,  37,  40.7128, -74.0060, "USW00094728", "KJFK",  "KXHIGHNY",    "KXLOWTNYC"),
    City("Los Angeles",    "LA",   "LOX", 150, 49,  34.0522, -118.2437,"USW00023174", "KLAX",  "KXHIGHLAX",   "KXLOWTLAX"),
    City("Chicago",        "CHI",  "LOT", 75,  73,  41.8781, -87.6298, "USW00094846", "KORD",  "KXHIGHCHI",   "KXLOWTCHI"),
    City("Houston",        "HOU",  "HGX", 67,  98,  29.7604, -95.3698, "USW00012918", "KHOU",  "KXHIGHTHOU",  "KXLOWTHOU"),
    City("Phoenix",        "PHX",  "PSR", 158, 56,  33.4484, -112.0740,"USW00023183", "KPHX",  "KXHIGHTPHX",  "KXLOWTPHX"),
    City("Philadelphia",   "PHL",  "PHI", 49,  72,  39.9526, -75.1652, "USW00013739", "KPHL",  "KXHIGHPHIL",  "KXLOWTPHIL"),
    City("San Antonio",    "SAT",  "EWX", 152, 90,  29.4241, -98.4936, "USW00012921", "KSAT",  "KXHIGHTSATX", "KXLOWTSATX"),
    City("Dallas",         "DAL",  "FWD", 99,  104, 32.7767, -96.7970, "USW00013960", "KDAL",  "KXHIGHTDAL",  "KXLOWTDAL"),
    City("San Diego",      "SAN",  "SGX", 54,  14,  32.7157, -117.1611,"USW00023188", "KSAN",  "",            ""),
    City("San Jose",       "SJC",  "MTR", 98,  83,  37.3382, -121.8863,"USW00023293", "KSJC",  "",            ""),
    City("Austin",         "AUS",  "EWX", 156, 92,  30.2672, -97.7431, "USW00013958", "KAUS",  "KXHIGHAUS",   "KXLOWTAUS"),
    City("Jacksonville",   "JAX",  "JAX", 70,  56,  30.3322, -81.6557, "USW00013889", "KJAX",  "",            ""),
    City("Fort Worth",     "FTW",  "FWD", 97,  107, 32.7555, -97.3308, "USW00013961", "KFTW",  "",            ""),
    City("Columbus",       "CMH",  "ILN", 83,  71,  39.9612, -82.9988, "USW00014821", "KCMH",  "",            ""),
    City("Charlotte",      "CLT",  "GSP", 71,  55,  35.2271, -80.8431, "USW00013881", "KCLT",  "",            ""),
    City("Indianapolis",   "IND",  "IND", 71,  66,  39.7684, -86.1581, "USW00093819", "KIND",  "",            ""),
    City("San Francisco",  "SFO",  "MTR", 85,  84,  37.7749, -122.4194,"USW00023272", "KSFO",  "KXHIGHTSFO",  "KXLOWTSFO"),
    City("Seattle",        "SEA",  "SEW", 124, 69,  47.6062, -122.3321,"USW00024233", "KSEA",  "KXHIGHTSEA",  "KXLOWTSEA"),
    City("Denver",         "DEN",  "BOU", 57,  61,  39.7392, -104.9903,"USW00023062", "KDEN",  "KXHIGHDEN",   "KXLOWTDEN"),
    City("Nashville",      "BNA",  "OHX", 67,  78,  36.1627, -86.7816, "USW00013897", "KBNA",  "",            ""),
    City("Oklahoma City",  "OKC",  "OUN", 116, 85,  35.4676, -97.5164, "USW00013967", "KOKC",  "KXHIGHTOKC",  "KXLOWTOKC"),
    City("El Paso",        "ELP",  "EPZ", 91,  82,  31.7619, -106.4850,"USW00023044", "KELP",  "",            ""),
    City("Las Vegas",      "LAS",  "VEF", 123, 98,  36.1699, -115.1398,"USW00023169", "KLAS",  "KXHIGHTLV",   "KXLOWTLV"),
    City("Louisville",     "SDF",  "LMK", 70,  68,  38.2527, -85.7585, "USW00093821", "KSDF",  "",            ""),
    City("Memphis",        "MEM",  "MEG", 83,  95,  35.1495, -90.0490, "USW00013893", "KMEM",  "",            ""),
]

_CITY_MAP = {c.name: c for c in CITIES}


def get_city(name: str) -> City:
    """Raises KeyError if city name not found."""
    return _CITY_MAP[name]
