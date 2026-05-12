from src.weather.city_registry import CITIES, City, get_city

def test_cities_count():
    assert len(CITIES) == 25

def test_city_fields():
    nyc = get_city("New York")
    assert nyc.nws_office == "OKX"
    assert nyc.nws_grid_x == 33
    assert nyc.nws_grid_y == 37
    assert nyc.lat == 40.7128
    assert nyc.lon == -74.0060
    assert nyc.ghcn_station_id == "USW00094728"
    assert nyc.kalshi_prefix != ""

def test_get_city_not_found():
    import pytest
    with pytest.raises(KeyError):
        get_city("Atlantis")

def test_all_cities_have_required_fields():
    for city in CITIES:
        assert city.name
        assert city.nws_office
        assert city.nws_grid_x > 0
        assert city.nws_grid_y > 0
        assert city.ghcn_station_id
        assert city.kalshi_prefix
