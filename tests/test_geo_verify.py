import pytest

from backend.agent import COARSE_GEO_LEVELS, TripAgent


def test_maps_geo_city_level_is_not_verified() -> None:
    mcp_result = {
        "is_error": False,
        "data": {
            "results": [
                {
                    "city": "杭州市",
                    "level": "市",
                    "location": "120.15,30.28",
                }
            ]
        },
    }
    verified_names, _, _, _ = TripAgent._extract_verified_places_from_tool(
        "maps_geo",
        {"address": "杭州星河亲子乐园"},
        mcp_result,
    )
    assert verified_names == set()


@pytest.mark.parametrize("level", sorted(COARSE_GEO_LEVELS))
def test_maps_geo_all_coarse_levels_ignored(level: str) -> None:
    mcp_result = {
        "is_error": False,
        "data": {
            "results": [
                {
                    "level": level,
                    "location": "120.15,30.28",
                    "building": "某建筑",
                    "neighborhood": "某社区",
                }
            ]
        },
    }
    verified_names, _, _, _ = TripAgent._extract_verified_places_from_tool(
        "maps_geo",
        {"address": "虚构景点名称"},
        mcp_result,
    )
    assert verified_names == set()


def test_maps_geo_poi_level_is_verified() -> None:
    mcp_result = {
        "is_error": False,
        "data": {
            "results": [
                {
                    "city": "杭州市",
                    "level": "兴趣点",
                    "location": "120.135458,30.213353",
                }
            ]
        },
    }
    verified_names, _, _, _ = TripAgent._extract_verified_places_from_tool(
        "maps_geo",
        {"address": "杭州动物园"},
        mcp_result,
    )
    assert "杭州动物园" in verified_names


def test_maps_geo_missing_level_only_keeps_building_and_neighborhood() -> None:
    mcp_result = {
        "is_error": False,
        "data": {
            "results": [
                {
                    "location": "120.16,30.27",
                    "building": "西湖文化广场",
                    "neighborhood": "某社区",
                }
            ]
        },
    }
    verified_names, _, _, _ = TripAgent._extract_verified_places_from_tool(
        "maps_geo",
        {"address": "杭州某地址"},
        mcp_result,
    )
    assert "杭州某地址" not in verified_names
    assert verified_names == {"西湖文化广场", "某社区"}
