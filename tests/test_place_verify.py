import pytest

from backend.agent import (
    _are_same_place_for_merge,
    build_place_verifications,
    is_place_verified_by_amap,
)


@pytest.mark.parametrize(
    ("verified_names", "candidate", "city_hint", "expected"),
    [
        ({"杭州动物园"}, "杭州动物园二期亲子馆", "杭州", False),
        ({"杭州动物园"}, "杭州动物园北门亲子乐园", "杭州", False),
        ({"杭州动物园北门"}, "杭州动物园", "杭州", True),
        ({"浙江自然博物院杭州馆"}, "浙江自然博物院", "杭州", True),
        ({"北京故宫博物院文创店"}, "北京故宫博物院", "北京", False),
        ({"杭州动物园"}, "杭州星河亲子乐园", "杭州", False),
        ({"北京西山国家森林公园"}, "西山森林公园", "北京", True),
        ({"平江路历史街区"}, "平江路", "苏州", True),
    ],
)
def test_is_place_verified_by_amap_prefix_rules(
    verified_names: set[str],
    candidate: str,
    city_hint: str,
    expected: bool,
) -> None:
    assert (
        is_place_verified_by_amap(candidate, verified_names, city_hint=city_hint)
        is expected
    )


def test_lujiazui_binjiang_park_merge_behavior_preserved() -> None:
    # 既有行为：单调 is_place_verified_by_amap 不剥离片区前缀“陆家嘴”且不做后缀匹配，原本即返回 False；
    # 行程中全称与简称并存时依靠 _are_same_place_for_merge 归并并保留已核实状态。
    assert (
        is_place_verified_by_amap("滨江公园", {"陆家嘴滨江公园"}, city_hint="上海")
        is False
    )
    assert (
        _are_same_place_for_merge("陆家嘴滨江公园", "滨江公园", set(), city_hint="上海")
        is True
    )
    verifications = build_place_verifications(
        answer_markdown=(
            "### 上午 9:30–11:30 ｜ 陆家嘴滨江公园\n"
            "- **14:00 - 16:00｜滨江公园**：江边散步\n"
        ),
        verified_amap_names={"陆家嘴滨江公园"},
        city_hint="上海",
    )
    assert verifications == [{"name": "陆家嘴滨江公园", "verified": True}]


def test_action_verb_before_place_name_is_stripped() -> None:
    verifications = build_place_verifications(
        answer_markdown="- 14:00 移步浙江省科技馆，体验互动展项",
        verified_amap_names={"浙江省科技馆"},
        city_hint="杭州",
    )
    assert verifications == [{"name": "浙江省科技馆", "verified": True}]
