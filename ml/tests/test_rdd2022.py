import zipfile

import numpy as np
import pytest
from rdd2022_convert import (
    build_coco,
    choose_validation,
    group_images,
    parse_annotation,
    similar_pairs,
    summarise,
    to_coco_box,
)
from rdd2022_download import extract

XML = """<annotation><size><width>720</width><height>720</height></size>
<object><name>D40</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>70</ymax></bndbox></object>
<object><name>D00</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>
</annotation>"""


def test_only_potholes_become_boxes_and_negatives_are_kept(tmp_path):
    path = tmp_path / "India_000001.xml"
    path.write_text(XML)
    empty = {"width": 720, "height": 720, "objects": [("D00", [1, 1, 5, 5])]}
    coco = build_coco({"India_000001": parse_annotation(path), "India_000002": empty})
    assert [a["bbox"] for a in coco["annotations"]] == [[10, 20, 100, 50]]
    assert summarise(coco) == {
        "images": 2, "images_with_potholes": 1, "images_without_potholes": 1, "potholes": 1,
    }


def test_boxes_are_clipped_and_empty_boxes_dropped():
    assert to_coco_box([-5, 700, 50, 800], 720, 720) == [0, 700, 50, 20]
    assert to_coco_box([30, 30, 30, 60], 720, 720) is None


def test_similar_images_are_linked_through_chains():
    vectors = np.array([[1, 0], [0.99, 0.141], [0, 1]], dtype=np.float32)
    assert similar_pairs(vectors, 0.96) == [(0, 1)]
    assert group_images(5, [(0, 3), (3, 4)]) == [[0, 3, 4], [1], [2]]


def test_split_never_divides_a_group_and_is_repeatable():
    groups = [[i, i + 1, i + 2] for i in range(0, 300, 3)]
    val = choose_validation(groups, val_fraction=0.2, seed=1)
    assert len(val) == 60
    assert val == choose_validation(groups, val_fraction=0.2, seed=1)
    assert all(len(val & set(g)) in (0, 3) for g in groups)


def test_extract_refuses_paths_outside_the_target(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("../escaped.txt", "no")
    with pytest.raises(RuntimeError, match="Unsafe path"):
        extract(archive, tmp_path / "out")
    assert not (tmp_path / "escaped.txt").exists()
