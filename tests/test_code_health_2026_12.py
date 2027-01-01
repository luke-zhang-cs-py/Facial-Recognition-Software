"""The December 2026 code-health pass: one regression test per finding.

Each of these failed on the code as it was at 3c9324d. No face images and
nothing from the network: every dataset, gallery and request is built here.

1.  analytics.iter_sample_paths read a folder's id with int(), not
    paths.folder_id(). A 20-digit folder id ended every analysis with
    "Python int too large to convert to SQLite INTEGER", and folders that
    training skips (" 5_", "+5_", "-1_", a non-ASCII digit) were analysed and
    embedded into somebody's SFace centroid.
2.  A 16-bit sample in dataset/ ended every analysis inside OpenCV: the
    detectors take 8-bit images only, and traits.to_bgr passed it through.
3.  json_safe recursed without end on a numpy longdouble, whose .item() is
    another longdouble; the fairness report's copy of the same helper wrote
    it into a file json.dump then refused.
4.  A page on another localhost port could drive the camera: the browser
    calls that same-site, and only cross-site was refused.
5.  tools/scale_benchmark.py loaded the gallery with allow_pickle=True, from
    a file in the shared temporary directory.
6.  The README said the age estimate carries a +/-6-year band right ~40% of
    the time; the code shows +/-2, right 10% of the time.
"""
import json
import os
import re
from collections import Counter

import cv2
import numpy as np
import pytest

from analysis import analytics, calibration
from analysis import fairness_benchmark as fb
from core import corpus_paths, db, paths
from pipeline import traits, train_model
from tools import scale_benchmark

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def grey_sample(folder, name="1.png", value=128, dtype=np.uint8):
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, name), np.full((40, 40), value, dtype))


# ============================== 1. the analysis reads a folder id like training

# The fourth pass's table, plus the two spellings int() also accepts.
HEADS = {" 5": None, "+5": None, "-1": None, "\u0665": None,   # ARABIC-INDIC FIVE
         "05": 5, "5": 5, "abc": None}


def test_the_analysis_reads_a_folders_id_by_the_rule_training_uses(isolated_root):
    """The SFace gallery is built from iter_sample_paths and the LBPH model
    from load_training_data; recognition.refresh_gallery says the two "have
    to be built from the same samples". int() took " 5", "+5" and "\u0665"
    as 5 and "-1" as -1, so three folders training skips were embedded into
    user 5's centroid."""
    for i, head in enumerate(HEADS):
        grey_sample(os.path.join(paths.dataset_dir(), f"{head}_Person{i}"))
    assert len(os.listdir(paths.dataset_dir())) == len(HEADS)

    analysed = Counter(user_id for user_id, _, _ in analytics.iter_sample_paths())
    _faces, labels = train_model.load_training_data()
    assert analysed == Counter(labels) == Counter({5: 2})
    assert set(analysed) == paths.folder_ids()


def test_a_folder_with_a_huge_id_does_not_end_the_analysis(isolated_db):
    """The fifth pass made registration and training skip such a folder;
    the analysis still tried to cache its samples against the id, and
    SQLite refused the number before anything else was reported."""
    ada = db.add_user("Ada")
    grey_sample(paths.user_folder(ada, "Ada"))
    grey_sample(os.path.join(paths.dataset_dir(), "99999999999999999999_Big"))

    report = analytics.scan()
    assert report["totalSamples"] == 1
    assert [u["userId"] for u in report["users"]] == [ada]
    assert report["orphanFolders"] == []


# ============================================ 2. a 16-bit sample in dataset/

def test_to_bgr_hands_back_eight_bits_from_a_sixteen_bit_image():
    bgr, grey = traits.to_bgr(np.full((10, 10), 65535, np.uint16))
    assert bgr.dtype == np.uint8 and bgr.shape == (10, 10, 3)
    assert grey is True and int(bgr.max()) == 255
    colour, grey = traits.to_bgr(np.zeros((10, 10, 3), np.uint16))
    assert colour.dtype == np.uint8 and grey is True


def test_a_sixteen_bit_sample_does_not_end_the_analysis(isolated_db):
    """analytics reads samples with IMREAD_UNCHANGED, so a 16-bit PNG stays
    16-bit, and the Haar cascade asserts on anything but 8-bit. scan() has
    no per-file guard, so one such file ended the whole report."""
    ada = db.add_user("Ada")
    grey_sample(paths.user_folder(ada, "Ada"), value=30000, dtype=np.uint16)
    assert cv2.imread(os.path.join(paths.user_folder(ada, "Ada"), "1.png"),
                      cv2.IMREAD_UNCHANGED).dtype == np.uint16

    report = analytics.scan()
    assert report["totalSamples"] == 1
    # 30000 of 65535 is the same level as 117 of 255.
    assert report["users"][0]["brightness"]["mean"] == pytest.approx(117, abs=1)


# ======================================== 3. json_safe and a numpy longdouble

def test_json_safe_terminates_on_a_longdouble():
    """numpy 2 hands a longdouble back from .item() -- on this Windows
    machine as well as on Linux -- so unwrapping it recursed until Python
    gave up."""
    import app as web
    assert isinstance(np.longdouble(1.5).item(), np.generic), (
        "this numpy unwraps a longdouble; the test no longer reaches the case")
    assert web.json_safe(np.longdouble(1.5)) == 1.5
    assert web.json_safe({"x": [np.longdouble("inf")]}) == {"x": [None]}


def test_json_safe_keeps_what_it_always_did():
    import app as web
    data = {"a": np.float32(1.5), "b": (np.bool_(True), float("-inf")),
            "c": [np.int16(3), float("nan")], "d": "x",
            "e": np.array([1.0, np.nan])}
    assert web.json_safe(data) == {"a": 1.5, "b": [True, None],
                                   "c": [3, None], "d": "x",
                                   "e": [1.0, None]}


def test_the_app_and_the_fairness_report_share_one_helper():
    """There were two copies, json_safe in app.py and json_ready here, and
    the longdouble fix would have had to be made twice."""
    import app as web
    from core import jsonsafe
    assert web.json_safe is jsonsafe.json_safe
    assert fb.json_safe is jsonsafe.json_safe
    assert not hasattr(fb, "json_ready")
    json.dumps(fb.json_safe({"disparity": np.longdouble(2.5)}),
               allow_nan=False)


# ========================================= 4. another local port, same site

@pytest.fixture
def client(isolated_db):
    import app as web
    web.app.config["TESTING"] = True
    return web.app.test_client()


def test_a_page_on_another_local_port_cannot_post(client, monkeypatch):
    """localhost:8888 and localhost:5001 are the same site to a browser, so
    Sec-Fetch-Site says "same-site", not "cross-site", and the Origin's host
    is a loopback name. Any other server on this machine -- a notebook, a
    dev server, one of the other Flask apps -- could start the camera,
    register somebody or retrain. This app's own page is always
    same-origin."""
    import app as web
    seen = []
    monkeypatch.setattr(web.camera, "set_traits_enabled", seen.append)
    r = client.post("/api/traits", json={"enabled": False},
                    headers={"Origin": "http://localhost:8888",
                             "Sec-Fetch-Site": "same-site"})
    assert r.status_code == 403
    assert r.get_json()["error"] == "Cross-site requests are refused."
    assert seen == []


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_the_page_itself_and_a_typed_request_still_post(client, monkeypatch,
                                                        site):
    import app as web
    monkeypatch.setattr(web.camera, "set_traits_enabled", lambda on: None)
    r = client.post("/api/traits", json={"enabled": True},
                    headers={"Origin": "http://127.0.0.1:5001",
                             "Sec-Fetch-Site": site})
    assert r.status_code == 200


# =================================== 5. the scale benchmark never unpickles

UNPICKLED = []


def _unpickled(tag):
    UNPICKLED.append(tag)
    return tag


class Payload(object):
    """Runs _unpickled when it is unpickled: a stand-in for any callable."""

    def __reduce__(self):
        return (_unpickled, ("ran",))


def test_the_scale_benchmark_never_unpickles_the_gallery(tmp_path, monkeypatch):
    """The gallery sits under the system temporary directory by default,
    which every user of a machine can write to. Its labels are strings, so
    nothing in it needs pickle; allow_pickle=True let an object array run
    whatever it named on load."""
    monkeypatch.setenv("CASIA_DIR", str(tmp_path / "casia"))
    path = corpus_paths.gallery_path()
    os.makedirs(os.path.dirname(path))
    labels = np.empty(1, dtype=object)
    labels[0] = Payload()
    np.savez(path, labels=labels, vecs=np.zeros((1, 128), np.float32))
    del UNPICKLED[:]

    with pytest.raises(ValueError, match="allow_pickle"):
        scale_benchmark.main()
    assert UNPICKLED == []


# ============================================= 6. the README's age figures

def test_the_readme_quotes_the_age_band_the_code_shows():
    """calibration.AGE_BAND_YEARS is 2, "set to 2 years by request", and
    every surface that shows the range shows its coverage with it. The
    README still described the band it replaced."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    band = re.search(r"\u00b1(\d+)-year band", readme)
    share = re.search(r"how often that band is\s+right, which is ~?(\d+)%",
                      readme)
    assert band and share, "the README no longer states the age band"
    k = calibration.AGE_BAND_YEARS
    assert int(band.group(1)) == k
    assert int(share.group(1)) == round(100 * calibration.age_band_coverage(k))
