"""pipeline/health_readout.py and cli/health_scan.py.

No weights and no photograph: a synthetic 68-point face is drawn onto a
synthetic image, so every region holds a colour the test chose and every
measurement has a known answer. The CLI's detector and landmark fit are
replaced with stand-ins that return that face.
"""
import json
import math

import cv2
import numpy as np
import pytest

from cli import health_scan
from pipeline import health_readout as hr
from pipeline import landmarks, traits

SKIN = (120, 150, 200)          # BGR, L* ~66
SCLERA = (200, 235, 240)        # off-white with a yellow cast: b* > 0
IRIS = (40, 50, 60)
LIPS = (90, 80, 180)


def face_points(cx=200.0, cy=170.0, iod=100.0):
    """A frontal 68-point layout, eyes `iod` apart, centred on (cx, cy)."""
    s = iod / 100.0
    pts = np.zeros((68, 2), dtype=np.float32)
    for j in range(17):                                  # jaw arc
        t = math.pi - j * math.pi / 16
        pts[j] = (cx + 90 * s * math.cos(t), cy + 150 * s * math.sin(t))
    for k in range(5):                                   # brows
        pts[17 + k] = (cx - 70 * s + 10 * s * k, cy - 30 * s)
        pts[22 + k] = (cx + 30 * s + 10 * s * k, cy - 30 * s)
    for k in range(4):                                   # nose bridge
        pts[27 + k] = (cx, cy - 5 * s + 15 * s * k)
    for k in range(5):                                   # nostrils
        pts[31 + k] = (cx - 15 * s + 7.5 * s * k, cy + 60 * s)
    for base, ex in ((36, cx - 50 * s), (42, cx + 50 * s)):   # eyes
        pts[base:base + 6] = [(ex - 20 * s, cy), (ex - 7 * s, cy - 8 * s),
                              (ex + 7 * s, cy - 8 * s), (ex + 20 * s, cy),
                              (ex + 7 * s, cy + 8 * s), (ex - 7 * s, cy + 8 * s)]
    my = cy + 100 * s
    for k in range(12):                                  # outer lip
        t = math.radians(30 * k)
        pts[48 + k] = (cx - 35 * s * math.cos(t), my - 15 * s * math.sin(t))
    for k in range(8):                                   # inner lip
        t = math.radians(45 * k)
        pts[60 + k] = (cx - 25 * s * math.cos(t), my - 3 * s * math.sin(t))
    return pts


def face_image(pts, size=400, sclera=SCLERA):
    img = np.full((size, size, 3), SKIN, dtype=np.uint8)
    for eye in (pts[36:42], pts[42:48]):
        cv2.fillPoly(img, [np.round(eye).astype(np.int32)], sclera)
        c = eye.mean(axis=0)
        cv2.circle(img, (int(c[0]), int(c[1])), 4, IRIS, -1)
    cv2.fillPoly(img, [np.round(pts[48:60]).astype(np.int32)], LIPS)
    return img


def lab_of(bgr):
    return hr.to_lab(np.array([[bgr]], dtype=np.uint8))[0, 0]


def by_key(result):
    return {m["key"]: m for m in result["measures"]}


# ------------------------------------------------------------ the readout

def test_every_measure_reads_the_colour_that_was_painted():
    pts = face_points()
    m = by_key(hr.readout(face_image(pts), pts, yaw=0.0))
    assert all(e["value"] is not None for e in m.values())
    assert m["scleraYellowness"]["value"] == pytest.approx(lab_of(SCLERA)[2], abs=0.5)
    assert m["lipRedness"]["value"] == pytest.approx(lab_of(LIPS)[1], abs=0.5)
    assert m["cheekRedness"]["value"] == pytest.approx(lab_of(SKIN)[1], abs=0.5)
    assert m["lipCheekContrast"]["value"] == pytest.approx(
        lab_of(LIPS)[1] - lab_of(SKIN)[1], abs=0.5)
    assert m["cheekRednessDifference"]["value"] == pytest.approx(0, abs=0.1)
    assert m["mouthCornerTilt"]["value"] == pytest.approx(0, abs=0.1)
    assert m["eyeOpeningDifference"]["value"] == pytest.approx(0, abs=0.01)


def test_the_readout_carries_its_notice_and_never_a_verdict():
    pts = face_points()
    out = hr.readout(face_image(pts), pts)
    assert out["notice"] == hr.NOT_A_DIAGNOSIS
    assert "emergency" in out["notice"]
    json.dumps(out)                                     # plain types only
    for m in out["measures"]:
        assert set(m) <= {"key", "unit", "relatesTo", "limits", "value",
                          "unavailable"}
        assert ("limits" in m) == (m["key"] in hr.COLOUR_KEYS)


def test_a_lowered_mouth_corner_reads_as_tilt():
    pts = face_points()
    pts[48 + landmarks.LIP_CORNER_LEFT, 1] += 10        # image-right corner down
    m = by_key(hr.readout(face_image(pts), pts))
    assert m["mouthCornerTilt"]["value"] == pytest.approx(
        math.degrees(math.atan2(10, 70)), abs=0.05)


def test_tilt_ignores_head_roll():
    """The mouth is measured against the eyes, so a tilted head is not a droop."""
    pts = face_points()
    rot = cv2.getRotationMatrix2D((200, 200), 12, 1.0)
    rolled = np.hstack([pts, np.ones((68, 1), np.float32)]) @ rot.T
    assert hr.geometry_values(rolled)["mouthCornerTilt"] == pytest.approx(0, abs=1e-3)


def test_one_narrower_eye_reads_as_an_opening_difference():
    pts = face_points()
    pts[37:39, 1] += 4                                  # upper lid of one eye down
    pts[40:42, 1] -= 4
    gap = hr.geometry_values(pts)["eyeOpeningDifference"]
    assert gap == pytest.approx(0.5, abs=0.01)          # 0.2 against 0.4


def test_greyscale_blocks_colour_but_not_geometry():
    pts = face_points()
    m = by_key(hr.readout(face_image(pts), pts, grayscale_source=True))
    for key in hr.COLOUR_KEYS:
        assert m[key]["value"] is None and "greyscale" in m[key]["unavailable"]
    for key in hr.GEOMETRY_KEYS:
        assert m[key]["value"] is not None


def test_a_small_face_blocks_everything():
    pts = face_points(iod=30)
    out = hr.readout(face_image(pts), pts)
    assert all("too small" in m["unavailable"] for m in out["measures"])


def test_a_dark_frame_blocks_colour():
    pts = face_points()
    dark = (face_image(pts) * 0.1).astype(np.uint8)
    m = by_key(hr.readout(dark, pts))
    assert "too dark or too bright" in m["cheekRedness"]["unavailable"]


def test_a_turned_head_blocks_the_left_right_comparisons():
    pts = face_points()
    m = by_key(hr.readout(face_image(pts), pts, yaw=-25.0))
    assert "head turned 25" in m["mouthCornerTilt"]["unavailable"]
    assert m["cheekRedness"]["value"] is not None


def test_closed_eyes_block_only_the_sclera():
    pts = face_points()
    for base in (36, 42):
        pts[base + 1:base + 3, 1] = pts[base, 1] - 1
        pts[base + 4:base + 6, 1] = pts[base, 1] + 1
    m = by_key(hr.readout(face_image(pts), pts))
    assert m["scleraYellowness"]["unavailable"] == "eyes closed"
    assert m["lipRedness"]["value"] is not None


def test_sunglasses_are_not_read_as_sclera():
    """Dark lenses reflecting a blue sky: lighter than nothing, bluer than eyes."""
    pts = face_points()
    m = by_key(hr.readout(face_image(pts, sclera=(90, 40, 20)), pts))
    assert "not clearly visible" in m["scleraYellowness"]["unavailable"]
    assert m["lipRedness"]["value"] is not None


def test_a_face_off_the_edge_has_no_cheeks_to_measure():
    pts = face_points(cx=-400.0)
    m = by_key(hr.readout(face_image(face_points()), pts))
    assert m["cheekRedness"]["unavailable"] == "cheeks not visible"


# ------------------------------------------------------------- the pieces

def test_too_few_pixels_measure_nothing():
    lab = hr.to_lab(np.full((20, 20, 3), SKIN, np.uint8))
    tiny = np.zeros((20, 20), bool)
    tiny[0, :3] = True
    assert hr.sclera_mask(lab, tiny) is tiny
    assert hr.region_stats(lab, tiny) is None
    assert hr._mean_of([None, None], "a") is None


def test_an_empty_region_says_so_rather_than_reading_zero():
    e = hr._entry("lipRedness", None, None)
    assert e["value"] is None and "too small or hidden" in e["unavailable"]


def test_sclera_blocker_needs_lighter_than_skin():
    assert hr.sclera_blocker(True, 80.0, 60.0) is None
    assert hr.sclera_blocker(True, None, 60.0) is None
    assert "not clearly visible" in hr.sclera_blocker(True, 55.0, 60.0)


def test_geometry_blocker_without_a_pose_estimate():
    assert hr.geometry_blocker(None, 100.0) is None


# -------------------------------------------------------------------- CLI

def yunet_row(box=(100, 100, 200, 220), score=0.95):
    row = np.zeros(15, dtype=np.float32)
    row[:4] = box
    row[4:14] = (150, 170, 250, 170, 200, 220, 165, 270, 235, 270)
    row[14] = score
    return row


@pytest.fixture
def synthetic_face(monkeypatch):
    pts = face_points()
    monkeypatch.setattr(traits, "detect", lambda bgr: [yunet_row()])
    monkeypatch.setattr(landmarks, "available", lambda: True)
    monkeypatch.setattr(landmarks, "fit", lambda gray, box: pts.copy())
    return face_image(pts)


def test_measure_image_reads_one_face(synthetic_face):
    out = health_scan.measure_image(synthetic_face)
    assert out["ok"] and len(out["measures"]) == 7


@pytest.mark.parametrize("patch, reason", [
    ({"detect": lambda bgr: []}, "no face found"),
    ({"detect": lambda bgr: [yunet_row(), yunet_row()]}, "more than one person"),
    ({"available": lambda: False}, "landmark model is missing"),
    ({"fit": lambda gray, box: None}, "could not place landmarks"),
])
def test_measure_image_says_why_not(synthetic_face, monkeypatch, patch, reason):
    for name, fn in patch.items():
        monkeypatch.setattr(traits if name == "detect" else landmarks, name, fn)
    out = health_scan.measure_image(synthetic_face)
    assert not out["ok"] and reason in out["reason"]


def test_measure_image_refuses_an_unreadable_file():
    assert health_scan.measure_image(None) == {
        "ok": False, "reason": "could not read the image"}


def test_main_prints_values_reasons_and_the_legend(synthetic_face, monkeypatch, capsys):
    pts = face_points()
    for base in (36, 42):                                # eyes closed: a note
        pts[base + 1:base + 3, 1] = pts[base, 1] - 1
        pts[base + 4:base + 6, 1] = pts[base, 1] + 1
    monkeypatch.setattr(landmarks, "fit", lambda gray, box: pts)
    code = health_scan.main([("a.jpg", synthetic_face), ("b.jpg", None)])
    out = capsys.readouterr().out
    assert code == 1                                     # b.jpg was not measured
    assert out.startswith(hr.NOT_A_DIAGNOSIS)
    assert "note: eyes closed" in out
    assert "sclera yellowness       --      (eyes closed)" in out
    assert "lip redness" in out and "a* (CIELAB" in out
    assert "not measured: could not read the image" in out
    assert "What these relate to" in out


def test_main_json(synthetic_face, capsys):
    assert health_scan.main([("a.jpg", synthetic_face)], as_json=True) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["notice"] == hr.NOT_A_DIAGNOSIS
    assert doc["results"][0]["source"] == "a.jpg"


class FakeCap:
    def __init__(self, frame):
        self.frame, self.reads, self.released = frame, 0, False

    def read(self):
        self.reads += 1
        return self.frame is not None, self.frame

    def release(self):
        self.released = True


@pytest.mark.parametrize("frame", [np.zeros((4, 4, 3), np.uint8), None])
def test_grab_frame_settles_then_releases(monkeypatch, frame):
    from pipeline import camera
    cap = FakeCap(frame)
    monkeypatch.setattr(camera, "open_default_camera", lambda: cap)
    got = health_scan.grab_frame()
    assert (got is frame) and cap.reads == health_scan.WARMUP_FRAMES
    assert cap.released


def test_cli_help_and_bad_arguments(capsys):
    with pytest.raises(SystemExit) as stop:
        health_scan.cli(["--help"])
    assert stop.value.code == 0
    assert "usage: python -m cli.health_scan" in capsys.readouterr().out
    with pytest.raises(SystemExit) as none_given:
        health_scan.cli([])
    assert none_given.value.code == 2


def test_cli_reads_files_and_the_camera(synthetic_face, monkeypatch, tmp_path, capsys):
    path = tmp_path / "face.png"
    cv2.imwrite(str(path), synthetic_face)
    monkeypatch.setattr(health_scan, "grab_frame", lambda: synthetic_face)
    assert health_scan.cli([str(path), "--camera", "--json"]) == 0
    sources = [r["source"] for r in json.loads(capsys.readouterr().out)["results"]]
    assert sources == [str(path), "webcam"]


def test_cli_files_only_never_opens_the_camera(synthetic_face, monkeypatch, tmp_path, capsys):
    path = tmp_path / "face.png"
    cv2.imwrite(str(path), synthetic_face)
    monkeypatch.setattr(health_scan, "grab_frame", lambda: pytest.fail("camera opened"))
    assert health_scan.cli([str(path)]) == 0
    assert f"== {path}" in capsys.readouterr().out


def test_cli_reports_a_webcam_that_gives_no_frame(monkeypatch, capsys):
    monkeypatch.setattr(health_scan, "grab_frame", lambda: None)
    assert health_scan.cli(["--camera"]) == 1
    assert "could not read a frame" in capsys.readouterr().err
