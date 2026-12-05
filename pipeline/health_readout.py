"""
pipeline/health_readout.py
--------------------------
Visible health-related measurements from one face image. Not a diagnosis.

What this is
============
A few things a clinician looks at on the outside of a face can be put into
numbers from a photograph:

    sclera yellowness   the whites of the eyes      jaundice
    lip / cheek colour  redness or its absence      anaemia, flushing
    mouth-corner tilt   the mouth against the eyes  facial nerve weakness
    eye-opening gap     one eye against the other   ptosis, nerve weakness

Each comes back as a number with a unit, what the sign is associated with,
and what else moves the number. Nothing here says "normal", "abnormal" or
names a likely condition, and that is deliberate rather than unfinished.

Why no verdict
==============
There is no validated model for diagnosing any of these from an uncalibrated
webcam or phone photograph, and this project does not have the clinical data
to build one. The colour numbers in particular move further with white
balance and indoor lighting than they do with the conditions they relate to:
a warm bulb makes everyone's sclera "yellow". A threshold here would be a
made-up number presented as a finding, which is worse than no threshold.

The honest use is comparison of like with like: the same person, the same
camera, the same light, over time. The readout gives the numbers for that and
leaves the comparison and any decision to the person and their clinician.

Privacy
=======
This module takes pixels and landmark points and nothing else. It never
recognises anyone, never touches the database and never writes a file, so a
health-related measurement is never stored next to a name. Keep it that way:
the attendance side knows who someone is, and this side must not.
"""

import math

import cv2
import numpy as np

from pipeline import landmarks


NOT_A_DIAGNOSIS = (
    "Not a medical device and not a diagnosis. These are uncalibrated camera "
    "measurements; nothing here detects or rules out any condition. If you "
    "are worried about a symptom, see a clinician. Sudden drooping of one "
    "side of the face, arm weakness or slurred speech is an emergency: call "
    "emergency services now, do not use software."
)

# Below this eye separation the regions are a handful of pixels each and the
# colour means are mostly JPEG blocks.
MIN_INTEROCULAR_PX = 40.0

# A region with fewer usable pixels than this reports itself as unmeasured.
MIN_REGION_PIXELS = 25

# Mean face lightness (L*, 0-100) outside this range: too dark or blown out
# for colour to mean anything.
MIN_FACE_LIGHTNESS = 25.0
MAX_FACE_LIGHTNESS = 90.0

# Head turned further than this and the two sides of the face are seen at
# different angles, so left/right comparisons measure the pose.
MAX_YAW_FOR_SYMMETRY = 15.0

# The sclera is the bright part of the eye opening: the iris and lashes are
# darker. Keep the brightest share of the eye region.
SCLERA_BRIGHTEST_FRACTION = 0.40

# The whites of the eyes are lighter than facial skin, for every skin tone.
# When the "sclera" pixels are not, they are something else: sunglasses
# reflecting the sky, a shadowed eye, or an eye a few pixels tall where the
# brightest share is mostly eyelid. On 1,211 LFW faces (250px, eyes ~37px
# apart) the median ratio was 0.82 -- the eyelid case -- and a photo with
# sunglasses scored 0.44, while reading b* -8 off the reflected sky.
MIN_SCLERA_TO_CHEEK_LIGHTNESS = 1.0

# Cheek sample: a disc between the cheekbone and mid-cheek points, sized by
# eye separation so it holds at any distance.
CHEEK_RADIUS_RATIO = 0.16

LIGHTING_NOTE = ("Camera white balance and room lighting shift this more "
                 "than most conditions do; compare only photos taken with "
                 "the same camera in the same light.")

RELATES = {
    "scleraYellowness": (
        "Yellowing of the whites of the eyes is a visible sign of jaundice "
        "(raised bilirubin). Clinicians check it in daylight and confirm it "
        "with a blood test."),
    "lipRedness": (
        "Pale lips can go with anaemia, but the sign clinicians rely on is "
        "the inside of the lower eyelid, which this does not see. Lipstick, "
        "cold and skin tone change it."),
    "lipCheekContrast": (
        "How much redder the lips are than the cheeks. Uses the face as its "
        "own reference, so it is a little less sensitive to lighting than "
        "either colour alone."),
    "cheekRedness": (
        "Facial redness has many everyday causes: heat, exercise, sunburn, "
        "rosacea, flushing. Skin tone and lighting change it."),
    "cheekRednessDifference": (
        "Redness on one cheek against the other. Side lighting produces this "
        "on its own."),
    "mouthCornerTilt": (
        "One mouth corner lower than the other, measured against the eye "
        "line. Facial nerve weakness (stroke, Bell's palsy) can cause it, but "
        "most faces are a little asymmetric and expression changes it."),
    "eyeOpeningDifference": (
        "One eye open less than the other. A drooping eyelid (ptosis) or "
        "nerve weakness can cause it; so can a squint, a blink or the light."),
}

UNITS = {
    "scleraYellowness": "b* (CIELAB; + is yellow)",
    "lipRedness": "a* (CIELAB; + is red)",
    "lipCheekContrast": "a* difference",
    "cheekRedness": "a* (CIELAB; + is red)",
    "cheekRednessDifference": "a* difference",
    "mouthCornerTilt": "degrees",
    "eyeOpeningDifference": "fraction of the wider eye",
}

COLOUR_KEYS = ("scleraYellowness", "lipRedness", "lipCheekContrast",
               "cheekRedness", "cheekRednessDifference")
GEOMETRY_KEYS = ("mouthCornerTilt", "eyeOpeningDifference")


# ------------------------------------------------------------------ colour

def to_lab(bgr):
    """8-bit BGR to CIELAB in real units: L* 0-100, a* and b* centred on 0."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def polygon_mask(shape, pts):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def disc_mask(shape, centre, radius):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cx, cy = (int(round(float(v))) for v in centre)
    cv2.circle(mask, (cx, cy), max(1, int(round(radius))), 255, -1)
    return mask


def regions(shape, points):
    """Boolean masks for each sampled region, from the 68 points."""
    p = landmarks.parts(points)
    d = landmarks.derived_points(points)
    radius = CHEEK_RADIUS_RATIO * d["interocular"]
    lips = polygon_mask(shape, p["lipOuter"])
    lips[polygon_mask(shape, p["lipInner"]) > 0] = 0
    out = {
        "eyeRight": polygon_mask(shape, p["eyeRight"]),
        "eyeLeft": polygon_mask(shape, p["eyeLeft"]),
        "lips": lips,
        "cheekRight": disc_mask(
            shape, (d["cheekRightHigh"] + d["cheekRightLow"]) / 2.0, radius),
        "cheekLeft": disc_mask(
            shape, (d["cheekLeftHigh"] + d["cheekLeftLow"]) / 2.0, radius),
    }
    return {k: v > 0 for k, v in out.items()}


def sclera_mask(lab, eye_mask):
    """The brightest share of the eye opening: the white, not the iris."""
    if int(eye_mask.sum()) < MIN_REGION_PIXELS:
        return eye_mask
    lightness = lab[..., 0][eye_mask]
    cut = float(np.quantile(lightness, 1.0 - SCLERA_BRIGHTEST_FRACTION))
    return eye_mask & (lab[..., 0] >= cut)


def region_stats(lab, mask):
    """Mean L*, a*, b* over a mask, or None when there are too few pixels."""
    n = int(mask.sum())
    if n < MIN_REGION_PIXELS:
        return None
    px = lab[mask]
    return {"pixels": n,
            "L": float(px[:, 0].mean()),
            "a": float(px[:, 1].mean()),
            "b": float(px[:, 2].mean())}


def _mean_of(stats, channel):
    """Pixel-weighted mean of one channel across regions that measured."""
    got = [s for s in stats if s is not None]
    if not got:
        return None
    total = sum(s["pixels"] for s in got)
    return sum(s[channel] * s["pixels"] for s in got) / total


def colour_values(bgr, points, eyes_open=True):
    """The colour measurements, each a float or None (region not measured)."""
    lab = to_lab(bgr)
    masks = regions(bgr.shape, points)
    sclera = [region_stats(lab, sclera_mask(lab, masks[k]))
              for k in ("eyeRight", "eyeLeft")] if eyes_open else []
    lips = region_stats(lab, masks["lips"])
    cheek_r = region_stats(lab, masks["cheekRight"])
    cheek_l = region_stats(lab, masks["cheekLeft"])
    cheek_a = _mean_of([cheek_r, cheek_l], "a")
    lip_a = lips["a"] if lips else None
    return {
        "scleraYellowness": _mean_of(sclera, "b"),
        "lipRedness": lip_a,
        "lipCheekContrast": (lip_a - cheek_a
                             if lip_a is not None and cheek_a is not None
                             else None),
        "cheekRedness": cheek_a,
        "cheekRednessDifference": (abs(cheek_r["a"] - cheek_l["a"])
                                   if cheek_r and cheek_l else None),
        "faceLightness": _mean_of([cheek_r, cheek_l], "L"),
        "scleraLightness": _mean_of(sclera, "L"),
    }


def sclera_blocker(eyes_open, sclera_lightness, face_lightness):
    """Why the sclera colour cannot be read, or None.

    Only called once colour as a whole is measurable, so face_lightness is
    known here.
    """
    if not eyes_open:
        return "eyes closed"
    if (sclera_lightness is not None and sclera_lightness
            < MIN_SCLERA_TO_CHEEK_LIGHTNESS * face_lightness):
        return ("whites of the eyes not clearly visible (glasses, shadow, "
                "or too few pixels: move closer)")
    return None


# ---------------------------------------------------------------- geometry

def _angle(a, b):
    return math.degrees(math.atan2(float(b[1] - a[1]), float(b[0] - a[0])))


def geometry_values(points):
    """Mouth-corner tilt against the eye line, and the eye-opening gap.

    Measuring the mouth against the eyes rather than against the image
    horizontal takes out head roll: a tilted head tilts both lines equally.
    Positive tilt means the mouth corner on the image's right sits lower.
    """
    p = landmarks.parts(points)
    eye_line = _angle(p["eyeRight"].mean(axis=0), p["eyeLeft"].mean(axis=0))
    mouth = p["lipOuter"]
    mouth_line = _angle(mouth[landmarks.LIP_CORNER_RIGHT],
                        mouth[landmarks.LIP_CORNER_LEFT])
    tilt = (mouth_line - eye_line + 180.0) % 360.0 - 180.0
    m = landmarks.metrics(points)
    wider = max(m["eyeOpenRight"], m["eyeOpenLeft"]) or 1.0
    return {
        "mouthCornerTilt": tilt,
        "eyeOpeningDifference": abs(m["eyeOpenRight"] - m["eyeOpenLeft"]) / wider,
        "flags": m["flags"],
    }


# ------------------------------------------------------------------ report

def _entry(key, value, reason):
    entry = {"key": key, "unit": UNITS[key], "relatesTo": RELATES[key]}
    if key in COLOUR_KEYS:
        entry["limits"] = LIGHTING_NOTE
    if reason is None and value is None:
        reason = "region too small or hidden in this image"
    if reason is None:
        entry["value"] = round(float(value), 2)
    else:
        entry["value"] = None
        entry["unavailable"] = reason
    return entry


def colour_blocker(grayscale_source, interocular, lightness):
    """Why the colour readings cannot be taken from this image, or None."""
    if grayscale_source:
        return "greyscale image: there is no colour to measure"
    if interocular < MIN_INTEROCULAR_PX:
        return (f"face too small (eyes {interocular:.0f}px apart; need "
                f"{MIN_INTEROCULAR_PX:.0f})")
    if lightness is None:
        return "cheeks not visible"
    if not MIN_FACE_LIGHTNESS <= lightness <= MAX_FACE_LIGHTNESS:
        return f"face too dark or too bright (L* {lightness:.0f})"
    return None


def geometry_blocker(yaw, interocular):
    """Why the left/right comparisons cannot be taken, or None."""
    if interocular < MIN_INTEROCULAR_PX:
        return (f"face too small (eyes {interocular:.0f}px apart; need "
                f"{MIN_INTEROCULAR_PX:.0f})")
    if yaw is not None and abs(yaw) > MAX_YAW_FOR_SYMMETRY:
        return (f"head turned {abs(yaw):.0f} degrees; face the camera to "
                "compare the two sides")
    return None


def readout(bgr, points, yaw=None, grayscale_source=False):
    """Every measurement for one face, each with its unit and caveats.

    `points` are the 68 landmarks for the face; `yaw` is the pose estimate
    from traits.geometry when there is one.
    """
    interocular = float(landmarks.derived_points(points)["interocular"])
    geo = geometry_values(points)
    eyes_open = "eyes closed" not in geo["flags"]
    colours = colour_values(bgr, points, eyes_open=eyes_open)

    colour_reason = colour_blocker(grayscale_source, interocular,
                                   colours["faceLightness"])
    geometry_reason = geometry_blocker(yaw, interocular)

    measures = []
    for key in COLOUR_KEYS:
        reason = colour_reason
        if reason is None and key == "scleraYellowness":
            reason = sclera_blocker(eyes_open, colours["scleraLightness"],
                                    colours["faceLightness"])
        measures.append(_entry(key, colours[key], reason))
    for key in GEOMETRY_KEYS:
        measures.append(_entry(key, geo[key], geometry_reason))

    lightness = colours["faceLightness"]
    return {
        "notice": NOT_A_DIAGNOSIS,
        "faceLightness": None if lightness is None else round(lightness, 1),
        "interocularPx": round(interocular, 1),
        "landmarkFlags": geo["flags"],
        "measures": measures,
    }
