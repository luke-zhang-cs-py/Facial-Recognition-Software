"""
cli/health_scan.py
------------------
Visible health-related measurements from a face photo. Not a diagnosis.

    python -m cli.health_scan photo.jpg            # one or more images
    python -m cli.health_scan --camera             # one frame from the webcam
    python -m cli.health_scan photo.jpg --json     # machine-readable

Prints sclera yellowness, lip and cheek colour, mouth-corner tilt and the
eye-opening gap for the one face in each image, with what each relates to and
what else moves it. See pipeline/health_readout.py for why there is no verdict.

It does not recognise anyone and stores nothing: no database row, no file.
An image with more than one person in it is refused rather than measured, so
nobody gets a reading taken from the background of someone else's photo.
"""

import argparse
import json
import sys

import cv2

from pipeline import health_readout, landmarks, traits


# Auto-exposure and white balance settle over the first frames a webcam
# delivers; the first one is often dark and blue. Read this many, keep the last.
WARMUP_FRAMES = 15

LABELS = {
    "scleraYellowness": "sclera yellowness",
    "lipRedness": "lip redness",
    "lipCheekContrast": "lip vs cheek redness",
    "cheekRedness": "cheek redness",
    "cheekRednessDifference": "cheek redness, L vs R",
    "mouthCornerTilt": "mouth-corner tilt",
    "eyeOpeningDifference": "eye-opening difference",
}


def measure_image(img):
    """The readout for the one face in `img`, or a dict saying why not."""
    bgr, is_grey = traits.to_bgr(img)
    if bgr is None:
        return {"ok": False, "reason": "could not read the image"}
    rows = traits.detect(bgr)
    if not rows:
        return {"ok": False, "reason": "no face found"}
    if traits.count_people(rows) > 1:
        return {"ok": False, "reason": "more than one person in the image; "
                                       "crop it to one face"}
    if not landmarks.available():
        return {"ok": False, "reason": "the 68-point landmark model is "
                                       "missing: python -m cli.fetch_models"}
    geom = traits.geometry(rows[0])
    points = landmarks.fit(traits.to_gray(bgr), geom["box"])
    if points is None:
        return {"ok": False, "reason": "could not place landmarks on the face"}
    out = health_readout.readout(bgr, points, yaw=geom["yaw"],
                                 grayscale_source=is_grey)
    out["ok"] = True
    return out


def grab_frame():
    """One settled frame from the default webcam, or None."""
    from pipeline import camera
    cap = camera.open_default_camera()
    try:
        ok, frame = False, None
        for _ in range(WARMUP_FRAMES):
            ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def print_result(source, result):
    print(f"== {source}")
    if not result["ok"]:
        print(f"   not measured: {result['reason']}")
        return
    for flag in result["landmarkFlags"]:
        print(f"   note: {flag}")
    for m in result["measures"]:
        label = LABELS[m["key"]]
        if m["value"] is None:
            print(f"   {label:<24}--      ({m['unavailable']})")
        else:
            print(f"   {label:<24}{m['value']:<8}{m['unit']}")


def print_legend():
    print("\nWhat these relate to")
    for key, label in LABELS.items():
        print(f"   {label}: {health_readout.RELATES[key]}")
    print(f"\n   Colour readings: {health_readout.LIGHTING_NOTE}")


def main(sources, as_json=False):
    """Measure each (name, image) pair; 0 if every one was measured."""
    results = [dict(source=name, **measure_image(img))
               for name, img in sources]
    if as_json:
        print(json.dumps({"notice": health_readout.NOT_A_DIAGNOSIS,
                          "results": results}, indent=2))
    else:
        print(health_readout.NOT_A_DIAGNOSIS + "\n")
        for r in results:
            print_result(r["source"], r)
        print_legend()
    return 0 if all(r["ok"] for r in results) else 1


def cli(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m cli.health_scan",
        description="Visible health-related measurements from a face photo "
                    "(sclera colour, lip and cheek colour, facial symmetry). "
                    "Not a diagnosis. Recognises nobody and stores nothing.")
    ap.add_argument("images", nargs="*", help="image files to measure")
    ap.add_argument("--camera", action="store_true",
                    help="also measure one frame from the default webcam")
    ap.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args(argv)
    if not args.images and not args.camera:
        ap.error("give at least one image, or --camera")

    sources = [(path, cv2.imread(path)) for path in args.images]
    if args.camera:
        frame = grab_frame()
        if frame is None:
            print("could not read a frame from the webcam", file=sys.stderr)
            return 1
        sources.append(("webcam", frame))
    return main(sources, as_json=args.json)


if __name__ == "__main__":
    sys.exit(cli())
