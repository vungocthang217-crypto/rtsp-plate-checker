# Third-party notices

## JunnDung/vietnam-license-plate-recognition

This application loads the detector and Vietnamese OCR implementation from
`third_party/vietnam-license-plate-recognition`.

- Source: https://github.com/JunnDung/vietnam-license-plate-recognition
- License: GNU Affero General Public License v3.0 (AGPL-3.0)
- Upstream license text: `third_party/vietnam-license-plate-recognition/LICENSE`

The upstream repository also documents the provenance and separate terms of
its detector, OCR model, and training data in its `README.md` and
`models/README.md`. Keep those notices and sources with any redistributed
version of this application.

## Helmet rider detector

`helmet-rider.onnx` is a 320×320 ONNX export of `best.pt` from
[iam-tsr/yolov8n-helmet-detection](https://huggingface.co/iam-tsr/yolov8n-helmet-detection/tree/94ade43).
The model repository lists the weights under the MIT license. It is based on
Ultralytics YOLOv8n; see the [Ultralytics terms and source](https://github.com/ultralytics/ultralytics).
The two classes are `With Helmet` and `Without Helmet`. In this app it runs on
selected local rider crops only; output is a visual estimate for manual review.
