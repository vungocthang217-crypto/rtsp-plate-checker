"""Estimate visible appearance from selected event frames, entirely offline."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


FIELDS = {
    "car": (("vehicle_color", "Màu xe"),),
    "truck": (("vehicle_color", "Màu xe"),),
    "bus": (("vehicle_color", "Màu xe"),),
    "motorcycle": (("vehicle_color", "Màu xe"), ("shirt_color", "Màu áo người lái"),
                   ("pants_color", "Màu quần người lái"), ("helmet", "Mũ bảo hiểm")),
    "person": (("shirt_color", "Màu áo"), ("pants_color", "Màu quần")),
}


def _region(frame, box, rect):
    x1, y1, x2, y2 = box
    a, b, c, d = rect
    h, w = frame.shape[:2]
    sx = slice(max(0, round(x1 + a * (x2-x1))), min(w, round(x1 + c * (x2-x1))))
    sy = slice(max(0, round(y1 + b * (y2-y1))), min(h, round(y1 + d * (y2-y1))))
    return frame[sy, sx]


def visible_color(image, *, paint=False):
    if min(image.shape[:2]) < 8:
        return None
    # Preserve a dominant color; do not pick a random color from a busy crop.
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    hue, sat, val = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3).T
    if np.median(val) < 22:
        return None
    labels = np.zeros(len(val), dtype=np.uint8)
    labels[(val >= 22) & (val < 68)] = 1
    labels[(val >= 68) & (sat < 45)] = 2
    labels[(val >= 200) & (sat < 43)] = 3
    chroma = (sat >= 45) & (val >= 68)
    for code, mask in ((4, (hue < 9) | (hue >= 173)), (5, (hue >= 9) & (hue < 22)),
                       (6, (hue >= 22) & (hue < 34)), (7, (hue >= 34) & (hue < 86)),
                       (8, (hue >= 86) & (hue < 130)), (9, (hue >= 130) & (hue < 151)),
                       (10, (hue >= 151) & (hue < 173))):
        labels[chroma & mask] = code
    labels[chroma & (hue >= 8) & (hue < 28) & (val < 145)] = 11
    counts = np.bincount(labels, minlength=12)
    counts[0] = 0
    best = int(counts.argmax())
    runner_up = int(np.partition(counts, -2)[-2])
    if counts[best] < len(labels) * .56 or counts[best] - runner_up < len(labels) * .15:
        return None
    return {1: "Đen", 2: "Xám/bạc" if paint else "Xám", 3: "Trắng", 4: "Đỏ", 5: "Cam",
            6: "Vàng", 7: "Xanh lá", 8: "Xanh dương", 9: "Tím", 10: "Hồng", 11: "Nâu"}.get(best)


def _contained(frame, box, min_size):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    return (x1 > 2 and y1 > 2 and x2 < w-2 and y2 < h-2
            and x2-x1 >= min_size[0] and y2-y1 >= min_size[1])


class PoseDetector:
    """Single-person COCO pose, evaluated only on selected event crops."""

    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]

    def predict(self, frame, person):
        if not _contained(frame, person, (32, 74)):
            return None
        x1, y1, x2, y2 = person
        margin = max(8, round((y2-y1)*.08))
        left, top = max(0, x1-margin), max(0, y1-margin)
        sample = frame[top:y2+margin, left:x2+margin]
        height, width = sample.shape[:2]
        size = self.input.shape[-1]
        scale = size / max(height, width)
        ih, iw = round(height*scale), round(width*scale)
        py, px = (size-ih)//2, (size-iw)//2
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[py:py+ih, px:px+iw] = cv2.resize(sample, (iw, ih))
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.
        rows = self.session.run(None, {self.input.name: rgb})[0][0].T
        best, points = .42, None
        for row in rows[rows[:, 4] >= .42]:
            cx, cy, bw, bh, conf = row[:5]
            a = left + (cx-bw/2-px)/scale
            b = top + (cy-bh/2-py)/scale
            c, d = a+bw/scale, b+bh/scale
            inter = max(0, min(x2,c)-max(x1,a)) * max(0,min(y2,d)-max(y1,b))
            union = (x2-x1)*(y2-y1) + (c-a)*(d-b) - inter
            score = float(conf) * inter / max(union, 1)
            if score > best:
                best = score
                points = row[5:].reshape(17,3).copy()
                points[:,0] = (points[:,0]-px)/scale + left
                points[:,1] = (points[:,1]-py)/scale + top
        return points


def _body_regions(frame, person, pose, bike=None):
    """Sample torso and upper legs only where visible landmarks support them."""
    if pose is None:
        return None, [], None
    x1,y1,x2,y2 = person
    valid = ((pose[:,2] >= .60) & (pose[:,0] >= x1-2) & (pose[:,0] <= x2+2)
             & (pose[:,1] >= y1-2) & (pose[:,1] <= y2+2))
    lw, rw, lh, rh = 5, 6, 11, 12
    shirt = None
    if all(valid[i] for i in (lw,rw,lh,rh)):
        shoulders = (pose[lw,:2]+pose[rw,:2])/2
        hips = (pose[lh,:2]+pose[rh,:2])/2
        center = .55*shoulders + .45*hips
        span = np.linalg.norm(pose[lw,:2]-pose[rw,:2])
        length = np.linalg.norm(hips-shoulders)
        sw, sh = .28*span, .20*length
        if min(sw,sh) >= 4 and hips[1] > shoulders[1]:
            shirt = _region(frame, (center[0]-sw,center[1]-sh,center[0]+sw,center[1]+sh), (0,0,1,1))
    legs = []
    for hip, knee in ((11,13), (12,14)):
        if not (valid[hip] and valid[knee]):
            continue
        start, end = pose[hip,:2], pose[knee,:2]
        length = np.linalg.norm(end-start)
        center = .44*start + .56*end
        radius = .16*length
        if radius < 4:
            continue
        if bike is not None and (bike[0] <= center[0]+radius and center[0]-radius <= bike[2]
                                and bike[1] <= center[1]+radius and center[1]-radius <= bike[3]):
            continue  # Fairing/seat can obscure the sampled leg; do not infer its color.
        legs.append(_region(frame, (center[0]-radius,center[1]-radius,center[0]+radius,center[1]+radius), (0,0,1,1)))
    head = None
    face = pose[:5,:2][valid[:5]]
    if len(face) >= 2 and valid[lw] and valid[rw]:
        center = np.median(face,axis=0)
        width = max(np.ptp(face[:,0])*1.65, .42*np.linalg.norm(pose[lw,:2]-pose[rw,:2]))
        shoulder_y = min(pose[lw,1],pose[rw,1])
        if width >= 17 and y1-3 <= center[1] <= y1+.32*(y2-y1) and shoulder_y > center[1]+6:
            box = (center[0]-.78*width, min(y1,center[1]-.85*width),
                   center[0]+.78*width, min(shoulder_y,center[1]+.80*width))
            if _contained(frame, box, (26,26)):
                head = _region(frame, box, (0,0,1,1))
    return shirt, legs, head


class HelmetDetector:
    def __init__(self, path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[-1]

    def predict(self, head):
        h, w = head.shape[:2]
        if min(h, w) < 26:
            return None
        gray = cv2.cvtColor(head, cv2.COLOR_BGR2GRAY)
        if np.median(gray) < 35 or cv2.Laplacian(gray, cv2.CV_32F).var() < 24:
            return None
        scale = self.size / max(h, w)
        ih, iw = round(h * scale), round(w * scale)
        py, px = (self.size-ih)//2, (self.size-iw)//2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[py:py+ih, px:px+iw] = cv2.resize(head, (iw, ih), interpolation=cv2.INTER_LINEAR)
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.
        rows = self.session.run(None, {self.input_name: rgb})[0][0].T
        confidence = rows[:, 4:].max(axis=1)
        found = {}
        for row in rows[confidence >= .60]:
            x, y, bw, bh = row[:4]
            if not (px+iw*.18 <= x <= px+iw*.82 and py+ih*.15 <= y <= py+ih*.80 and
                    .22*iw <= bw <= 1.02*iw and .22*ih <= bh <= 1.02*ih and
                    px-3 <= x-bw/2 and x+bw/2 <= px+iw+3 and py-3 <= y-bh/2 and y+bh/2 <= py+ih+3):
                continue
            label = int(np.argmax(row[4:]))
            found[label] = max(found.get(label, 0.), float(row[4+label]))
        if not found:
            return None
        label = max(found, key=found.get)
        score = found[label]
        return ("Có đội" if label == 0 else "Không đội", score) if score - found.get(1-label, 0.) >= .18 else None


def estimate_appearance(kind, candidates, helmet_model=None, pose_model=None):
    if kind not in FIELDS:
        return {}
    votes = {key: [] for key, _ in FIELDS[kind]}
    used_times = []
    helmet_views = []
    # More than one sharp view can prevent choosing reflections or a passenger.
    for candidate in sorted(candidates, key=lambda item: (kind == "motorcycle" and bool(item.get("rider")), item["rank"]), reverse=True):
        frame, box, seen = candidate["frame"], candidate["box"], candidate["time"]
        if any(abs(seen - old) < .20 for old in used_times):
            continue
        used_times.append(seen)
        rider = box if kind == "person" else candidate.get("rider")
        # Infrared/grayscale video cannot establish whether a surface is actually gray.
        sample = frame[::max(1, frame.shape[0] // 40), ::max(1, frame.shape[1] // 60)]
        in_color = np.count_nonzero(np.ptp(sample, axis=2) > 12) >= sample.shape[0] * sample.shape[1] * .025
        if in_color and "vehicle_color" in votes and _contained(frame, box, (45, 38)):
            if kind == "motorcycle":
                if rider:
                    # Exclude the rider and wheels as much as possible by sampling the fairing below the rider's hips.
                    x1, y1, x2, y2 = box
                    hip = rider[1] + .60 * (rider[3]-rider[1])
                    top = max(.34, min(.60, (hip-y1) / max(1, y2-y1)))
                    region = _region(frame, box, (.28, top, .72, .76))
                    votes["vehicle_color"].append(visible_color(region, paint=True))
            else:
                region = _region(frame, box, (.28, .40, .72, .66))
                votes["vehicle_color"].append(visible_color(region, paint=True))
        if rider and pose_model is not None and "shirt_color" in votes and candidate.get("clear", True):
            shirt, legs, head = _body_regions(frame, rider, pose_model.predict(frame, rider),
                                              box if kind == "motorcycle" else None)
            if in_color:
                if shirt is not None:
                    votes["shirt_color"].append(visible_color(shirt))
                colors = {color for leg in legs if (color := visible_color(leg)) is not None}
                if len(colors) == 1:
                    votes["pants_color"].append(colors.pop())
            if head is not None:
                helmet_views.append(head)
        if len(used_times) >= 3:
            break
    result = {}
    for field, readings in votes.items():
        colors = Counter(color for color in readings if color is not None)
        if colors:
            value, total = colors.most_common(1)[0]
            minimum = 1 if field == "vehicle_color" else 2
            if total >= minimum and total > sum(colors.values()) / 2:
                result[field] = value
    supported = []
    if kind == "motorcycle" and helmet_model is not None:
        for head in helmet_views[:3]:
            vote = helmet_model.predict(head)
            if vote is not None and vote[1] >= (.80 if vote[0] == "Có đội" else .86):
                supported.append(vote[0])
    if len(supported) >= 2 and len(set(supported)) == 1:
        result["helmet"] = supported[0]
    return result
