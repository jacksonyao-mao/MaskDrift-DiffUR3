"""Score a restoration directory with the five metrics shown on slide 9."""
from __future__ import annotations
import argparse
import csv
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import numpy as np
from .images import read_rgb

RATIO = .75
INLIER_PIXELS = 3.0
LUMA = np.array([.299, .587, .114])

def _sobel(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image = rgb.astype(np.float64) / 255.0
    top, middle, bottom = image[:-2], image[1:-1], image[2:]
    dx = (top[:, 2:] - top[:, :-2] + 2 * (middle[:, 2:] - middle[:, :-2]) + bottom[:, 2:] - bottom[:, :-2]) / 8.0
    dy = (bottom[:, :-2] + 2 * bottom[:, 1:-1] + bottom[:, 2:] - top[:, :-2] - 2 * top[:, 1:-1] - top[:, 2:]) / 8.0
    return dx, dy

class LPIPSMetric:
    """Optional AlexNet LPIPS; imports/weight download occur only when requested."""
    def __init__(self, device: str = "auto"):
        import lpips
        import torch
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.network = lpips.LPIPS(net="alex").to(self.device).eval()
        self.network.requires_grad_(False)

    def __call__(self, prediction: np.ndarray, target: np.ndarray) -> float:
        def tensor(image):
            return self.torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.torch.float32) / 127.5 - 1.0
        with self.torch.no_grad():
            return float(self.network(tensor(prediction), tensor(target)).item())

def _points(value):
    value = np.asarray(value, dtype=np.float64)
    if value.size == 0:
        value = value.reshape(0, 2)
    if value.ndim != 2 or value.shape[1] != 2 or not np.isfinite(value).all():
        raise ValueError("Keypoints must be finite Nx2 coordinates")
    return value

def score_correspondences(query_points, reference_points, matches, threshold=INLIER_PIXELS):
    """Score query/reference index pairs against identity geometry, without fitting.

    Reference coverage counts distinct reference keypoint indices. A reference
    feature with several assigned query features is counted only once in coverage.
    """
    query, reference = _points(query_points), _points(reference_points)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Inlier threshold must be finite and nonnegative")
    matches = list(matches)
    seen_queries, inlier_references, distances = set(), set(), []
    for qi, ri in matches:
        if not isinstance(qi, (int, np.integer)) or not isinstance(ri, (int, np.integer)):
            raise ValueError("Match indices must be integers")
        if not (0 <= qi < len(query) and 0 <= ri < len(reference)):
            raise ValueError("Match index outside keypoint arrays")
        if qi in seen_queries:
            raise ValueError("Each query keypoint may have at most one putative match")
        seen_queries.add(qi)
        distance = float(np.linalg.norm(query[qi] - reference[ri]))
        if distance <= threshold:
            distances.append(distance)
            inlier_references.add(ri)
    return {
        "query_keypoints": len(query), "reference_keypoints": len(reference),
        "putative_matches": len(matches), "inliers": len(distances),
        "unique_reference_inliers": len(inlier_references),
        "inlier_precision": len(distances) / len(matches) if matches else None,
        "gt_keypoint_coverage": len(inlier_references) / len(reference) if len(reference) else None,
        "median_inlier_displacement_px": float(np.median(distances)) if distances else None,
        "no_query_features": len(query) == 0, "no_reference_features": len(reference) == 0,
        "_inlier_displacements": distances,
    }

class SIFTMatcher:
    def __init__(self, nfeatures=2000):
        if nfeatures < 2:
            raise ValueError("nfeatures must be at least 2")
        import cv2
        self.cv2, self.nfeatures = cv2, nfeatures
        self.detector = cv2.SIFT_create(nfeatures=nfeatures, nOctaveLayers=3,
                                       contrastThreshold=0.04, edgeThreshold=10, sigma=1.6)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def extract(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("SIFT requires uint8 HWC RGB images")
        gray = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if not keypoints or descriptors is None:
            return np.empty((0, 2), dtype=np.float64), None
        # OpenCV may exceed nfeatures when detector responses tie. Enforce the cap.
        order = sorted(range(len(keypoints)), key=lambda i: (
            -keypoints[i].response, keypoints[i].octave, keypoints[i].pt[1],
            keypoints[i].pt[0], keypoints[i].size, keypoints[i].angle))[:self.nfeatures]
        return np.asarray([keypoints[i].pt for i in order]), np.ascontiguousarray(descriptors[order])

    def match_features(self, query, reference):
        query_points, query_desc = query
        ref_points, ref_desc = reference
        accepted = []
        if query_desc is not None and ref_desc is not None and len(ref_points) >= 2:
            for neighbors in self.matcher.knnMatch(query_desc, ref_desc, k=2):
                if len(neighbors) == 2:
                    first, second = neighbors
                    if first.distance < RATIO * second.distance:
                        accepted.append((first.queryIdx, first.trainIdx))
        return score_correspondences(query_points, ref_points, accepted)


def score(manifest, predictions, out, repo, device, skip_lpips=False):
    """Return image means for quality and scene means for edges and features."""
    source = Path(repo).resolve() / 'utils' / 'common.py'
    if not source.is_file():
        raise FileNotFoundError(f"Missing official metrics at {source}. Supply --repo.")
    spec = importlib.util.spec_from_file_location('diffur3_metrics', source)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    lpips = None if skip_lpips else LPIPSMetric(device)
    matcher, groups, rows = SIFTMatcher(), defaultdict(list), []
    last_gt, gt, features = None, None, None
    for pair in json.loads(Path(manifest).read_text(encoding='utf8'))['val_pairs']:
        name = pair['id']
        if last_gt != pair['gt']:
            last_gt = pair['gt']
            gt = read_rgb(last_gt)
            features = matcher.extract(gt)
        image = read_rgb(Path(predictions) / f'{name}.png')
        if image.shape != gt.shape or min(image.shape[:2]) < 11:
            raise ValueError(f'Misaligned or too small for SSIM: {name}')
        args = dict(crop_border=0, test_y_channel=True)
        bgr, ref = np.ascontiguousarray(image[..., ::-1]), np.ascontiguousarray(gt[..., ::-1])
        dx, dy = _sobel(image @ LUMA - gt @ LUMA)
        m = matcher.match_features(matcher.extract(image), features)
        row = dict(id=name, scene=pair['scene'], y_psnr=common.calculate_psnr(bgr,ref,**args),
                   y_ssim=common.calculate_ssim(bgr,ref,**args), sobel_x1000=500*(abs(dx).mean()+abs(dy).mean()),
                   unique_inliers=m['unique_reference_inliers'], gt_keypoints=m['reference_keypoints'])
        if lpips is not None:
            row['lpips_alex'] = lpips(image,gt)
        groups[pair['scene']].append(row)
        rows.append(row)
    if not rows:
        raise ValueError('No evaluation pairs')
    mean = lambda v: float(np.mean(v))
    summary = {k:mean([r[k] for r in rows]) for k in ('y_psnr','y_ssim','lpips_alex') if k in rows[0]}
    summary['sobel_x1000'] = mean([mean([r['sobel_x1000'] for r in items]) for items in groups.values()])
    ratios = []
    for items in groups.values():
        count = sum(r['gt_keypoints'] for r in items)
        if count:
            ratios.append(100*sum(r['unique_inliers'] for r in items)/count)
    summary.update(sift_pct=mean(ratios) if ratios else None, images=len(rows), scenes=len(groups))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'per_image.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Perfect reconstruction has mathematically infinite PSNR.
    report = {k:('Infinity' if isinstance(v,float) and np.isposinf(v) else v) for k,v in summary.items()}
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('manifest','predictions','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path('external/DiffUR3'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--skip-lpips',action='store_true',help='Omit AlexNet when checking the pipeline offline')
    print(score(**vars(p.parse_args(argv))))
