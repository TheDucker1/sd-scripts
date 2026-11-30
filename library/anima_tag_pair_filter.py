"""Reject training pairs when online tagger detects excluded tags on either image."""

from collections import OrderedDict
import logging
import math

import torch


logger = logging.getLogger(__name__)


def _normalize_tag_name(name):
    return name.strip().replace(" ", "_").lower()


class AnimaTagPairFilter:
    def __init__(self, exclude_tags, threshold=None, check_both=True, max_rejections=256):
        if not isinstance(exclude_tags, (list, tuple)) or not exclude_tags:
            raise ValueError("tag_pair_filter.exclude_tags must be a non-empty list of tag names")
        normalized = []
        seen = set()
        for raw in exclude_tags:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("tag_pair_filter.exclude_tags entries must be non-empty strings")
            key = _normalize_tag_name(raw)
            if key not in seen:
                seen.add(key)
                normalized.append(key)
        if threshold is not None and (
            isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not 0 <= threshold <= 1
        ):
            raise ValueError("tag_pair_filter.threshold must be null or a number in [0, 1]")
        if not isinstance(check_both, bool):
            raise ValueError("tag_pair_filter.check_both must be a boolean")
        if isinstance(max_rejections, bool) or not isinstance(max_rejections, int) or max_rejections < 1:
            raise ValueError("tag_pair_filter.max_rejections must be a positive integer")
        self.exclude_tags = normalized
        self.threshold = float(threshold) if threshold is not None else None
        self.check_both = check_both
        self.max_rejections = max_rejections
        self.checked, self.rejected, self.consecutive_rejections = 0, 0, 0
        self.rejected_ids = OrderedDict()
        self._indices = None
        self._names = None
        self._thresholds = None

    @classmethod
    def from_config(cls, options):
        if options is None:
            return None
        if not isinstance(options, dict) or not isinstance(options.get("enabled", False), bool):
            raise ValueError("tag_pair_filter must be an object with a boolean enabled setting")
        if not options.get("enabled", False):
            return None
        return cls(
            options.get("exclude_tags"),
            threshold=options.get("threshold"),
            check_both=options.get("check_both", True),
            max_rejections=options.get("max_rejections", 256),
        )

    @property
    def description(self):
        threshold_label = "normal tagger threshold" if self.threshold is None else f"{self.threshold:g}"
        target = "A or B" if self.check_both else "A"
        return f"{len(self.exclude_tags)} excluded tags on {target} > {threshold_label}"

    def resolve_labels(self, labels, category_thresholds=None):
        lookup = {_normalize_tag_name(label["name"]): (index, label) for index, label in enumerate(labels)}
        missing = [name for name in self.exclude_tags if name not in lookup]
        if missing:
            raise ValueError(f"Unknown tag_pair_filter.exclude_tags not in tagger vocabulary: {', '.join(missing)}")
        indices, names, thresholds = [], [], []
        for name in self.exclude_tags:
            index, label = lookup[name]
            indices.append(index)
            names.append(label["name"])
            if self.threshold is not None:
                thresholds.append(self.threshold)
            elif category_thresholds is not None:
                thresholds.append(max(category_thresholds[label["category"]], label.get("best_threshold", 0)))
            else:
                thresholds.append(label.get("best_threshold", 0))
        return indices, names, thresholds

    def bind_tagger(self, tagger):
        if tagger is None:
            raise ValueError("tag_pair_filter requires an online tagger (disable tag_cache)")
        self._indices, self._names, self._thresholds = self.resolve_labels(tagger.labels, tagger.thresholds)

    def _remember_rejected_id(self, post_id):
        key = str(post_id)
        self.rejected_ids[key] = True
        self.rejected_ids.move_to_end(key)
        if len(self.rejected_ids) > 65536:
            self.rejected_ids.popitem(last=False)

    def _record_rejection(self, id_a, id_b, reason):
        self.rejected += 1
        self.consecutive_rejections += 1
        if self.rejected <= 3 or self.rejected % 1000 == 0:
            logger.info("Rejected pair A=%s B=%s (%s); rejected=%d/%d",
                        id_a, id_b, reason, self.rejected, self.checked)
        if self.consecutive_rejections >= self.max_rejections:
            raise RuntimeError(
                f"{self.max_rejections} consecutive pairs rejected by tag_pair_filter; "
                "adjust tag_pair_filter settings or dataset contents"
            )

    def _first_match(self, score_row):
        values = score_row[self._indices].detach().cpu().tolist()
        for name, score, limit in zip(self._names, values, self._thresholds):
            if score > limit:
                return name, score, limit
        return None

    @torch.no_grad()
    def filter_batch(self, tagger, batch, device):
        if self._indices is None:
            self.bind_tagger(tagger)
        ids_a, ids_b = batch["id_a"], batch["id_b"]
        count = len(ids_a)
        images_a, images_b = batch["image_a"], batch["image_b"]
        candidates = []
        for index in range(count):
            self.checked += 1
            id_a, id_b = str(ids_a[index]), str(ids_b[index])
            if id_a in self.rejected_ids:
                self._record_rejection(id_a, id_b, f"cached excluded tag on A={id_a}")
                continue
            if self.check_both and id_b in self.rejected_ids:
                self._record_rejection(id_a, id_b, f"cached excluded tag on B={id_b}")
                continue
            candidates.append(index)
        if not candidates:
            return None

        inputs_a = [images_a[index].to(device) for index in candidates]
        if self.check_both:
            inputs_b = [images_b[index].to(device) for index in candidates]
            all_scores = tagger(inputs_a + inputs_b)
            scores_a = all_scores[: len(candidates)]
            scores_b = all_scores[len(candidates) :]
        else:
            scores_a = tagger(inputs_a)
            scores_b = None

        retained = []
        retained_scores_a = []
        for pos, index in enumerate(candidates):
            id_a, id_b = str(ids_a[index]), str(ids_b[index])
            match_a = self._first_match(scores_a[pos])
            match_b = self._first_match(scores_b[pos]) if scores_b is not None else None
            if match_a is not None:
                self._remember_rejected_id(id_a)
            if match_b is not None:
                self._remember_rejected_id(id_b)
            if match_a is not None or match_b is not None:
                side, match = ("A", match_a) if match_a is not None else ("B", match_b)
                self._record_rejection(id_a, id_b, f"{side} tag {match[0]}={match[1]:.3f} > {match[2]:g}")
                continue
            self.consecutive_rejections = 0
            retained.append(index)
            retained_scores_a.append(scores_a[pos])

        if not retained:
            return None
        if len(retained) == count:
            result = dict(batch)
        else:
            result = {
                name: [value[index] for index in retained] if isinstance(value, list) else value[retained]
                for name, value in batch.items()
            }
        result["tag_scores_a"] = torch.stack(retained_scores_a)
        return result
