"""Turmeric finger quality grader: synthetic tray vision, from scratch."""
from .renderer import GRADES, make_split, render_tray
from .features import FEATURE_NAMES, extract, match_to_truth
from .model import MLP, colour_rule_baseline
from .metrics import classification_report, detection_report

__all__ = ["GRADES", "make_split", "render_tray", "FEATURE_NAMES", "extract",
           "match_to_truth", "MLP", "colour_rule_baseline",
           "classification_report", "detection_report"]
__version__ = "1.0.0"
