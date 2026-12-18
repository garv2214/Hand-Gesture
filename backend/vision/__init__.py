"""
MUDRA.CV // AIR-CANVAS Vision & Kinematics Package.
Exports scale-invariant gesture classification, One-Euro coordinate smoothing,
and ergonomic active touchpad zone mapping.
"""

from .classifier import (
    CoreGesture,
    KinematicState,
    ClassificationResult,
    KinematicGestureClassifier,
    LANDMARK_NAMES,
)
from .drawing_recognizer import (
    DrawingRecognizer,
    roman_to_int,
    SHAPE_LABELS,
    IS_3D_SHAPES,
)
from .smoother import (
    OneEuroFilter1D,
    OneEuroPoint2D,
    TouchpadZoneMapper,
)

__all__ = [
    "CoreGesture",
    "KinematicState",
    "ClassificationResult",
    "KinematicGestureClassifier",
    "LANDMARK_NAMES",
    "OneEuroFilter1D",
    "OneEuroPoint2D",
    "TouchpadZoneMapper",
    "DrawingRecognizer",
    "roman_to_int",
    "SHAPE_LABELS",
    "IS_3D_SHAPES",
]
