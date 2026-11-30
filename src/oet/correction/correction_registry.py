"""
Registry for correction classes.
"""

from oet.core.definitions import Correction
from oet.correction.base_correction import BaseCorrection
from oet.correction.xtb_solvation import XtbSolvationCorrection

CORRECTION_CLASSES: dict[Correction, type[BaseCorrection]] = {
    Correction.XTB_SOLVATION: XtbSolvationCorrection,
}
