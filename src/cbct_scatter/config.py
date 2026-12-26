"""Scan settings, in one place, with their published sources. Values without one are marked.

Geometry: Varian TrueBeam, centred ("full-fan") detector, as used in
Eldib, Bayat, Miften, Altunbas (2023), doi:10.1088/2057-1976/acfb8a:
source-axis 100 cm, source-detector 150 cm, 125 kVp, 450 projections over 360 deg.
Detector about 40 x 30 cm, and the same 100/150 cm distances: Yan, Cervino, Jia, Jiang (2012),
doi:10.1088/0031-9155/57/7/2063 (arXiv:1112.0398), who also give 2.7 mm inherent filtration.
Added filter 0.89 mm Ti: Bayat, Ruan, Miften, Altunbas (2023), doi:10.1002/mp.16681.

Simplifications of this project (not in the real machine):
no bow-tie filter, no anti-scatter grid, point source, ideal detector.

Exposure (Stage 5 on): thorax protocol of a TrueBeam, 125 kVp and 270 mAs for a full turn,
table 1 of Arsenault et al. (2025), doi:10.1002/acm2.70060 (only this table was read).
"""
import math

SAD_MM = 1000.0          # source to rotation axis
SDD_MM = 1500.0          # source to detector
KVP = 125.0              # tube voltage
ANODE_ANGLE_DEG = 14.0   # assumed; effect: scripts/stage1_check_anode_angle.py
FILTERS_MM = [("Al", 2.7), ("Ti", 0.89)]  # 2.7 mm: Yan 2012 (aluminium is assumed)
DET_U_MM = 400.0         # detector width (around the patient)
DET_V_MM = 300.0         # detector height (along the axis)
SCAN_MAS = 270.0         # tube current x time for the whole scan, shared evenly by all projections
N_PROJ = 360             # projections over a full turn; our choice (Eldib used 450)


def field_of_view_radius_mm(det_u=DET_U_MM, sad=SAD_MM, sdd=SDD_MM):
    """Largest object radius seen in every projection by a centred detector."""
    return sad * math.sin(math.atan(0.5 * det_u / sdd))
