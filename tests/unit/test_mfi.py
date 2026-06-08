from app.schemas.pathology_input import SemenAnalysis
from app.scoring.mfi import compute_mfi

def test_amit_asthenozoospermia_mfi():
    semen = SemenAnalysis(
        volume=3.5,
        ph=7.5,
        viscosity="Normal",
        liquefaction_time=20.0,
        sperm_concentration=20.0,
        total_sperm_count=70.0,
        total_motility_pct=27.0,
        progressive_motility_pct=10.0,
        non_progressive_motility_pct=17.0,
        immotility_pct=73.0,
        tmsc=45.0,
        normal_morphology_pct=4.5,
        head_defects_pct=90.0,
        midpiece_defects_pct=3.0,
        tail_defects_pct=2.5,
        vitality_pct=60.0,
        leucocytes_per_hpf="0-2",
        round_cells=0.5,
        agglutination=False,
        interpretation="Asthenozoospermia"
    )

    mfi = compute_mfi(semen)
    # The MFI formula yields ~66.29 for this data
    assert 65.0 <= mfi <= 70.0
