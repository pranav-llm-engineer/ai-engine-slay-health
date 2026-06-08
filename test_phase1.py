import asyncio
from app.schemas.pathology_input import (
    PathologyInput, Sex, BloodGroup, RhFactor, CBC, IronStudies, HbHPLC,
    ThyroidPanel, GlucosePanel, LipidProfile, LiverPanel, KidneyPanel,
    InfectionPanel, ReactiveStatus, DetectedStatus, UrineRoutine, SemenAnalysis
)

def test_schema_validation():
    print("Testing PathologyInput schema validation...")
    
    # Create valid mock data for a male patient
    cbc_mock = CBC(
        rbc=5.0, hemoglobin=15.0, pcv=45.0, mcv=90.0, mch=30.0, mchc=33.3,
        rdw_cv=13.0, rdw_sd=40.0, wbc=7.5, neutrophils_pct=60.0, neutrophils_abs=4.5,
        lymphocytes_pct=30.0, lymphocytes_abs=2.25, monocytes_pct=6.0, monocytes_abs=0.45,
        eosinophils_pct=3.0, eosinophils_abs=0.22, basophils_pct=1.0, basophils_abs=0.07,
        immature_granulocytes_pct=0.0, immature_granulocytes_abs=0.0, nrbc_abs=0.0, nrbc_pct=0.0,
        platelet_count=250.0, mpv=10.0, pdw=12.0, pct=0.25, p_lcr=30.0
    )
    
    iron_studies_mock = IronStudies(
        serum_iron=100.0, tibc=300.0, uibc=200.0, transferrin_saturation=33.3, serum_ferritin=150.0
    )
    
    hb_hplc_mock = HbHPLC(
        hba=97.0, hba2=2.5, hbf=0.5, total_hb=15.0, interpretation="Normal Hb pattern"
    )
    
    thyroid_mock = ThyroidPanel(
        tsh=2.0, t3_total=120.0, t4_total=8.0, ft3=3.0, ft4=1.2
    )
    
    glucose_mock = GlucosePanel(
        fasting_glucose=90.0, random_glucose=120.0, hba1c=5.2, eag=103.0, abg=95.0
    )
    
    lipid_mock = LipidProfile(
        total_cholesterol=180.0, hdl=50.0, ldl=100.0, vldl=30.0, triglycerides=150.0,
        non_hdl=130.0, tc_hdl_ratio=3.6, ldl_hdl_ratio=2.0
    )
    
    liver_mock = LiverPanel(
        total_bilirubin=0.8, direct_bilirubin=0.2, indirect_bilirubin=0.6,
        sgpt_alt=25.0, sgot_ast=20.0
    )
    
    kidney_mock = KidneyPanel(
        creatinine=0.9, bun=15.0, bun_creatinine_ratio=16.6, uric_acid=5.0,
        urea=32.0, egfr=100.0, sodium=140.0, potassium=4.0, chloride=100.0, bicarbonate=24.0
    )
    
    infection_mock = InfectionPanel(
        vdrl_result=ReactiveStatus.NON_REACTIVE, hbsag_result=ReactiveStatus.NON_REACTIVE,
        hbsag_sco=0.1, anti_hcv_result=ReactiveStatus.NON_REACTIVE, anti_hcv_sco=0.1,
        hiv_antibody_result=ReactiveStatus.NON_REACTIVE, hiv_p24_result=DetectedStatus.NOT_DETECTED,
        hiv_combo_sco=0.1
    )
    
    urine_mock = UrineRoutine(
        colour="Pale Yellow", appearance="Clear", specific_gravity=1.015, ph=6.0,
        pus_cells_per_hpf="0-2", rbc_per_hpf="0-1", epithelial_cells="Few"
    )
    
    semen_mock = SemenAnalysis(
        volume=3.0, ph=7.5, viscosity="Normal", liquefaction_time=20.0,
        sperm_concentration=60.0, total_sperm_count=180.0, total_motility_pct=60.0,
        progressive_motility_pct=50.0, non_progressive_motility_pct=10.0, immotility_pct=40.0,
        tmsc=90.0, normal_morphology_pct=10.0, head_defects_pct=80.0, midpiece_defects_pct=5.0,
        tail_defects_pct=5.0, vitality_pct=70.0, leucocytes_per_hpf="1-2", round_cells=1.0,
        interpretation="Normozoospermia"
    )
    
    input_data = PathologyInput(
        patient_id="PT12345", partner_id="PT12346", sex=Sex.MALE, age=30,
        blood_group=BloodGroup.O, rh_factor=RhFactor.POSITIVE, esr=10.0, vitamin_b12=500.0,
        cbc=cbc_mock, iron_studies=iron_studies_mock, hb_hplc=hb_hplc_mock,
        thyroid=thyroid_mock, glucose=glucose_mock, lipids=lipid_mock, liver=liver_mock,
        kidneys=kidney_mock, infection=infection_mock, urine=urine_mock, semen=semen_mock
    )
    
    print("Schema instantiated successfully!")
    print(f"Patient ID: {input_data.patient_id}")
    print(f"Sex: {input_data.sex}")
    print(f"Semen Concentration: {input_data.semen.sperm_concentration}")
    
    # Test validation error (Male without semen analysis)
    print("\nTesting validation constraint (Male without semen analysis)...")
    try:
        PathologyInput(
            patient_id="PT12345", partner_id="PT12346", sex=Sex.MALE, age=30,
            blood_group=BloodGroup.O, rh_factor=RhFactor.POSITIVE, esr=10.0, vitamin_b12=500.0,
            cbc=cbc_mock, iron_studies=iron_studies_mock, hb_hplc=hb_hplc_mock,
            thyroid=thyroid_mock, glucose=glucose_mock, lipids=lipid_mock, liver=liver_mock,
            kidneys=kidney_mock, infection=infection_mock, urine=urine_mock, semen=None
        )
        print("Error: Validation should have failed!")
    except ValueError as e:
        print(f"Validation correctly failed: {e}")
        
    print("\nPhase 1 successfully tested.")

if __name__ == "__main__":
    test_schema_validation()
