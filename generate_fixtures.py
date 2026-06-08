import json
from app.schemas.pathology_input import (
    PathologyInput, Sex, BloodGroup, RhFactor, ReactiveStatus, DetectedStatus,
    CBC, IronStudies, HbHPLC, ThyroidPanel, GlucosePanel, LipidProfile, LiverPanel, KidneyPanel,
    InfectionPanel, SemenAnalysis, UrineRoutine
)

def create_amit():
    return PathologyInput(
        patient_id="amit_456",
        partner_id="anjali_123",
        sex=Sex.MALE,
        age=30,
        blood_group=BloodGroup.O,
        rh_factor=RhFactor.POSITIVE,
        esr=10.0,
        vitamin_b12=450.0,
        cbc=CBC(
            rbc=5.2, hemoglobin=15.2, pcv=45.0, mcv=86.0, mch=29.0, mchc=33.0, rdw_cv=13.0, rdw_sd=42.0,
            wbc=7.5, neutrophils_pct=60.0, neutrophils_abs=4.5, lymphocytes_pct=30.0, lymphocytes_abs=2.2,
            monocytes_pct=5.0, monocytes_abs=0.4, eosinophils_pct=4.0, eosinophils_abs=0.3,
            basophils_pct=1.0, basophils_abs=0.1, immature_granulocytes_pct=0.0, immature_granulocytes_abs=0.0,
            nrbc_pct=0.0, nrbc_abs=0.0, platelet_count=320.0, mpv=10.0, pdw=12.0, pct=0.3, p_lcr=20.0
        ),
        iron_studies=IronStudies(
            serum_iron=85.0, tibc=320.0, uibc=235.0, transferrin_saturation=26.5, serum_ferritin=120.0
        ),
        hb_hplc=HbHPLC(
            hba=96.5, hba2=3.2, hbf=0.3, hbs=0.0, hbc=0.0, hbd=0.0, hbe=0.0, total_hb=15.2, unknown_fractions=0.0,
            interpretation="Normal pattern"
        ),
        thyroid=ThyroidPanel(
            tsh=2.0, t3_total=120.0, t4_total=8.0, ft3=3.0, ft4=1.4
        ),
        glucose=GlucosePanel(
            fasting_glucose=90.0, random_glucose=100.0, hba1c=5.2, eag=103.0, abg=100.0
        ),
        lipids=LipidProfile(
            total_cholesterol=180.0, hdl=45.0, ldl=100.0, vldl=35.0, triglycerides=150.0,
            non_hdl=135.0, tc_hdl_ratio=4.0, ldl_hdl_ratio=2.2
        ),
        liver=LiverPanel(
            total_bilirubin=0.8, direct_bilirubin=0.2, indirect_bilirubin=0.6, sgpt_alt=25.0, sgot_ast=22.0
        ),
        kidneys=KidneyPanel(
            creatinine=0.9, bun=14.0, bun_creatinine_ratio=15.5, uric_acid=5.0, urea=30.0, egfr=105.0,
            sodium=140.0, potassium=4.0, chloride=100.0, bicarbonate=24.0
        ),
        infection=InfectionPanel(
            vdrl_result=ReactiveStatus.NON_REACTIVE, hbsag_result=ReactiveStatus.NON_REACTIVE, hbsag_sco=0.1,
            anti_hcv_result=ReactiveStatus.NON_REACTIVE, anti_hcv_sco=0.1,
            hiv_antibody_result=ReactiveStatus.NON_REACTIVE, hiv_p24_result=DetectedStatus.NOT_DETECTED, hiv_combo_sco=0.1,
            rubella_igg=None, rubella_immune=None
        ),
        urine=UrineRoutine(
            colour="Pale Yellow", appearance="Clear", specific_gravity=1.015, ph=6.0,
            protein=False, glucose=False, ketones=False, bilirubin=False, urobilinogen="Normal",
            blood=False, nitrites=False, leukocyte_esterase=False,
            pus_cells_per_hpf="0-1", rbc_per_hpf="0-1", epithelial_cells="Occasional", bacteria=False, yeast=False
        ),
        semen=SemenAnalysis(
            volume=3.5, ph=7.5, viscosity="Normal", liquefaction_time=20.0,
            sperm_concentration=20.0, total_sperm_count=70.0,
            total_motility_pct=27.0, progressive_motility_pct=10.0, non_progressive_motility_pct=17.0,
            immotility_pct=73.0, tmsc=45.0,
            normal_morphology_pct=4.5, head_defects_pct=90.0, midpiece_defects_pct=3.0, tail_defects_pct=2.5,
            vitality_pct=60.0, leucocytes_per_hpf="0-2", round_cells=0.5, agglutination=False,
            interpretation="Asthenozoospermia"
        )
    )

def create_anjali():
    return PathologyInput(
        patient_id="anjali_123",
        partner_id="amit_456",
        sex=Sex.FEMALE,
        age=28,
        blood_group=BloodGroup.B,
        rh_factor=RhFactor.POSITIVE,
        esr=25.0,
        vitamin_b12=190.0,
        cbc=CBC(
            rbc=4.5, hemoglobin=11.5, pcv=35.0, mcv=78.0, mch=25.0, mchc=32.0, rdw_cv=15.0, rdw_sd=48.0,
            wbc=6.2, neutrophils_pct=55.0, neutrophils_abs=3.4, lymphocytes_pct=35.0, lymphocytes_abs=2.2,
            monocytes_pct=6.0, monocytes_abs=0.4, eosinophils_pct=3.0, eosinophils_abs=0.2,
            basophils_pct=1.0, basophils_abs=0.1, immature_granulocytes_pct=0.0, immature_granulocytes_abs=0.0,
            nrbc_pct=0.0, nrbc_abs=0.0, platelet_count=250.0, mpv=10.5, pdw=13.0, pct=0.25, p_lcr=22.0
        ),
        iron_studies=IronStudies(
            serum_iron=65.0, tibc=350.0, uibc=285.0, transferrin_saturation=18.5, serum_ferritin=25.0
        ),
        hb_hplc=HbHPLC(
            hba=97.0, hba2=2.8, hbf=0.2, hbs=0.0, hbc=0.0, hbd=0.0, hbe=0.0, total_hb=11.5, unknown_fractions=0.0,
            interpretation="Normal pattern"
        ),
        thyroid=ThyroidPanel(
            tsh=5.2, t3_total=110.0, t4_total=7.5, ft3=2.8, ft4=1.1
        ),
        glucose=GlucosePanel(
            fasting_glucose=95.0, random_glucose=105.0, hba1c=5.4, eag=108.0, abg=100.0
        ),
        lipids=LipidProfile(
            total_cholesterol=195.0, hdl=55.0, ldl=115.0, vldl=25.0, triglycerides=125.0,
            non_hdl=140.0, tc_hdl_ratio=3.5, ldl_hdl_ratio=2.1
        ),
        liver=LiverPanel(
            total_bilirubin=0.7, direct_bilirubin=0.2, indirect_bilirubin=0.5, sgpt_alt=28.0, sgot_ast=25.0
        ),
        kidneys=KidneyPanel(
            creatinine=0.8, bun=12.0, bun_creatinine_ratio=15.0, uric_acid=4.5, urea=26.0, egfr=110.0,
            sodium=138.0, potassium=4.2, chloride=102.0, bicarbonate=26.0
        ),
        infection=InfectionPanel(
            vdrl_result=ReactiveStatus.NON_REACTIVE, hbsag_result=ReactiveStatus.NON_REACTIVE, hbsag_sco=0.1,
            anti_hcv_result=ReactiveStatus.NON_REACTIVE, anti_hcv_sco=0.1,
            hiv_antibody_result=ReactiveStatus.NON_REACTIVE, hiv_p24_result=DetectedStatus.NOT_DETECTED, hiv_combo_sco=0.1,
            rubella_igg=5.0, rubella_immune=False
        ),
        urine=UrineRoutine(
            colour="Pale Yellow", appearance="Clear", specific_gravity=1.015, ph=6.0,
            protein=False, glucose=False, ketones=False, bilirubin=False, urobilinogen="Normal",
            blood=False, nitrites=False, leukocyte_esterase=False,
            pus_cells_per_hpf="1-2", rbc_per_hpf="0-1", epithelial_cells="Occasional", bacteria=False, yeast=False
        ),
        semen=None
    )

if __name__ == "__main__":
    with open("tests/fixtures/amit_asthenozoospermia.json", "w") as f:
        f.write(create_amit().model_dump_json(indent=2))
        
    with open("tests/fixtures/anjali_hypothyroid.json", "w") as f:
        f.write(create_anjali().model_dump_json(indent=2))
