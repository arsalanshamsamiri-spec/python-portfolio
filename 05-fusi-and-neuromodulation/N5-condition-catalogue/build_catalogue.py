"""N5 condition catalogue for the SONIC-EEG helmet.

Builds conditions.csv / conditions.json (one row per condition x treatment modality)
and a summary matrix figure. All literature values are typed in by hand from the
sources named in each row. Rows whose source was checked by web search during this
sprint are tagged citation_check = "search-verified"; DOIs written from memory are
"doi-from-memory"; where the exact paper was not pinned down the URL is a PubMed
query and the tag is "pubmed-query" (check before quoting).
"""
import csv, json, os, urllib.parse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

OUT = os.path.dirname(os.path.abspath(__file__))


def pm(q):
    return "https://pubmed.ncbi.nlm.nih.gov/?term=" + urllib.parse.quote_plus(q)


def doi(d):
    return "https://doi.org/" + d

# ---------------------------------------------------------------- helmet rules
# 500 kHz, 594 elements, in-brain cap ~1.3 MPa PNP (MI ~1.8); BBB window 0.33-0.57 MPa in situ (Day 15)
FUSI_NOTE = ("fUSI at 500 kHz through adult skull is too coarse (wavelength 3 mm) and too weak; "
             "needs a 2-3 MHz imaging module over the temporal window or microbubble contrast")
DETECT_FEAS = {
    "EEG": "yes",
    "fUSI": "needs change",
    "tABI": "research-stage",
}

# treat_key -> default feasibility for the current helmet
FEAS = {
    "LIFU": "yes",
    "BBB+drug": "yes",
    "BBB+gene": "yes",
    "SDT": "yes",
    "Histotripsy": "needs change",
    "TI": "needs change",
    "tES": "needs change",
    "Closed-loop": "yes",
    "Sensory 40 Hz": "needs change",
    "TTFields": "no",
    "TMS (reference)": "no",
    "Other (reference)": "no",
}
FEAS_NOTE = {
    "Histotripsy": "needs 26 MPa in situ (or ~11 MPa with nanodroplets); Day 17 A08 says elements at 1.0 MPa, borderline hardware",
    "TI": "add 2-4 current-capable stimulation channels to the 14 shell electrodes (~$5-20k)",
    "tES": "add a tACS/tDCS stimulator to the shell electrodes (~$5-20k)",
    "Sensory 40 Hz": "add LED goggles + earphones (~$200)",
    "TTFields": "needs 18 h/day wear and dedicated 200 kHz arrays; a helmet session cannot do it",
    "TMS (reference)": "helmet has no coil; listed as the clinical benchmark the LIFU/TI row tries to copy",
    "Other (reference)": "not a helmet treatment; listed as benchmark or monitoring-only row",
}

rows = []


def add(condition, category, early_biomarker, precursor_state, detect_modality,
        target_name, mni, treat_key, treat_modality, parameters, evidence_level,
        citation, citation_url, citation_check, notes="", feas=None):
    x, y, z = mni if mni else ("", "", "")
    f = feas or FEAS[treat_key]
    n = notes
    if treat_key in FEAS_NOTE and not feas:
        n = (n + " | " if n else "") + "Feasibility: " + FEAS_NOTE[treat_key]
    if "fUSI" in detect_modality:
        n = (n + " | " if n else "") + "fUSI detect: needs change (" + FUSI_NOTE + ")"
    rows.append(dict(
        condition=condition, category=category, early_biomarker=early_biomarker,
        precursor_state=precursor_state, detect_modality=detect_modality,
        target_name=target_name, mni_x=x, mni_y=y, mni_z=z,
        treat_modality=treat_modality, treat_key=treat_key, parameters=parameters,
        evidence_level=evidence_level, citation=citation, citation_url=citation_url,
        citation_check=citation_check, helmet_feasibility=f, notes=n))

# common parameter blocks
HELMET_BBB = ("Helmet plan: 500 kHz, 10 ms bursts at 1 Hz (2% duty), 120 s per spot, in-situ PNP 0.33-0.57 MPa "
              "(MI 0.46-0.8) with IV microbubbles (Definity 4 uL/kg) and cavitation-feedback power control")
LEGON = "Legon 2014: 500 kHz, PRF 1 kHz, 36% duty, 0.5 s bursts, Isppa ~24 W/cm2 free-field (~6 W/cm2 in situ)"
KUBANEK = "Kubanek-lab Diadem-type array (~650 kHz), bilateral, 15-40 min sessions, ~10% duty [exact pressure: see paper]"

# =============================================================== MOOD / PSYCH
add("Major depressive disorder (treatment-resistant)", "Psychiatric",
    "Frontal alpha asymmetry, raised frontal theta; sgACC hyperperfusion (fUSI CBV); reduced DLPFC-sgACC anticorrelation",
    "Subthreshold depression, anhedonia, early-life stress; first episode",
    "EEG + fUSI", "Subgenual/subcallosal cingulate (SCC)", (4, 18, -10), "LIFU",
    "LIFU (inhibitory) bilateral SCC", KUBANEK + "; 40 min single session in RCT",
    "RCT (pilot, n=22)", "Riis et al. 2024, Biol Psychiatry",
    "https://profiles.wustl.edu/en/publications/noninvasive-modulation-of-the-subcallosal-cingulate-and-depressio/",
    "search-verified", "Per-protocol HAM-D6 better than sham at 24 h (d>1); ITT only a trend")
add("Major depressive disorder (treatment-resistant)", "Psychiatric",
    "As above", "As above", "EEG + fUSI", "Left DLPFC (fcMRI-anticorrelated to sgACC)", (-38, 44, 26),
    "TMS (reference)", "SNT/SAINT accelerated iTBS (benchmark)",
    "iTBS 1800 pulses x 10 sessions/day, 50 min apart, 5 days (90 000 pulses), 90% RMT, fcMRI-personalised target",
    "RCT", "Cole et al. 2022, Am J Psychiatry (SNT)", doi("10.1176/appi.ajp.2021.20101429"),
    "search-verified", "Remission 78.6% vs 13.3% sham at 4 weeks (n=29). Helmet analogue = accelerated LIFU/TI on the same personalised target (theoretical)")
add("Major depressive disorder (treatment-resistant)", "Psychiatric",
    "As above", "As above", "EEG", "Left DLPFC", (-38, 44, 26), "tES",
    "tDCS anode F3 / cathode F4", "2 mA, 30 min/day, 10-15 sessions (ELECT-TDCS; Borrione 2024 home tDCS)", "RCT",
    "Woodham et al. 2024, Nat Med (home tDCS)", pm("Woodham 2024 home-based transcranial direct current stimulation depression Nature Medicine"),
    "pubmed-query", "Home tDCS RCT positive; earlier ELECT-TDCS inferior to escitalopram")
add("Major depressive disorder (treatment-resistant)", "Psychiatric",
    "Closed-loop biomarker: patient-specific amygdala gamma / VC-VS LFP", "As above", "EEG",
    "Subcallosal cingulate (EEG-gated)", (4, 18, -10), "Closed-loop",
    "Closed-loop LIFU triggered by EEG/fUSI state (aDBS analogue)",
    "Scangos 2021: biomarker-triggered 6 s VC/VS bursts, 1 mA, 100 Hz (implant). Helmet version: EEG-triggered 30 s LIFU bursts",
    "theoretical", "Scangos et al. 2021, Nat Med", doi("10.1038/s41591-021-01480-w"), "doi-from-memory",
    "Implant n=1 showed rapid remission; noninvasive version untested")
add("Bipolar depression", "Psychiatric",
    "Reduced frontal alpha; circadian sleep-EEG changes; mixed-state hyperarousal", "Cyclothymia, family history + subthreshold mood swings",
    "EEG", "Left DLPFC", (-38, 44, 26), "TMS (reference)", "Accelerated iTBS (benchmark)",
    "SNT-style protocol in bipolar depression open-label", "open-label",
    "Bipolar depression accelerated iTBS (SNT) open-label", pm("accelerated intermittent theta burst bipolar depression open label Stanford neuromodulation"),
    "pubmed-query", "Helmet could try LIFU SCC as in MDD (theoretical)")
add("Obsessive-compulsive disorder", "Psychiatric",
    "Hyperactive OFC-striatal loop (fUSI CBV), raised frontal-midline theta, error-related negativity (ERN) enlarged",
    "Childhood-onset tics/compulsions, subclinical OC symptoms", "EEG + fUSI",
    "Ventral capsule / ventral striatum (VC/VS)", (10, 14, -2), "LIFU", "LIFU VC/VS",
    "Parameter-exploration study (Mahdavi/MGH): 650 kHz class array; RCT NCT06722339 ongoing",
    "pilot", "TUS-OCD trial NCT06722339", "https://clinicaltrials.gov/study/NCT06722339", "search-verified",
    "No efficacy result yet; ERN is a good EEG read-out")
add("Obsessive-compulsive disorder", "Psychiatric", "As above", "As above", "EEG",
    "Medial prefrontal / ACC", (6, 30, 24), "TMS (reference)", "Deep TMS H7 (FDA-cleared 2018)",
    "20 Hz, 2000 pulses/day, 29 sessions, 100% RMT with symptom provocation", "RCT",
    "Carmi et al. 2019, Am J Psychiatry", doi("10.1176/appi.ajp.2019.18101180"), "doi-from-memory",
    "Benchmark; helmet analogue is LIFU dACC or TI (theoretical)")
add("Post-traumatic stress disorder", "Psychiatric",
    "Amygdala hyperactivity (fUSI), reduced frontal alpha, exaggerated P300/startle, REM fragmentation",
    "Acute stress disorder within 1 month of trauma", "EEG + fUSI", "Right amygdala", (24, -2, -20), "LIFU",
    "LIFU amygdala (inhibitory)", "~650 kHz, 10 min, 30 ms pulses PRF 10 Hz class (amygdala TUS studies) [verify]",
    "pilot", "Amygdala LIFU in anxiety/PTSD pilot (Mahdavi 2023; Chou 2024)", pm("low intensity focused ultrasound amygdala anxiety pilot"),
    "pubmed-query", "Target engagement on fMRI shown; clinical effect small n")
add("Generalised anxiety disorder", "Psychiatric",
    "Elevated beta, reduced frontal alpha; amygdala/BNST hyperperfusion", "Subclinical anxiety, behavioural inhibition in childhood",
    "EEG + fUSI", "Right amygdala", (24, -2, -20), "LIFU", "LIFU amygdala",
    "650 kHz, 8x 30 s sonications/session, 3 sessions/week, 3 weeks (open-label) [verify]", "open-label",
    "Mahdavi et al. 2023, J Affect Disord", pm("Mahdavi 2023 focused ultrasound amygdala anxiety"), "pubmed-query",
    "Open-label n~25, anxiety scores fell; needs sham control")
add("Schizophrenia (auditory hallucinations)", "Psychiatric",
    "Reduced auditory mismatch negativity (MMN), reduced 40 Hz ASSR, sleep spindle deficit", "Clinical high risk / prodromal psychosis",
    "EEG", "Left temporoparietal junction", (-54, -36, 18), "tES", "tDCS anode F3-FP1 / cathode left TPJ",
    "2 mA, 20 min, twice daily x 5 days", "RCT", "Brunelin et al. 2012, Am J Psychiatry",
    doi("10.1176/appi.ajp.2012.11071091"), "doi-from-memory", "Mixed replications")
add("Prodromal psychosis (clinical high risk)", "Psychiatric",
    "Reduced MMN amplitude predicts conversion; reduced 40 Hz ASSR; spindle density loss", "Attenuated psychotic symptoms, brief intermittent psychosis",
    "EEG", "Left DLPFC / hippocampus (hyperperfusion in CA1)", (-28, -22, -14), "LIFU",
    "LIFU anterior hippocampus (inhibitory) to damp CA1 hypermetabolism", "No human data; theta-burst TUS 250 kHz 80 s (Zeng 2022 style) proposed",
    "theoretical", "Bodatsch et al. 2011 (MMN predicts conversion); Schobel 2013 (CA1 hypermetabolism)",
    pm("mismatch negativity prediction conversion psychosis clinical high risk"), "pubmed-query",
    "Detection is the strong part; treatment is theoretical")
add("Schizophrenia (negative symptoms)", "Psychiatric",
    "Reduced gamma, reduced frontal perfusion", "Prodromal social withdrawal", "EEG + fUSI",
    "Left DLPFC", (-38, 44, 26), "TMS (reference)", "10 Hz rTMS left DLPFC",
    "10 Hz, 1000-2000 pulses/day, 3 weeks", "RCT", "Lefaucheur et al. 2020, Clin Neurophysiol (guidelines)",
    doi("10.1016/j.clinph.2019.11.002"), "doi-from-memory", "Level B evidence; helmet analogue LIFU/TI theoretical")
add("Substance use disorder (opioids / multiple)", "Psychiatric",
    "Cue-reactivity: NAcc/striatal perfusion rise (fUSI), frontal beta/P300 cue response", "Risky use, early dependence",
    "EEG + fUSI", "Nucleus accumbens (bilateral)", (10, 12, -8), "LIFU", "LIFU NAcc",
    "Exablate 220 kHz, 20 min, low intensity (no heating) [see paper]", "pilot",
    "Mahoney et al. 2023, Front Psychiatry", doi("10.3389/fpsyt.2023.1211566"), "search-verified",
    "Safety + acute craving drop in open-label n=4")
add("Tobacco use disorder", "Psychiatric",
    "Insula/striatal cue reactivity", "Regular smoking", "EEG + fUSI", "Bilateral insula", (36, 16, 2),
    "TMS (reference)", "Deep TMS H4 (FDA-cleared 2020)", "10 Hz, 60 trains, 3 weeks daily + weekly x 3",
    "RCT", "Zangen et al. 2021, World Psychiatry", doi("10.1002/wps.20905"), "doi-from-memory",
    "Benchmark; helmet LIFU insula is theoretical")
add("Alcohol use disorder", "Psychiatric",
    "Elevated resting beta, reduced P300", "Binge drinking in adolescence", "EEG",
    "Nucleus accumbens", (10, 12, -8), "LIFU", "LIFU NAcc", "As Mahoney 2023 protocol", "pilot",
    "Mahoney et al. 2023, Front Psychiatry", doi("10.3389/fpsyt.2023.1211566"), "search-verified", "")
add("Binge-eating / loss-of-control eating", "Psychiatric",
    "NAcc delta-band power rise before binges (responsive DBS biomarker)", "Obesity with loss-of-control eating",
    "EEG", "Nucleus accumbens", (10, 12, -8), "Closed-loop", "Closed-loop LIFU on craving biomarker (aDBS analogue)",
    "Implant: delta-triggered NAcc stimulation (RNS). Helmet: scalp-EEG proxy + LIFU NAcc", "pilot",
    "Shivacharan et al. 2022, Nat Med", doi("10.1038/s41591-022-01941-w"), "doi-from-memory",
    "Implant pilot n=2; scalp EEG likely cannot see NAcc delta (honest gap)")
add("Anorexia nervosa", "Psychiatric",
    "Altered insula/striatal reward perfusion", "Restrictive eating in adolescence", "fUSI",
    "Left DLPFC", (-38, 44, 26), "TMS (reference)", "10 Hz rTMS DLPFC", "20 sessions, 10 Hz", "RCT (small)",
    "Dalton et al. 2018, Lancet Psychiatry", pm("Dalton 2018 rTMS anorexia nervosa randomised"), "pubmed-query",
    "Helmet route unclear; theoretical")
add("ADHD", "Neurodevelopmental",
    "Raised theta/beta ratio (FDA-cleared aid NEBA, weak specificity)", "Early-childhood inattention", "EEG",
    "Right inferior frontal gyrus", (48, 20, 8), "tES", "Anodal tDCS right IFG / DLPFC",
    "1-2 mA, 20 min, 5-15 sessions", "RCT (mixed)", "Westwood et al. 2021 meta-analysis",
    pm("Westwood 2021 transcranial direct current stimulation ADHD meta-analysis"), "pubmed-query",
    "Effects small; eTNS (Monarch) is the FDA-cleared device")
add("Autism spectrum disorder", "Neurodevelopmental",
    "Altered E/I: raised gamma, reduced alpha peak, atypical MMN", "Infant EEG power trajectory changes (6-12 months)",
    "EEG", "Left DLPFC", (-38, 44, 26), "tES", "tDCS/rTMS DLPFC", "1-2 mA, 20 min, 10 sessions", "pilot",
    "ASD tDCS systematic reviews", pm("transcranial direct current stimulation autism systematic review"), "pubmed-query",
    "Evidence weak; do not claim treatment")
add("Tourette syndrome", "Neurodevelopmental",
    "Pre-movement Bereitschaftspotential changes; CM-thalamus low-frequency LFP (implant)", "Childhood tics",
    "EEG", "Centromedian thalamus", (10, -20, 2), "LIFU", "LIFU CM thalamus or SMA",
    "No human LIFU data; DBS benchmark 130 Hz", "theoretical", "Johnson et al. 2020, JNNP (Tourette DBS registry)",
    pm("Tourette deep brain stimulation international registry Johnson 2020"), "pubmed-query",
    "Closed-loop tic-triggered DBS shown in implants (Molina 2018)")

# =============================================================== NEURODEGENERATIVE
AD_BIO = ("EEG slowing (theta/alpha ratio up, alpha peak frequency down), loss of sleep spindles and slow oscillations, "
          "reduced hippocampal/precuneus CBV and cerebrovascular reactivity (fUSI)")
add("Alzheimer's disease", "Neurodegenerative", AD_BIO, "Subjective cognitive decline -> amnestic MCI",
    "EEG + fUSI", "Hippocampus / entorhinal (left)", (-28, -22, -14), "BBB+drug",
    "BBB opening + anti-amyloid antibody (aducanumab/lecanemab)",
    "Exablate 220 kHz, closed-loop cavitation, Definity; monthly x 6 with aducanumab. " + HELMET_BBB,
    "open-label", "Rezai et al. 2025, N Engl J Med (online 2024)", doi("10.1056/NEJMoa2308719"), "search-verified",
    "n=3; amyloid fell ~32% more in treated vs mirror region. Helmet can do the acoustics; drug cost is the limit")
add("Alzheimer's disease", "Neurodegenerative", AD_BIO, "Subjective cognitive decline -> amnestic MCI",
    "EEG + fUSI", "Hippocampus + precuneus + DLPFC (repeated BBB opening, no drug)", (6, -60, 40), "BBB+drug",
    "BBB opening alone (amyloid clearance)", "Lipsman 2018: 220 kHz, 50 ms bursts, cavitation-controlled; 2 sessions 1 month apart",
    "open-label", "Lipsman et al. 2018, Nat Commun", doi("10.1038/s41467-018-04529-6"), "doi-from-memory",
    "Safety shown; small amyloid changes")
add("Alzheimer's disease", "Neurodegenerative", AD_BIO, "MCI", "EEG",
    "Precuneus / default-mode network", (6, -60, 40), "LIFU", "Transcranial pulse stimulation (TPS, shock-wave)",
    "Single 3 us pulses, 0.2-0.25 mJ/mm2, 4-5 Hz, 6000 pulses/session, 6 sessions/2 weeks", "open-label",
    "Beisteiner et al. 2020, Adv Sci", doi("10.1002/advs.201902583"), "search-verified",
    "CE-marked in EU; sham-controlled follow-ups mixed. Helmet uses continuous-wave LIFU, not shock waves")
add("Alzheimer's disease", "Neurodegenerative", AD_BIO, "MCI", "EEG",
    "Whole brain / sensory cortices (40 Hz entrainment)", None, "Sensory 40 Hz",
    "40 Hz light+sound (GENUS) with EEG-confirmed ASSR", "1 h/day, 3-6 months (Cognito HOPE pivotal ongoing)",
    "RCT (phase 2, small)", "Iaccarino et al. 2016, Nature (mouse); Chan et al. 2022, PLoS One (human)",
    doi("10.1038/nature20587"), "doi-from-memory", "Human: less atrophy, better sleep in n~15 per arm")
add("Alzheimer's disease", "Neurodegenerative", AD_BIO, "MCI", "EEG",
    "Precuneus", (6, -60, 40), "tES", "40 Hz tACS (gamma)", "40 Hz, 2-3 mA peak-to-peak, 1 h/day, 4 weeks",
    "RCT (small)", "Benussi et al. 2022 / Sprugnoli 2021 gamma tACS", pm("gamma tACS 40 Hz Alzheimer precuneus randomized"),
    "pubmed-query", "Memory gains in small RCTs")
add("Alzheimer's disease", "Neurodegenerative", AD_BIO, "MCI", "EEG + fUSI",
    "Whole brain (unfocused)", None, "LIFU", "Whole-brain LIPUS (low-intensity pulsed ultrasound)",
    "~0.5 MHz, 32-cycle bursts, PRF 6 kHz, ~5% duty, 20 min x 3/day [verify]", "RCT (pilot)",
    "Shimokawa et al. 2022, Tohoku (LIPUS for AD)", pm("low-intensity pulsed ultrasound Alzheimer Shimokawa randomized"),
    "pubmed-query", "Same frequency as helmet; pilot showed small cognitive benefit trend")
add("Mild cognitive impairment", "Neurodegenerative",
    "Posterior alpha slowing, reduced spindles/slow oscillation coupling, hippocampal hypoperfusion", "Subjective cognitive decline",
    "EEG + fUSI", "Frontal cortex (slow-oscillation up-states)", (10, 30, 55), "Closed-loop",
    "Closed-loop acoustic (auditory click) slow-oscillation enhancement during sleep",
    "50 ms pink-noise clicks phase-locked to SO up-state", "RCT (small)", "Ngo et al. 2013, Neuron",
    doi("10.1016/j.neuron.2013.03.006"), "doi-from-memory", "Helmet EEG + earphones can do this today")
add("Parkinson's disease", "Neurodegenerative",
    "Beta (13-30 Hz) bursts in motor cortex/STN, EEG slowing, reduced nigral perfusion", "REM sleep behaviour disorder (~6%/yr conversion), hyposmia, constipation",
    "EEG", "Globus pallidus internus", (20, -4, -4), "LIFU", "LIFU GPi (excitatory/inhibitory)",
    "Theta-burst or 10 Hz-PRF LIFU, ~250-650 kHz, 80 s-10 min [verify]", "pilot",
    "LIFU GPi/STN in PD pilot studies (2023-2025)", pm("low intensity focused ultrasound globus pallidus Parkinson's disease"),
    "pubmed-query", "Small n; motor change measured by MDS-UPDRS")
add("Parkinson's disease", "Neurodegenerative",
    "Beta bursts (closed-loop control signal)", "RBD", "EEG",
    "Subthalamic nucleus", (12, -13, -6), "Closed-loop", "Adaptive stimulation triggered by beta power (aDBS analogue)",
    "aDBS: stimulation amplitude follows STN beta; FDA approved Feb 2025 (Percept BrainSense). Helmet: beta-gated LIFU/TI",
    "RCT", "ADAPT-PD (Medtronic) 2025; Little et al. 2013, Ann Neurol", doi("10.1002/ana.23951"), "doi-from-memory",
    "Implant evidence strong; scalp-EEG beta is a weaker proxy than STN LFP")
add("Parkinson's disease", "Neurodegenerative", "As above", "RBD", "EEG",
    "Putamen (BBB opening for drug/gene)", (-26, 2, 2), "BBB+gene",
    "BBB opening + GCase enzyme or AAV-GDNF", "Gasca-Salas 2021: Exablate 220 kHz, putamen/SN, microbubbles. " + HELMET_BBB,
    "open-label (phase 1)", "Gasca-Salas et al. 2021, Nat Commun", doi("10.1038/s41467-021-21022-9"), "doi-from-memory",
    "Safety + reversible opening shown; gene delivery is preclinical in primates")
add("Parkinson's disease", "Neurodegenerative", "As above", "RBD", "EEG",
    "Subthalamic nucleus", (12, -13, -6), "TI", "Temporal interference to STN",
    "Carriers ~2 kHz, 2 mA per pair, 130 Hz envelope (Wessel 2023 striatum TI used 20 Hz envelope)", "pilot",
    "Wessel et al. 2023, Nat Neurosci (striatum TI)", pm("Wessel 2023 temporal interference striatum Nature Neuroscience"),
    "pubmed-query", "Deep TI shown in striatum; PD therapy untested")
add("REM sleep behaviour disorder (prodromal synucleinopathy)", "Neurodegenerative",
    "REM without atonia (needs chin EMG), EEG slowing (theta up) predicts conversion", "This is itself the precursor of PD/DLB/MSA",
    "EEG", "", None, "Other (reference)", "Detection/monitoring only (no proven disease-modifying therapy)",
    "Overnight EEG + EMG", "theoretical", "Postuma et al. 2019, Brain", doi("10.1093/brain/awz030"), "doi-from-memory",
    "73.5% phenoconverted by 12 years; helmet value = early warning (EEG detection only; add chin EMG lead)", feas="yes")
add("Dementia with Lewy bodies", "Neurodegenerative",
    "Dominant frequency <8 Hz, high frequency variability, frontal intermittent delta", "RBD, MCI with fluctuations",
    "EEG", "Nucleus basalis of Meynert", (-16, 0, -8), "LIFU", "LIFU nucleus basalis (cholinergic)",
    "No human data; DBS NBM pilots negative-mixed", "theoretical", "Bonanni et al. 2008, Brain (EEG in DLB)",
    pm("Bonanni 2008 EEG markers dementia Lewy bodies"), "pubmed-query", "EEG detection is strong; treatment theoretical")
add("Frontotemporal dementia", "Neurodegenerative",
    "Frontal hypoperfusion (fUSI), relatively normal EEG early", "Behavioural change, C9orf72/GRN carriers",
    "fUSI", "Bilateral DLPFC", (-38, 44, 26), "tES", "tDCS/gamma tACS frontal", "2 mA, 20 min, 10 sessions", "pilot",
    "Benussi et al. 2020, tDCS FTD", pm("Benussi transcranial direct current stimulation frontotemporal dementia"),
    "pubmed-query", "")
add("Huntington's disease", "Neurodegenerative",
    "Caudate atrophy/hypoperfusion, reduced alpha, raised delta", "CAG-expansion carriers years before onset",
    "EEG + fUSI", "Caudate (BBB for antisense/AAV)", (12, 10, 10), "BBB+gene",
    "BBB opening for AAV / antisense delivery", HELMET_BBB, "preclinical",
    "FUS-BBB AAV delivery to striatum in rodents/NHP", pm("focused ultrasound blood brain barrier AAV striatum Huntington"),
    "pubmed-query", "AMT-130 currently needs surgery; BBB route preclinical")
add("Multiple system atrophy / PSP", "Neurodegenerative",
    "Autonomic + RBD; EEG slowing; cerebellar/midbrain hypoperfusion", "RBD, isolated autonomic failure",
    "EEG", "Cerebellum (dentate)", (16, -58, -36), "tES", "Cerebellar tDCS/TMS", "2 mA, 20 min, 10 sessions", "pilot",
    "Cerebellar stimulation in atypical parkinsonism", pm("cerebellar transcranial stimulation progressive supranuclear palsy multiple system atrophy"),
    "pubmed-query", "")
add("Amyotrophic lateral sclerosis", "Neurodegenerative",
    "Motor cortex hyperexcitability (short-interval ICI loss, needs TMS); EEG network changes", "Asymptomatic SOD1/C9orf72 carriers",
    "EEG", "Primary motor cortex (hand)", (-37, -21, 58), "BBB+drug", "BBB opening of motor cortex for drug/antibody delivery",
    "Exablate 220 kHz, microbubbles; 2-3 sessions. " + HELMET_BBB, "open-label (phase 1)",
    "Abrahao et al. 2019, Nat Commun", doi("10.1038/s41467-019-12426-9"), "search-verified", "Safety only; no efficacy yet")
add("Multiple sclerosis (fatigue)", "Neuroinflammatory",
    "Delayed evoked potentials, EEG slowing", "Radiologically isolated syndrome", "EEG",
    "Left DLPFC", (-38, 44, 26), "tES", "Remotely supervised tDCS", "1.5-2 mA, 20 min, 20 sessions", "RCT",
    "Charvet et al. 2018, Brain Stimul", pm("Charvet 2018 remotely supervised tDCS multiple sclerosis fatigue"), "pubmed-query",
    "Fatigue improved; disease course unchanged")
add("Essential tremor", "Movement",
    "4-12 Hz tremor-coherent cortical EEG/EMG", "Mild action tremor", "EEG",
    "Ventral intermediate thalamus (VIM)", (14, -18, 2), "LIFU", "LIFU VIM (reversible)",
    "15 s stimulations, 10% duty, <30 stimulations over 90 min (Kubanek array)", "pilot (n=3)",
    "Riis et al. 2024, Brain Stimul", "https://profiles.wustl.edu/en/publications/noninvasive-modulation-of-essential-tremor-with-focused-ultrasoni/",
    "search-verified", "98% and 97% tremor drop in 2 of 3; effect transient. Permanent HIFU thalamotomy is FDA-approved")
add("Essential tremor", "Movement", "Tremor-phase EEG/accelerometer", "Mild action tremor", "EEG",
    "VIM / cerebellothalamic tract", (14, -18, 2), "Closed-loop", "Phase-locked tACS/TI cancelling tremor",
    "tACS at tremor frequency, phase-locked; Cagnan 2017 used phase-locked peripheral stim", "pilot",
    "Cagnan et al. 2017, Brain (phase-locked stimulation)", pm("Cagnan 2017 stimulating at the right time phase-specific deep brain stimulation tremor"),
    "pubmed-query", "")
add("Dystonia", "Movement",
    "Theta-band (4-8 Hz) pallidal/cortical activity", "Focal dystonia (writer's cramp)", "EEG",
    "Globus pallidus internus", (20, -4, -4), "LIFU", "LIFU GPi", "No human data; DBS benchmark 130 Hz GPi",
    "theoretical", "GPi DBS dystonia (Vidailhet 2005, NEJM)", pm("Vidailhet 2005 bilateral pallidal stimulation dystonia NEJM"),
    "pubmed-query", "")

# =============================================================== EPILEPSY
add("Temporal lobe epilepsy (drug-resistant)", "Epilepsy",
    "Interictal spikes, high-frequency oscillations (HFOs), focal theta slowing; ictal hyperperfusion (fUSI)",
    "Febrile seizures, hippocampal sclerosis, first unprovoked seizure", "EEG + fUSI",
    "Hippocampus (seizure focus)", (-28, -22, -14), "LIFU", "LIFU hippocampus (inhibitory)",
    "Stern 2021: ~548 kHz, 500 Hz PRF, 50% duty, 30 s on/off x10 (pre-resection) [verify]", "pilot",
    "Stern et al. 2021, Brain Stimul", "https://doaj.org/article/e9142555e6824b53a5442d6bc25cba2d", "search-verified",
    "Safety in resected tissue; seizure efficacy shown only in small pilots (Lee 2022)")
add("Temporal lobe epilepsy (drug-resistant)", "Epilepsy", "Spike/HFO rate as trigger", "As above", "EEG",
    "Hippocampus", (-28, -22, -14), "Closed-loop", "Responsive LIFU on detected spikes (RNS analogue)",
    "RNS: detection-triggered bursts. Helmet: EEG spike detector -> 30 s LIFU", "theoretical",
    "Morrell 2011, Neurology (RNS pivotal)", pm("Morrell 2011 responsive cortical stimulation pivotal trial"), "pubmed-query",
    "Day 16 sim covers dose to a seizure focus")
add("Temporal lobe epilepsy (drug-resistant)", "Epilepsy", "As above", "As above", "EEG",
    "Hippocampus", (-28, -22, -14), "TI", "TI to hippocampus (reduce epileptiform activity)",
    "Carriers ~1-2 kHz, 2 mA pairs, low-frequency envelope", "pilot",
    "Acerbo et al. 2024 (TI in epilepsy patients with depth electrodes)", pm("Acerbo temporal interference epilepsy"), "pubmed-query", "")
add("Lennox-Gastaut / generalised epilepsy", "Epilepsy",
    "Generalised slow spike-wave (<2.5 Hz), paroxysmal fast activity", "Infantile spasms", "EEG",
    "Centromedian thalamus", (10, -20, 2), "LIFU", "LIFU CM thalamus", "No human data; ESTEL trial uses CM DBS",
    "theoretical", "Dalic et al. 2022, Ann Neurol (ESTEL)", pm("Dalic 2022 ESTEL centromedian thalamus Lennox-Gastaut"),
    "pubmed-query", "")
add("Focal cortical epilepsy", "Epilepsy", "Interictal spikes", "Focal seizures", "EEG",
    "Seizure focus (patient-specific)", None, "tES", "Cathodal tDCS over focus", "1-2 mA, 20-30 min, 5-10 days", "RCT (small)",
    "Yang et al. 2020, Brain Stimul", pm("cathodal tDCS focal epilepsy randomized"), "pubmed-query", "")
add("Hypothalamic hamartoma (gelastic epilepsy)", "Epilepsy", "Gelastic seizures, EEG often non-localising", "Infant laughing spells",
    "EEG", "Hypothalamic hamartoma", (4, -6, -8), "Histotripsy", "Focused ablation (benchmark: MR-guided laser/HIFU)",
    "Lesioning; helmet would need histotripsy power", "open-label", "Hypothalamic hamartoma MR-guided ablation series",
    pm("hypothalamic hamartoma focused ultrasound ablation"), "pubmed-query", "")

# =============================================================== TUMOURS
add("Glioblastoma", "Neuro-oncology",
    "Focal delta slowing, new-onset seizures, hyperperfusion/neovascular CBV rise (fUSI), tABI conductivity change",
    "Lower-grade glioma (IDH-mutant) progression; enhancing new lesion", "EEG + fUSI + tABI",
    "Tumour + 5 mm margin (patient-specific)", None, "SDT", "Sonodynamic therapy with 5-ALA",
    "Exablate 220 kHz 200-800 J (NCT04559685) or Alpheus diffuse 0.75-1.1 MHz ~550 kPa (MI ~0.6); 5-ALA 10-20 mg/kg 6-9 h before",
    "pilot (phase 0-2)", "Alpheus/Exablate SDT trials (PMC12113153 review)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC12113153/",
    "search-verified", "Randomised phase 2 NCT07225621 enrolling; no survival proof yet")
add("Glioblastoma", "Neuro-oncology", "As above", "As above", "EEG + fUSI + tABI",
    "Peritumoral brain", None, "BBB+drug", "BBB opening + paclitaxel/carboplatin",
    "SonoCloud-9 implant ~1 MHz, 4 min, every 3 weeks; helmet uses 500 kHz external", "open-label (phase 1/2)",
    "Sonabend et al. 2023, Lancet Oncol", doi("10.1016/S1470-2045(23)00112-2"), "search-verified",
    "Paclitaxel brain levels 3.7x higher; implant, not helmet")
add("Glioblastoma", "Neuro-oncology", "As above", "As above", "EEG + fUSI + tABI",
    "Tumour core", None, "Histotripsy", "Histotripsy / nanodroplet histotripsy",
    "Day 17 A08: 3 cm tumour 19 239 spots, 16 min at 10 pulses/spot, skull +5.9 C (sim)", "preclinical",
    "Histotripsy brain tumour preclinical (Sukovich 2018; Gerhardson 2020)", pm("transcranial histotripsy brain tumor preclinical"),
    "pubmed-query", "Borderline hardware; nanodroplets experimental")
add("Glioblastoma", "Neuro-oncology", "As above", "As above", "EEG + fUSI + tABI",
    "Tumour bed (whole supratentorial)", None, "TTFields", "Tumour-treating fields 200 kHz (benchmark)",
    "200 kHz, >=18 h/day, with temozolomide", "RCT", "Stupp et al. 2017, JAMA (EF-14)", doi("10.1001/jama.2017.18718"),
    "doi-from-memory", "OS 20.9 vs 16.0 months")
add("Glioblastoma (immunotherapy)", "Neuro-oncology", "As above", "As above", "EEG + fUSI",
    "Tumour", None, "BBB+drug", "LIFU/BBB to boost immune checkpoint antibody entry and antigen release",
    HELMET_BBB, "preclinical / early phase", "FUS immunomodulation reviews (Sheybani & Price)",
    pm("focused ultrasound immunomodulation glioblastoma Sheybani"), "pubmed-query", "")
add("Low-grade glioma", "Neuro-oncology",
    "Seizures, focal slowing; low CBV (fUSI); slow growth on serial imaging", "Incidental lesion on MRI",
    "EEG + fUSI", "Lesion", None, "Other (reference)", "Surveillance (helmet = early warning of transformation)",
    "Serial EEG/fUSI perfusion every 3-6 months", "theoretical", "Rising CBV predicts malignant transformation (Law 2006)",
    pm("Law 2006 relative cerebral blood volume low grade glioma progression"), "pubmed-query",
    "Perfusion rise is a real MRI biomarker; fUSI version needs imaging module", feas="needs change")
add("Brain metastases (HER2+)", "Neuro-oncology", "Seizures, focal slowing; new hyperperfused lesion", "Systemic cancer",
    "EEG + fUSI", "Metastasis", None, "BBB+drug", "BBB opening + trastuzumab", "Exablate 220 kHz, microbubbles. " + HELMET_BBB,
    "open-label (phase 1)", "Meng et al. 2021, Sci Transl Med", doi("10.1126/scitranslmed.abj4011"), "doi-from-memory", "")
add("Diffuse midline glioma (DIPG)", "Neuro-oncology", "Cranial-nerve signs, gait; pontine CBV change", "None known",
    "fUSI", "Pons", (0, -28, -30), "SDT", "5-ALA SDT / BBB + panobinostat", "Exablate 220 kHz pediatric SDT; neuronavigated 250 kHz BBB (Columbia)",
    "pilot (phase 1)", "FUS Foundation pediatric DIPG reports", "https://www.fusfoundation.org/posts/focused-ultrasound-for-pediatric-brain-cancer-initial-results-presented/",
    "search-verified", "Posterior fossa is hard to reach from a hemisphere reaching 75 deg down; may need lower rim elements")

# =============================================================== VASCULAR / ACUTE
add("Acute ischaemic stroke", "Cerebrovascular",
    "Focal perfusion drop (fUSI, strong use case); EEG pdBSI asymmetry and delta rise within minutes", "TIA, atrial fibrillation, carotid stenosis",
    "EEG + fUSI", "Occluded artery (MCA)", None, "Other (reference)", "Sonothrombolysis (2 MHz TCD + tPA)",
    "CLOTBUST-ER: 2 MHz hands-free, 2 h", "RCT (negative)", "Alexandrov et al. 2019, Lancet Neurol (CLOTBUST-ER)",
    pm("Alexandrov 2019 CLOTBUST-ER sonothrombolysis"), "pubmed-query",
    "Phase 3 showed no benefit; helmet should NOT claim clot busting", feas="no")
add("Stroke recovery (upper limb)", "Cerebrovascular",
    "Interhemispheric imbalance in EEG mu/beta, reduced ipsilesional perfusion", "Acute stroke", "EEG + fUSI",
    "Ipsilesional M1 (hand)", (-37, -21, 58), "tES", "Anodal tDCS ipsilesional M1 + rehab",
    "1-2 mA, 20 min, 10-30 sessions with therapy", "RCT (mixed)", "Lefaucheur et al. 2017, Clin Neurophysiol (tDCS guidelines)",
    doi("10.1016/j.clinph.2016.10.087"), "doi-from-memory", "Vagus nerve stimulation (Vivistim) is the FDA-approved alternative")
add("Post-stroke aphasia", "Cerebrovascular", "Left perisylvian hypoperfusion; reduced language ERPs", "Stroke",
    "EEG + fUSI", "Left inferior frontal / perilesional", (-48, 18, 12), "tES", "Anodal tDCS + speech therapy",
    "1 mA, 20 min, 15 sessions", "RCT", "Fridriksson et al. 2018, JAMA Neurol", doi("10.1001/jamaneurol.2018.2287"),
    "doi-from-memory", "")
add("Hemispatial neglect", "Cerebrovascular", "Right parietal hypoperfusion", "Right-hemisphere stroke", "EEG + fUSI",
    "Left posterior parietal cortex", (-40, -50, 50), "TMS (reference)", "cTBS left PPC", "cTBS 2x/day x 10 days",
    "RCT (small)", "Cazzoli et al. 2012, Brain", pm("Cazzoli 2012 theta burst neglect Brain"), "pubmed-query", "")
add("Intracerebral haemorrhage", "Cerebrovascular", "Sudden focal slowing; fUSI flow void", "Hypertension, amyloid angiopathy",
    "EEG + fUSI", "Clot (patient-specific)", None, "Histotripsy", "Histotripsy clot liquefaction + catheter drain",
    "~250-700 kHz, >20 MPa PNP pulses", "preclinical", "Gerhardson et al. 2020, Neurosurgery (histotripsy ICH)",
    pm("Gerhardson histotripsy intracerebral hemorrhage"), "pubmed-query", "Still needs a drain catheter: not fully noninvasive")
add("Cerebral small vessel disease / vascular cognitive impairment", "Cerebrovascular",
    "Reduced cerebrovascular reactivity (fUSI breath-hold/CO2 test), EEG slowing", "Hypertension, white-matter hyperintensities",
    "EEG + fUSI", "Whole brain", None, "Other (reference)", "Detection/risk monitoring; no neuromodulation therapy proven",
    "fUSI CO2-reactivity test, 5 min", "theoretical", "CVR in small vessel disease (Blair 2016, Sleight 2021)",
    pm("cerebrovascular reactivity small vessel disease review"), "pubmed-query", "Detection only", feas="needs change")
add("Subarachnoid haemorrhage (vasospasm)", "Cerebrovascular", "Rising flow velocity / falling perfusion days 3-14 (TCD/fUSI), EEG alpha variability loss",
    "Aneurysm rupture", "EEG + fUSI", "", None, "Other (reference)", "Monitoring only (triggers angiography)",
    "Continuous EEG (ADR) + Doppler", "open-label", "Continuous EEG predicts delayed ischaemia (Rots 2016)",
    pm("continuous EEG delayed cerebral ischemia subarachnoid hemorrhage alpha delta ratio"), "pubmed-query", "EEG part works now; Doppler part needs imaging module", feas="needs change")

# =============================================================== PAIN / HEADACHE / SENSORY
add("Chronic pain (mixed)", "Pain",
    "Theta-band slowing (thalamocortical dysrhythmia), raised dACC/insula perfusion", "Acute pain persisting >3 months",
    "EEG + fUSI", "Anterior cingulate cortex", (6, 30, 20), "LIFU", "LIFU ACC (inhibitory)",
    KUBANEK + "; two 40 min sessions (active vs sham crossover)", "RCT (crossover, n=20)",
    "Riis et al. 2024, Front Neurosci", "https://profiles.wustl.edu/en/publications/noninvasive-targeted-modulation-of-pain-circuits-with-focused-ult/",
    "search-verified", "60% responders day 1 and day 7 vs 15-20% sham; pain -43% day 1")
add("Chronic pain (mixed)", "Pain", "As above", "As above", "EEG + fUSI", "Anterior insula", (36, 16, 2), "LIFU",
    "LIFU posterior/anterior insula", "In-Legon 2022: 500 kHz insula TUS reduced pain ratings (healthy)", "pilot",
    "In et al. 2024, Pain (insula TUS)", pm("transcranial focused ultrasound insula pain Legon"), "pubmed-query", "")
add("Neuropathic pain", "Pain", "Thalamocortical dysrhythmia (theta up, alpha peak down)", "Diabetic/post-herpetic neuropathy",
    "EEG", "Contralateral M1", (-37, -21, 58), "TMS (reference)", "High-frequency rTMS M1",
    "10-20 Hz, 1500-3000 pulses, 10 sessions", "RCT", "Lefaucheur et al. 2020 (Level A)", doi("10.1016/j.clinph.2019.11.002"),
    "doi-from-memory", "Helmet analogue: tDCS M1 or LIFU thalamus")
add("Fibromyalgia", "Pain", "Raised theta/beta, altered pain ERPs", "Widespread pain, poor sleep", "EEG",
    "Left M1", (-37, -21, 58), "tES", "Anodal tDCS M1", "2 mA, 20 min, 5-10 sessions", "RCT",
    "Fregni et al. 2006, Arthritis Rheum", pm("Fregni 2006 transcranial direct current stimulation fibromyalgia"), "pubmed-query",
    "Level B for tDCS (Lefaucheur 2017)")
add("Migraine", "Pain", "Occipital hyperexcitability, reduced habituation of visual evoked potentials before attacks", "Aura, premonitory symptoms",
    "EEG", "Occipital cortex (V1)", (0, -88, 4), "tES", "Cathodal tDCS occipital",
    "1-2 mA, 20 min, daily prevention", "RCT (small)", "Antal et al. 2011 / sTMS Lipton 2010",
    pm("cathodal tDCS occipital migraine prophylaxis randomized"), "pubmed-query", "Single-pulse TMS is FDA-cleared for aura")
add("Cluster headache", "Pain", "Circadian attack timing; hypothalamic activation", "Episodic cluster", "fUSI",
    "Posterior hypothalamus", (4, -18, -8), "LIFU", "LIFU posterior hypothalamus", "No human data; DBS benchmark",
    "theoretical", "Leone et al. 2001 (hypothalamic DBS)", pm("Leone hypothalamic stimulation cluster headache"), "pubmed-query",
    "Deep midline target; check heating near ventricles")
add("Phantom limb pain", "Pain", "S1 reorganisation (somatosensory evoked potentials)", "Amputation", "EEG",
    "Contralateral S1/M1", (-37, -21, 58), "tES", "Anodal tDCS M1 + mirror therapy", "2 mA, 20 min, 10 sessions",
    "RCT (small)", "Gunduz et al. 2021", pm("tDCS phantom limb pain randomized mirror therapy"), "pubmed-query", "")
add("Chronic tinnitus", "Sensory", "Gamma rise / alpha drop over auditory cortex", "Hearing loss, noise exposure",
    "EEG", "Left auditory cortex (Heschl)", (-48, -20, 8), "tES", "tACS / tRNS auditory cortex",
    "tRNS 1.5 mA, 20 min; or 1 Hz rTMS 2000 pulses x10", "RCT (mixed)", "Langguth et al. 2014 rTMS tinnitus RCT",
    pm("Langguth rTMS tinnitus randomized"), "pubmed-query", "Effects small and variable")

# =============================================================== SLEEP / CONSCIOUSNESS / TRAUMA
add("Disorders of consciousness (MCS / UWS)", "Consciousness",
    "Low EEG complexity, absent P300, low alpha; reduced thalamic perfusion", "Coma after TBI/anoxia", "EEG + fUSI",
    "Central thalamus", (8, -20, 2), "LIFU", "LIFU central thalamus (excitatory)",
    "Monti 2016: 650 kHz, PRF 100 Hz, 0.5 ms pulses (5% duty), 30 s on/30 s off x 10, Ispta 720 mW/cm2", "pilot",
    "Monti et al. 2016, Brain Stimul; Cain et al. 2021/2022", doi("10.1016/j.brs.2016.08.003"), "doi-from-memory",
    "Case + small series; responsiveness rose")
add("Traumatic brain injury / concussion", "Trauma", "EEG slowing, reduced alpha peak, impaired CBF autoregulation (fUSI)",
    "Repeated subconcussive impacts", "EEG + fUSI", "Left DLPFC", (-38, 44, 26), "tES", "tDCS for post-concussion cognition/mood",
    "2 mA, 20 min, 10 sessions", "pilot", "TBI neuromodulation reviews", pm("transcranial direct current stimulation traumatic brain injury randomized"),
    "pubmed-query", "FDA-cleared EEG-based TBI triage exists (BrainScope)")
add("Post-operative delirium", "Acute", "EEG slowing (delta rise, alpha loss) intra/post-op", "Older age, MCI, frailty",
    "EEG", "", None, "Other (reference)", "EEG-guided anaesthesia (avoid burst suppression)", "Processed EEG monitoring during surgery",
    "RCT (mixed)", "ENGAGES 2019 (JAMA, negative); others positive", pm("Wildes 2019 ENGAGES electroencephalography guided anesthetic delirium"),
    "pubmed-query", "Detection-only role", feas="yes")
add("Chronic insomnia", "Sleep", "Raised beta during NREM (hyperarousal), reduced slow-wave activity", "Acute insomnia, anxiety",
    "EEG", "Frontal cortex", (10, 30, 55), "Closed-loop", "Closed-loop auditory slow-wave enhancement / 0.75 Hz tACS",
    "Phase-locked pink-noise clicks or so-tDCS 0.75 Hz", "pilot", "Ngo et al. 2013, Neuron", doi("10.1016/j.neuron.2013.03.006"),
    "doi-from-memory", "Helmet EEG can run this today")
add("Narcolepsy type 1", "Sleep", "Sleep-onset REM periods on EEG", "Excessive daytime sleepiness", "EEG",
    "Lateral hypothalamus", (-8, -10, -10), "LIFU", "LIFU lateral hypothalamus", "No human data", "theoretical",
    "Theoretical (orexin neuron loss; nothing to excite)", pm("narcolepsy neuromodulation hypothalamus"), "pubmed-query",
    "Honest: orexin neurons are lost, so stimulation may not help")
add("Obesity (food craving)", "Metabolic", "NAcc/OFC cue reactivity", "Overweight with craving", "EEG + fUSI",
    "Nucleus accumbens", (10, 12, -8), "LIFU", "LIFU NAcc", "As Mahoney 2023", "theoretical",
    "Extrapolated from Mahoney 2023 and Shivacharan 2022", doi("10.3389/fpsyt.2023.1211566"), "search-verified", "")

# =============================================================== FRONTIER TECHNIQUES
add("Frontier: temporal interference deep stimulation", "Frontier technique",
    "n/a", "n/a", "EEG", "Hippocampus", (-28, -22, -14), "TI", "TI (2 kHz + 2.005 kHz carriers, 5 Hz envelope)",
    "Two pairs, 2 mA each, carriers ~2 kHz, theta-burst envelope, 20 min", "pilot (healthy, RCT-design)",
    "Violante et al. 2023, Nat Neurosci; Grossman et al. 2017, Cell", doi("10.1038/s41593-023-01456-8"), "search-verified",
    "Modulated hippocampal memory activity; focal depth limited by skull current spread")
add("Frontier: connectome/tractography-guided targeting", "Frontier technique", "n/a", "n/a", "EEG + fUSI",
    "Personalised DLPFC spot anticorrelated with sgACC", (-38, 44, 26), "LIFU",
    "Personalised target from patient fMRI/DTI fed to helmet beamformer", "Uses Fox 2012 method; helmet aims via skull map",
    "RCT (for TMS)", "Fox et al. 2012, Biol Psychiatry", doi("10.1016/j.biopsych.2012.04.028"), "doi-from-memory",
    "Helmet cannot do DTI/fMRI itself; needs one MRI scan per patient")
add("Frontier: SAINT-style accelerated protocol for LIFU", "Frontier technique", "n/a", "n/a", "EEG",
    "sgACC / personalised DLPFC", (4, 18, -10), "LIFU", "Accelerated LIFU: 5-10 short sessions/day x 5 days",
    "Proposed: 10 x 80 s theta-burst TUS/day (Zeng 2022 TBS-TUS gives >30 min after-effect), 5 days, Ispta < 720 mW/cm2",
    "theoretical", "Zeng et al. 2022, Ann Neurol (TBS-TUS lasting effects)", pm("Zeng 2022 theta burst transcranial ultrasound motor cortex"),
    "pubmed-query", "Untested; thermal check needed at 10 sessions/day")
add("Frontier: adaptive closed-loop (aDBS-like) helmet", "Frontier technique", "n/a", "n/a", "EEG + fUSI",
    "Any deep target", None, "Closed-loop", "EEG biomarker -> LIFU/TI amplitude controller",
    "Biomarkers: beta bursts (PD), spikes (epilepsy), SO phase (sleep), alpha asymmetry (MDD)", "theoretical",
    "Oehrn et al. 2024, Nat Med (chronic aDBS)", pm("Oehrn 2024 chronic adaptive deep brain stimulation Nature Medicine"),
    "pubmed-query", "Ultrasound EEG artefacts and audible clicks must be handled (QUIET-TUS)")
add("Frontier: BBB-opened AAV gene delivery", "Frontier technique", "n/a", "n/a", "fUSI",
    "Any region", None, "BBB+gene", "FUS-BBB + IV AAV9", HELMET_BBB, "preclinical",
    "Thevenot et al. 2012; NHP studies", pm("focused ultrasound blood brain barrier AAV gene delivery nonhuman primate"),
    "pubmed-query", "")
add("Frontier: acoustically targeted chemogenetics (ATAC)", "Frontier technique", "n/a", "n/a", "fUSI",
    "Hippocampus (mouse)", None, "BBB+gene", "FUS-BBB delivers AAV-DREADD; IV CNO/DCZ later controls circuit",
    "1.5 MHz mouse FUS-BBB + AAV9 hM4Di; CNO i.p.", "preclinical",
    "Szablowski et al. 2018, Nat Biomed Eng", doi("10.1038/s41551-018-0258-2"), "search-verified", "Human use years away")
add("Frontier: ultrasonic drug uncaging", "Frontier technique", "n/a", "n/a", "EEG + fUSI",
    "Any region", None, "LIFU", "Propofol/ketamine nanoemulsions released only at the focus",
    "650 kHz, ~1.5 MPa in rats, 60 s", "preclinical", "Wang, Airan et al. 2018, Neuron",
    doi("10.1016/j.neuron.2018.10.042"), "doi-from-memory", "Low-dose local anaesthetic/ketamine to a circuit, no BBB opening needed")
add("Frontier: sonogenetics", "Frontier technique", "n/a", "n/a", "EEG",
    "Gene-defined cells", None, "LIFU", "Mechanosensitive channels (MscL, TRP-4, Prestin) expressed then activated by US",
    "~0.5-43 MHz in animals", "preclinical", "Ibsen et al. 2015, Nat Commun", doi("10.1038/ncomms9264"), "doi-from-memory", "")
add("Frontier: optogenetics", "Frontier technique", "n/a", "n/a", "", "Retina (clinical); brain needs implant", None,
    "Other (reference)", "Light-gated channels", "Implanted fibre (brain)", "open-label (retina only)",
    "Sahel et al. 2021, Nat Med", doi("10.1038/s41591-021-01351-4"), "doi-from-memory",
    "Brain optogenetics needs implanted light; helmet cannot do it")
add("Frontier: bidirectional BCI", "Frontier technique", "n/a", "n/a", "EEG + fUSI",
    "Motor/speech cortex", (-48, -10, 40), "Other (reference)", "Implanted arrays decode speech at ~60 words/min",
    "Utah arrays, 253 electrodes", "open-label", "Willett et al. 2023, Nature", doi("10.1038/s41586-023-06377-x"),
    "doi-from-memory", "Helmet EEG BCI is far slower; fUSI BCI (Norman 2021, monkeys) needs a skull window")

# ---------------------------------------------------------------- write outputs
cols = ["condition", "category", "early_biomarker", "precursor_state", "detect_modality", "target_name",
        "mni_x", "mni_y", "mni_z", "treat_modality", "parameters", "evidence_level", "citation",
        "citation_url", "helmet_feasibility", "notes", "treat_key", "citation_check"]
for i, r in enumerate(rows):
    r["id"] = i + 1
with open(os.path.join(OUT, "conditions.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id"] + cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in ["id"] + cols})
with open(os.path.join(OUT, "conditions.json"), "w") as f:
    json.dump({"schema_version": 1, "generated": "2026-11-19", "package": "N5-condition-catalogue",
               "helmet": "SONIC-EEG v3.1, 500 kHz, 594 elements, 64-ch EEG",
               "evidence_levels": ["RCT", "open-label", "pilot", "preclinical", "theoretical"],
               "feasibility_levels": ["yes", "needs change", "no"],
               "rows": [{k: r[k] for k in ["id"] + cols} for r in rows]}, f, indent=1)

# ---------------------------------------------------------------- figure
def ev_rank(e):
    e = e.lower()
    if "negative" in e:
        return 1
    if e.startswith("rct"):
        return 5
    if e.startswith("open"):
        return 4
    if e.startswith("pilot"):
        return 3
    if e.startswith("preclin"):
        return 2
    return 1  # theoretical

keys = ["LIFU", "BBB+drug", "BBB+gene", "SDT", "Histotripsy", "TI", "tES", "Closed-loop", "Sensory 40 Hz",
        "TTFields", "TMS (reference)", "Other (reference)"]
conds = []
for r in rows:
    if r["condition"] not in conds:
        conds.append(r["condition"])
M = np.zeros((len(conds), len(keys)))
F = np.full((len(conds), len(keys)), "", dtype=object)
for r in rows:
    i, j = conds.index(r["condition"]), keys.index(r["treat_key"])
    v = ev_rank(r["evidence_level"])
    if v >= M[i, j]:
        M[i, j] = v
        F[i, j] = {"yes": "Y", "needs change": "~", "no": "x"}[r["helmet_feasibility"]]

cmap = ListedColormap(["#f2f2f2", "#d9d9d9", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
norm = BoundaryNorm(np.arange(-0.5, 6.5, 1), cmap.N)
fig, ax = plt.subplots(figsize=(12, 0.27 * len(conds) + 2.2))
ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
for i in range(len(conds)):
    for j in range(len(keys)):
        if F[i, j]:
            ax.text(j, i, F[i, j], ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] >= 4 else "black")
ax.set_xticks(range(len(keys)))
ax.set_xticklabels(keys, rotation=40, ha="right", fontsize=8)
ax.set_yticks(range(len(conds)))
ax.set_yticklabels(conds, fontsize=7)
ax.set_xticks(np.arange(-0.5, len(keys)), minor=True)
ax.set_yticks(np.arange(-0.5, len(conds)), minor=True)
ax.grid(which="minor", color="white", lw=0.8)
ax.tick_params(which="minor", length=0)
from matplotlib.patches import Patch
labels = ["none", "theoretical / negative RCT", "preclinical", "pilot", "open-label", "RCT"]
ax.legend(handles=[Patch(color=cmap(k), label=labels[k]) for k in range(6)], loc="upper left",
          bbox_to_anchor=(1.01, 1), fontsize=8, title="Best evidence")
ax.text(1.02, 0.55, "Cell letter = helmet feasibility\nY = yes now\n~ = needs a change\nx = no",
        transform=ax.transAxes, fontsize=8, va="top")
n_cond = len([c for c in conds if not c.startswith("Frontier")])
ax.set_title(f"SONIC-EEG condition catalogue: {n_cond} conditions + {len(conds) - n_cond} frontier techniques, "
             f"{len(rows)} condition-modality rows", fontsize=11)
ax.set_xlabel("Treatment modality")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "condition_modality_matrix.png"), dpi=200)

# small summary counts figure
from collections import Counter
ev = Counter()
fe = Counter()
for r in rows:
    ev[labels[ev_rank(r["evidence_level"])]] += 1
    fe[r["helmet_feasibility"]] += 1
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
order = labels[1:][::-1]
axs[0].barh(order, [ev[k] for k in order], color=[cmap(labels.index(k)) for k in order])
axs[0].set_xlabel("Number of condition-modality rows")
axs[0].set_title("Best published evidence per row")
fo = ["yes", "needs change", "no"]
axs[1].bar(fo, [fe[k] for k in fo], color=["#2a9d8f", "#e9c46a", "#e76f51"])
axs[1].set_ylabel("Number of rows")
axs[1].set_title("Can the current 500 kHz helmet deliver it?")
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "evidence_feasibility_counts.png"), dpi=200)

# console summary
print("rows", len(rows), "conditions", len(conds), "non-frontier", n_cond)
print("evidence", dict(ev))
print("feasibility", dict(fe))
print("check", Counter(r["citation_check"] for r in rows))
print("rows with MNI", sum(1 for r in rows if r["mni_x"] != ""))
