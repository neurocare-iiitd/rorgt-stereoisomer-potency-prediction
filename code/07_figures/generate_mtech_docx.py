import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

def create_report():
    doc = docx.Document()

    # Page Margins (1 inch all around)
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # Color Palette Definitions
    COLOR_PRIMARY = RGBColor(26, 54, 93)     # Deep Navy
    COLOR_SECONDARY = RGBColor(43, 108, 176) # Slate Blue
    COLOR_DARK = RGBColor(45, 55, 72)        # Charcoal Text
    COLOR_MUTED = RGBColor(113, 128, 150)    # Muted Gray
    HEX_LIGHT_BG = "F7FAFC"
    HEX_BORDER = "CBD5E0"
    HEX_PRIMARY = "1A365D"
    HEX_SECONDARY = "2B6CB0"
    HEX_CALLOUT_BG = "EBF8FF"
    HEX_CALLOUT_BORDER = "3182CE"
    HEX_WARN_BG = "FFF5F5"
    HEX_WARN_BORDER = "E53E3E"

    # Base Normal Style
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = COLOR_DARK
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(6)

    # Helper: Set Cell Shading
    def set_cell_background(cell, hex_color):
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
        cell._tc.get_or_add_tcPr().append(shading)

    # Helper: Set Cell Margins (padding)
    def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
        tcPr = cell._tc.get_or_add_tcPr()
        tcMar = OxmlElement('w:tcMar')
        for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
            node = OxmlElement(f'w:{m}')
            node.set(qn('w:w'), str(val))
            node.set(qn('w:type'), 'dxa')
            tcMar.append(node)
        tcPr.append(tcMar)

    # Helper: Table Borders
    def set_table_borders(table, color="D2D6DC", sz="4", val="single"):
        tblPr = table._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>\n'
            f'  <w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
            f'  <w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
            f'  <w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>\n'
            f'  <w:insideV w:val="none"/>\n'
            f'  <w:left w:val="none"/>\n'
            f'  <w:right w:val="none"/>\n'
            f'</w:tblBorders>'
        )
        tblPr.append(borders)

    # Helper: Add Styled Heading 1
    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(16)
        run.font.bold = True
        run.font.color.rgb = COLOR_PRIMARY
        return p

    # Helper: Add Styled Heading 2
    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = COLOR_SECONDARY
        return p

    # Helper: Add Styled Heading 3
    def add_h3(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(11.5)
        run.font.bold = True
        run.font.color.rgb = COLOR_PRIMARY
        return p

    # Helper: Add Callout Box
    def add_callout(text, title="KEY TAKEAWAY", warn=False):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.cell(0, 0)
        set_cell_background(cell, HEX_WARN_BG if warn else HEX_CALLOUT_BG)
        set_cell_margins(cell, top=140, bottom=140, left=200, right=200)

        # left border thick, others none
        border_color = HEX_WARN_BORDER if warn else HEX_CALLOUT_BORDER
        tcPr = cell._tc.get_or_add_tcPr()
        borders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>\n'
            f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{border_color}"/>\n'
            f'  <w:top w:val="none"/>\n'
            f'  <w:right w:val="none"/>\n'
            f'  <w:bottom w:val="none"/>\n'
            f'</w:tcBorders>'
        )
        tcPr.append(borders)

        cp = cell.paragraphs[0]
        cp.paragraph_format.space_after = Pt(3)
        trun = cp.add_run(f"■ {title}: ")
        trun.font.bold = True
        trun.font.size = Pt(10)
        trun.font.color.rgb = RGBColor(197, 48, 48) if warn else RGBColor(43, 108, 176)

        mrun = cp.add_run(text)
        mrun.font.size = Pt(10)
        mrun.font.italic = True
        mrun.font.color.rgb = COLOR_DARK

        # Spacer after table
        sp = doc.add_paragraph()
        sp.paragraph_format.space_before = Pt(2)
        sp.paragraph_format.space_after = Pt(4)

    # Helper: Add Centered Image with Caption
    def add_image_with_caption(img_path, caption, width=Inches(6.2)):
        if os.path.exists(img_path):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.add_run().add_picture(img_path, width=width)

            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_before = Pt(2)
            cp.paragraph_format.space_after = Pt(10)
            crun = cp.add_run(caption)
            crun.font.size = Pt(9.5)
            crun.font.italic = True
            crun.font.color.rgb = COLOR_MUTED
        else:
            p = doc.add_paragraph()
            run = p.add_run(f"[IMAGE NOT FOUND: {img_path}]")
            run.font.color.rgb = RGBColor(200, 0, 0)

    # -------------------------------------------------------------
    # TITLE & HEADER SECTION
    # -------------------------------------------------------------
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(24)
    p_title.paragraph_format.space_after = Pt(4)
    r_title = p_title.add_run("StereoAtlas: Machine Learning Pipeline for Stereoisomer Bioactivity and Selectivity Prediction on ROR-γ")
    r_title.font.name = 'Calibri'
    r_title.font.size = Pt(22)
    r_title.font.bold = True
    r_title.font.color.rgb = COLOR_PRIMARY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(16)
    r_sub = p_sub.add_run("Comprehensive Technical Progress Report & Experimental Defense Monograph")
    r_sub.font.size = Pt(13)
    r_sub.font.italic = True
    r_sub.font.color.rgb = COLOR_SECONDARY

    # Metadata Box Table
    meta_table = doc.add_table(rows=4, cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        ("Student Researcher:", "Sai Saran (M.Tech Independent Project, IIIT Delhi)"),
        ("Biological Target:", "Nuclear Receptor ROR-γ / RORc (ChEMBL ID: CHEMBL1741186)"),
        ("Dataset Scale:", "1,029 Stereoisomer Pairs | 1,735 Unique Molecules | 825 Core Families"),
        ("Date & Stage:", "October 2026 | Milestone: Steps 0–7 Complete & AD4 Benchmark")
    ]
    for row_idx, (k, v) in enumerate(meta_data):
        c0 = meta_table.cell(row_idx, 0)
        c1 = meta_table.cell(row_idx, 1)
        c0.width = Inches(2.2)
        c1.width = Inches(4.3)
        c0.paragraphs[0].text = k
        c0.paragraphs[0].runs[0].font.bold = True
        c0.paragraphs[0].runs[0].font.size = Pt(10)
        c0.paragraphs[0].runs[0].font.color.rgb = COLOR_PRIMARY
        c1.paragraphs[0].text = v
        c1.paragraphs[0].runs[0].font.size = Pt(10)
        set_cell_background(c0, "EDF2F7")
        set_cell_background(c1, "F7FAFC")
        set_cell_margins(c0, 60, 60, 100, 100)
        set_cell_margins(c1, 60, 60, 100, 100)
    set_table_borders(meta_table, color="CBD5E0", sz="4")

    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # -------------------------------------------------------------
    # 1. EXECUTIVE SUMMARY
    # -------------------------------------------------------------
    add_h1("1. Executive Summary & Core Milestones")
    doc.add_paragraph(
        "This monograph reports the end-to-end development, benchmarking, and mechanistic evaluation of the "
        "StereoAtlas machine learning pipeline targeting the nuclear receptor Retinoic Acid Receptor-Related Orphan "
        "Receptor Gamma (ROR-γ, CHEMBL1741186). The primary goal is to investigate whether computational molecular "
        "representations—specifically 2D chiral fingerprints, 3D conformer descriptors, and physics-based molecular docking—"
        "can accurately predict absolute target bioactivity (pActivity) and stereoisomeric selectivity ratios."
    )
    doc.add_paragraph(
        "The project rigorously benchmarks 1,029 stereoisomer pairs spanning 1,735 unique compounds grouped into 825 chemical "
        "scaffold families. The investigation is partitioned into three distinct mathematical formulations:"
    )

    p_f = doc.add_paragraph()
    p_f.paragraph_format.left_indent = Inches(0.25)
    r = p_f.add_run("1. Formulation A (Absolute Potency Regression): "); r.bold = True
    p_f.add_run("Predicting per-compound affinity pActivity from molecular features. Achieved extraordinary predictive accuracy ")
    r2 = p_f.add_run("Spearman ρ = 0.8122, RMSE = 0.5136 log units "); r2.bold = True
    p_f.add_run("using LightGBM on chiral Morgan fingerprints (F1), successfully reaching the biological assay experimental noise ceiling (~0.50 log units).")

    p_f2 = doc.add_paragraph()
    p_f2.paragraph_format.left_indent = Inches(0.25)
    r = p_f2.add_run("2. Formulation B (Directional Pair-Level ΔpActivity): "); r.bold = True
    p_f2.add_run("Predicting which enantiomer is more active and quantifying signed difference. Revealed a fundamental physical finding: ")
    r2 = p_f2.add_run("all ligand-only fingerprints yield Spearman ρ ≈ 0.00 and sign accuracy ~49.7% (coin toss). "); r2.bold = True
    p_f2.add_run("Because mirror-image enantiomers have identical internal distance matrices in isolation, ligand-only featurizers cannot infer chiral directionality without receptor pocket coordinates.")

    p_f3 = doc.add_paragraph()
    p_f3.paragraph_format.left_indent = Inches(0.25)
    r = p_f3.add_run("3. Formulation C (Pair Selectivity Magnitude Classification): "); r.bold = True
    p_f3.add_run("Predicting whether an activity cliff (fold-difference ≥ 10×) exists using the absolute difference vector |xA − xB|. ")
    r2 = p_f3.add_run("Achieved AUROC = 0.8236 and MCC = 0.4532 "); r2.bold = True
    p_f3.add_run("with XGBoost, demonstrating that localized stereocenter perturbations can reliably triage high-selectivity drug pairs.")

    add_callout(
        "AutoDock4 (AD4-GPU) docking score alone correlates poorly with absolute experimental pActivity (r = -0.167, R² = 0.028, ~3% variance explained). "
        "While rigid docking cannot replace ML for scaffold SAR ranking, it provides the missing asymmetric receptor contact coordinates required to resolve "
        "Formulation B. This directly motivates our next phase: integrating AutoDock Vina and interaction fingerprints into the ML feature space.",
        title="CORE RESEARCH DISCOVERY"
    )

    # -------------------------------------------------------------
    # 2. TARGET & DATASET ARCHITECTURE
    # -------------------------------------------------------------
    add_h1("2. Biological Target & Dataset Architecture")
    doc.add_paragraph(
        "ROR-γ (encoded by RORC) is a key nuclear receptor transcription factor regulating Th17 cell differentiation and interleukin-17 (IL-17) "
        "production. It is a highly pursued therapeutic target for autoimmune disorders including psoriasis, rheumatoid arthritis, ankylosing "
        "spondylitis, and multiple sclerosis. The ligand-binding domain (LBD) contains an induced-fit orthosteric pocket with functional plasticity "
        "surrounding Helix 12."
    )
    doc.add_paragraph(
        "The dataset was curated from ChEMBL SQL bioassay records under target CHEMBL1741186, encompassing 1,029 stereoisomer pairs and 1,735 unique "
        "compounds across 825 scaffold families (771 binary, 25 triplet, and 29 higher-order families up to 6 members). Bioactivity endpoints "
        "(IC50: 652 pairs, Kd: 302 pairs, EC50: 54 pairs, Ki: 16 pairs) were converted to negative logarithmic molar units: "
        "pActivity = -log10(M) = 9 - log10(nM). The experimental potency spans 3.80 to 9.83 log units (mean 7.39 ± 0.85)."
    )

    add_h2("Stereoselectivity Tiers in ROR-γ Pairs")
    doc.add_paragraph(
        "Pairs are categorized into five stereoselectivity tiers based on their experimental fold-difference ratio (larger activity / smaller activity nM):"
    )

    # Table: Tiers
    tier_tbl = doc.add_table(rows=6, cols=5)
    tier_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    t_headers = ["Stereoselectivity Tier", "Fold Difference", "Log₁₀ Fold Range", "Pairs Count", "Dataset Share"]
    for i, h in enumerate(t_headers):
        c = tier_tbl.cell(0, i)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        c.paragraphs[0].runs[0].font.size = Pt(9.5)
        c.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
        set_cell_background(c, HEX_PRIMARY)
        set_cell_margins(c, 80, 80, 100, 100)

    t_rows = [
        ("Extreme Selectivity", "≥ 50×", "≥ 1.699 log units", "118 pairs", "11.5%"),
        ("Strong Selectivity", "10–50×", "1.000 – 1.699 log units", "123 pairs", "12.0%"),
        ("Moderate Selectivity", "5–10×", "0.699 – 1.000 log units", "103 pairs", "10.0%"),
        ("Mild Selectivity", "2–5×", "0.301 – 0.699 log units", "290 pairs", "28.2%"),
        ("Equipotent / Unresolved", "< 2×", "< 0.301 log units", "392 pairs", "38.3%")
    ]
    for r_idx, r_vals in enumerate(t_rows, start=1):
        for c_idx, val in enumerate(r_vals):
            c = tier_tbl.cell(r_idx, c_idx)
            c.paragraphs[0].text = val
            c.paragraphs[0].runs[0].font.size = Pt(9.5)
            set_cell_background(c, "F7FAFC" if r_idx % 2 == 1 else "FFFFFF")
            set_cell_margins(c, 60, 60, 100, 100)
    set_table_borders(tier_tbl)

    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_before = Pt(4)
    r = p_note.add_run("Note: "); r.bold = True
    p_note.add_run("634 pairs (61.6%) exhibit ≥ 2× fold difference (binary classification label_fold2), and 241 pairs (23.4%) exhibit high-quality selectivity ≥ 10× (label_fold10). Distribution by stereocenters: n=1 (pure enantiomers): 291 pairs; n=2: 306 pairs; n=3: 277 pairs; n=4: 127 pairs; n≥5: 28 pairs.")

    # -------------------------------------------------------------
    # 3. FEATURIZATION & BENCHMARKING
    # -------------------------------------------------------------
    add_h1("3. Molecular Featurization: Descriptors vs. Fingerprints")
    doc.add_paragraph(
        "A central objective was to address the Chirality Blindness problem. Standard topological 2D Morgan fingerprints (ECFP4 non-chiral) "
        "produce identical bit strings for enantiomers (100% blind rate). To establish the optimal feature representation, we engineered and "
        "benchmarked eight distinct feature blocks spanning 2D graph fingerprints, 2D physicochemical descriptors, and 3D conformer-based representations:"
    )

    # Feature blocks table
    feat_tbl = doc.add_table(rows=9, cols=5)
    feat_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    f_headers = ["Block ID", "Feature Representation", "Dimensions", "Dimensionality Type", "Stereo Blind Rate"]
    for i, h in enumerate(f_headers):
        c = feat_tbl.cell(0, i)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        c.paragraphs[0].runs[0].font.size = Pt(9.5)
        c.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
        set_cell_background(c, HEX_PRIMARY)
        set_cell_margins(c, 80, 80, 100, 100)

    f_rows = [
        ("F1", "RDKit Chiral Fingerprints (ECFP4/6 + FCFP4/6)", "8,192", "2D Topological + CIP Tags", "7.8% (Practical)"),
        ("F2", "USRCAT (Ultrafast Shape Recognition + CREDO)", "60", "3D Shape & Pharmacophore Moments", "0.2%"),
        ("F3", "E3FP (3D Extended Connectivity Fingerprint)", "1,024", "3D Conformer Shells (ETKDGv3)", "0.0%"),
        ("F4", "MAP4C (MinHashed AtomPair Chiral)", "Skipped", "3D Graph Chiral (tmap ARM64 unavail)", "N/A"),
        ("F5", "AtomPair 3D (Spatial Distance Bins from .mol2)", "2,048", "3D Interatomic Pair Distances", "0.2%"),
        ("F6", "RDKit 3D (RDF, WHIM, GETAWAY, AC3D, Shape)", "688", "3D Geometrical / Electronic", "0.0%"),
        ("F7", "Mordred 2D Descriptors (Cleaned, NaN < 5%)", "1,491", "2D Constitutional / Topological", "9.9%"),
        ("F8", "PyDescriptorC* (Top 5,000 variance filtered)", "5,000", "3D Quantum / Grid Surface Densities", "0.0%")
    ]
    for r_idx, r_vals in enumerate(f_rows, start=1):
        for c_idx, val in enumerate(r_vals):
            c = feat_tbl.cell(r_idx, c_idx)
            c.paragraphs[0].text = val
            c.paragraphs[0].runs[0].font.size = Pt(9.5)
            set_cell_background(c, "F7FAFC" if r_idx % 2 == 1 else "FFFFFF")
            set_cell_margins(c, 60, 60, 100, 100)
    set_table_borders(feat_tbl)

    add_h2("Deep-Dive Concept 1: The Distance-Only Trap & The Mirror Test")
    doc.add_paragraph(
        "A critical finding from Step 1 was the 'Distance-Only Trap.' Many algorithms marketed as 3D descriptors (RDF, USRCAT, 3D-AtomPair) "
        "rely on interatomic Euclidean distance matrices: dij = sqrt((xi - xj)² + (yi - yj)² + (zi - zj)²). When an enantiomer is inverted across a "
        "mirror plane (e.g., z → -z), the negative sign is squared away: (-zi - (-zj))² = (zi - zj)². Consequently, every pairwise distance in a pure "
        "enantiomer is mathematically identical to its mirror image. In our explicit Mirror Test (reflecting 3D coordinates), RDF, USRCAT, and AtomPair3D "
        "yielded Tanimoto similarity = 1.000 (100% blind). They are distance-only descriptors incapable of discerning mirror reflection."
    )

    add_h2("Deep-Dive Concept 2: The Conformer Noise Floor")
    doc.add_paragraph(
        "Why then did 3D descriptors exhibit low blind rates (<0.2%) in practice? Our Conformer Noise Floor test uncovered the answer: flexible ligands "
        "contain rotatable single bonds. Independent conformer generation (e.g., ETKDGv3 with Seed 42 vs. Seed 99) produces slightly different rotamers. "
        "For the exact same compound, 3D AtomPair similarity dropped to ~0.73 across random seeds! Thus, ~27% of the apparent difference between stereoisomers "
        "in 3D representations was pure stochastic simulation noise rather than genuine stereochemistry. In contrast, 2D Chiral Morgan fingerprints (F1) "
        "possess zero conformational noise (repeatability = 1.000)."
    )

    add_callout(
        "F1 (2D Chiral Morgan FPs) outperformed all 3D descriptors in machine learning because it eliminated conformer simulation noise while explicitly "
        "encoding Cahn-Ingold-Prelog (R/S) tetrahedral stereocenters into atom hashing environments.",
        title="WHY 2D BEAT 3D"
    )

    # -------------------------------------------------------------
    # 4. AUTODOCK4 BENCHMARK
    # -------------------------------------------------------------
    add_h1("4. Physics-Based Docking Benchmark (AutoDock4 GPU)")
    doc.add_paragraph(
        "To establish a rigorous physical baseline before applying machine learning, AutoDock4-GPU was executed across 1,723 unique compounds against "
        "the ROR-γ ligand-binding domain (PDB ID: 7NPC / 6DOQ). Grid maps covered the canonical orthosteric pocket, and Lamarckian Genetic Algorithm (LGA) "
        "docking was evaluated. Docking scores (kcal/mol) were compared against experimental pActivity."
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/exp_vs_pred_ad4_final.png",
        "Figure 1: Experimental pActivity (-log10 M) versus AutoDock4-GPU docking score (kcal/mol) across n = 1,723 ROR-γ ligands (Pearson r = -0.167, R² = 0.028, Spearman ρ = -0.174)."
    )

    doc.add_paragraph(
        "The empirical docking results demonstrate an extreme lack of rank-order correlation with experimental bioactivity: Pearson r = -0.167, "
        "Spearman ρ = -0.174, and R² = 0.028 (accounting for less than 3% of activity variance). This behavior stems from known physical limitations of "
        "rigid-receptor scoring functions:"
    )
    p_b = doc.add_paragraph()
    p_b.paragraph_format.left_indent = Inches(0.25)
    p_b.add_run("• Rigid Receptor Approximation: ").bold = True
    p_b.add_run("ROR-γ undergoes substantial induced-fit restructuring of Helix 12 and flexible side-chain residues depending on ligand chemotype. A single rigid crystal frame penalizes bulky active ligands.")

    p_b2 = doc.add_paragraph()
    p_b2.paragraph_format.left_indent = Inches(0.25)
    p_b2.add_run("• Scoring Function Approximations: ").bold = True
    p_b2.add_run("Semi-empirical potentials struggle with desolvation entropy, displacement of coordinated water networks, and subtle halogen/polar interactions across 825 distinct scaffold families.")

    p_b3 = doc.add_paragraph()
    p_b3.paragraph_format.left_indent = Inches(0.25)
    p_b3.add_run("• Purpose Mismatch: ").bold = True
    p_b3.add_run("Molecular docking is parameterized for identifying realistic 3D binding poses and discriminating binders from gross non-binders, not for rank-ordering sub-nanomolar affinity variations across structurally diverse chemical series.")

    # -------------------------------------------------------------
    # 5. ML VALIDATION & MODEL ARCHITECTURE
    # -------------------------------------------------------------
    add_h1("5. Machine Learning Architecture & Leak-Free Validation")
    doc.add_paragraph(
        "To prevent data leakage—a widespread failure mode in stereoisomer modeling—we enforced a strict GroupKFold (5-fold) validation scheme "
        "grouped strictly by family_id. If Enantiomer A were placed in training and Enantiomer B in testing, a model would simply memorize the shared "
        "99% chemical core, creating an illusion of high predictive power while failing on unseen scaffolds. Under our scheme, all members of a family "
        "remain together in the same fold; every test prediction is strictly Out-of-Fold (OOF) on completely unseen chemical scaffolds."
    )
    doc.add_paragraph(
        "To ensure statistical robustness and eliminate random partitioning bias, the 5-fold cross-validation was repeated across three independent "
        "random seeds: [42, 17, 91] (totaling 15 evaluated folds). Models benchmarked included LightGBM (LGB), XGBoost (XGB), Random Forest (RF), "
        "ElasticNet, Ridge regression, and naive baselines."
    )

    add_h2("Why LightGBM Won the Benchmark")
    doc.add_paragraph(
        "On our champion feature block (F1 chiral fingerprints, 8,192 dims), LightGBM achieved Spearman ρ = 0.8122 and RMSE = 0.5136, outperforming "
        "XGBoost (ρ = 0.7919) and ElasticNet (ρ = 0.7536). LightGBM's superior performance is attributed to two structural advantages:"
    )
    p_m1 = doc.add_paragraph()
    p_m1.paragraph_format.left_indent = Inches(0.25)
    p_m1.add_run("1. Leaf-Wise Tree Growth: ").bold = True
    p_m1.add_run("While XGBoost grows trees level-wise (symmetrically), LightGBM splits the single leaf with highest loss reduction (best-first). This allows it to construct deep, specialized branches capturing sparse, localized chiral bit interactions without wasting splits on uninformative branches.")

    p_m2 = doc.add_paragraph()
    p_m2.paragraph_format.left_indent = Inches(0.25)
    p_m2.add_run("2. Native Histogram Binning: ").bold = True
    p_m2.add_run("Continuous and binary variables are bucketed into discrete histograms natively, enabling 8× faster split finding on high-dimensional sparse matrices and avoiding RAM bottlenecks.")

    add_h2("Why Expanding Dimensions Further is Counterproductive")
    doc.add_paragraph(
        "A common question is why feature spaces were capped at 8,192 (F1) and 5,000 (F8), rather than expanding to 32,768 or the 108,000 raw PyDescC* columns. "
        "The reason is the Curse of Dimensionality (p >> n): with n = 1,735 compounds, an 8,192-dimensional vector already provides ~5 features per data point. "
        "Furthermore, our empirical benchmark evaluated an 18,503-dimensional all_blocks concatenation; validation accuracy degraded due to feature noise dilution, "
        "confirming that unpruned high dimensionality induces severe variance and spurious correlations."
    )

    # -------------------------------------------------------------
    # 6. RESULTS ACROSS FORMULATIONS A, B, AND C
    # -------------------------------------------------------------
    add_h1("6. Results Across Formulations A, B, and C")

    add_h2("6.1 Formulation A: Absolute Compound Potency Regression")
    doc.add_paragraph(
        "Formulation A models the continuous affinity of individual compounds: y = f(x). Target potency pActivity ranges from 3.80 to 9.83 log units."
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/figures/performance/fig1_pred_vs_obs_FormA.png",
        "Figure 2: Out-of-fold predicted versus experimental pActivity (-log10 M) for Formulation A using LightGBM on F1 chiral fingerprints (GroupKFold-5, 3 seeds, n = 1,729 compounds). Shaded band represents ±0.50 log-unit cross-assay noise ceiling."
    )

    doc.add_paragraph(
        "As displayed in Figure 2, points cluster tightly along the diagonal identity line: Spearman ρ = 0.8122, Pearson r = 0.807, and RMSE = 0.5136 log units "
        "(against naive baseline RMSE = 0.8445). Over 70% of compounds fall within the ±0.50 log-unit shaded band. In public pharmacology repositories "
        "(Landrum & Riniker 2024), measuring the exact same ligand across independent laboratories carries an inherent error of ~0.45–0.50 log units. "
        "An RMSE of 0.514 indicates the model has reached the physical noise ceiling of biological assay data."
    )

    add_h2("6.2 Feature Ablation & Model Comparison")
    doc.add_paragraph(
        "Figures 3 and 4 display the comparative performance across all eight feature blocks and five learning algorithms:"
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/figures/performance/fig5_ablation.png",
        "Figure 3: Feature-block ablation using LightGBM across all individual descriptor blocks. F1 (2D Chiral Morgan FPs) ranks #1, followed by F8 (PyDescC*), F7 (Mordred 2D), and F5 (3D AtomPair)."
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/figures/performance/fig4_model_comparison.png",
        "Figure 4: Algorithmic comparison across all models and feature blocks against the predict-mean baseline (red dashed line) and experimental noise ceiling (grey dotted line)."
    )

    add_h2("6.3 Formulation B: Directional Pair-Level ΔpActivity & The Direction Paradox")
    doc.add_paragraph(
        "Formulation B evaluates direct pair-level regression: Δy = f(xA − xB), assessing whether the model can predict which enantiomer is more active and by how much."
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/figures/performance/fig2_pair_delta_sign_acc.png",
        "Figure 5: Formulation B pair-level evaluation. Panel A: Predicted |Δ pActivity| magnitude versus experimental log10(fold). Panel B: Sign accuracy by subgroup with 95% family bootstrap confidence intervals, hovering at ~50% chance baseline."
    )

    doc.add_paragraph(
        "Across all tested fingerprint and descriptor representations, Formulation B yielded Spearman ρ ≈ 0.00 and sign accuracy ~49.7% (coin toss). "
        "This outcome is a fundamental stereochemical principle: in vacuum, enantiomers A and B possess identical scalar internal distance matrices. "
        "While chiral fingerprints assign different bit IDs to (R) and (S) centers, a statistical learner possesses no spatial coordinates of the asymmetric "
        "protein cavity to discern which bit represents the favored orientation. Pasteur's principle applies: one cannot distinguish a right hand from a left hand "
        "without a chiral reference frame (the asymmetric protein pocket)."
    )

    add_callout(
        "Why can't we simply subtract Formulation A predictions (pred_A − pred_B) to solve Formulation B? "
        "Error propagation: each prediction carries RMSE = 0.514 log units. When subtracting two independent predictions, error variances add up: "
        "sqrt(0.514² + 0.514²) = 0.727 log units! Because stereoselective differences are typically 0.30–0.60 log units, the subtraction noise completely "
        "swamps the biological signal, collapsing sign accuracy to 49.7%.",
        title="THE ERROR PROPAGATION TRAP",
        warn=True
    )

    add_h2("6.4 NEW ANALYSIS: Fold Differences Across Stereoselectivity Classes")
    doc.add_paragraph(
        "To explicitly analyze how experimental and predicted fold differences behave across the predefined stereoselectivity tiers, we generated "
        "a dedicated class-binned comparison graph:"
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/fold_diff_by_stereoselectivity_classes.png",
        "Figure 6: Fold Differences Between Experimental and ML Predicted Values for All Stereoselectivity Classes (n = 1,026 pairs). Panel A displays the scatter binned by the five stereoselectivity classes with class-specific threshold boundaries (2x, 5x, 10x, 50x). Panel B presents the side-by-side boxplot distributions of experimental versus ML predicted fold differences."
    )

    doc.add_paragraph(
        "Figure 6 delivers two profound insights for our research:"
    )
    p_ins1 = doc.add_paragraph()
    p_ins1.paragraph_format.left_indent = Inches(0.25)
    p_ins1.add_run("1. Experimental Segregation vs. ML Compression (Panel B): ").bold = True
    p_ins1.add_run("In the experimental data (blue boxes), fold differences neatly span from < 2× (equipotent) up to > 10,000× (extreme). In contrast, the ML predicted fold differences derived from Formulation A (orange boxes) are heavily compressed between 1× and 3× (0.0 to 0.5 log units) across ALL five tiers. The model does not scale proportionally with extreme activity cliffs.")

    p_ins2 = doc.add_paragraph()
    p_ins2.paragraph_format.left_indent = Inches(0.25)
    p_ins2.add_run("2. Scientific Motivation for Formulation C (Panel A): ").bold = True
    p_ins2.add_run("Panel A demonstrates that attempting to bin subtracted Formulation A values into stereoselectivity classes results in high overlap across tiers. This visual proof confirms why indirect subtraction fails and why direct classification on the differential feature vector |xA − xB| (Formulation C) is mandatory.")

    add_h2("6.5 Formulation C: Pair-Level Selectivity Classification")
    doc.add_paragraph(
        "Formulation C bypasses error propagation by training an XGBoost classifier directly on the absolute feature difference vector |xA − xB|. "
        "When taking |xA − xB|, all common scaffold features cancel out to zero, isolating the localized stereocenter perturbation."
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/figures/performance/fig6_classification.png",
        "Figure 7: Formulation C activity cliff classification using XGBoost on F1 chiral fingerprints. Top panels: ROC curves for fold ≥ 10× (AUROC = 0.824) and fold ≥ 2× (AUROC = 0.745). Bottom panels: Precision-Recall curves versus positive prevalence base-rates, alongside confusion matrices."
    )

    doc.add_paragraph(
        "As displayed in Figure 7, Formulation C reliably predicts activity cliffs: for fold ≥ 10× selectivity, XGBoost achieves AUROC = 0.8236, "
        "AUPRC = 0.5988 (versus random positive base rate of 0.235), and Matthews Correlation Coefficient MCC = 0.4532. This tool enables medicinal chemists "
        "to triage whether a racemic stereoisomer pair warrants expensive chiral separation prior to synthetic investment."
    )

    # -------------------------------------------------------------
    # 7. MASTER EXECUTIVE DASHBOARD
    # -------------------------------------------------------------
    add_h1("7. Master Executive Dashboard (Supervisor Summary)")
    doc.add_paragraph(
        "Figure 8 integrates our primary findings into a 2×3 panel executive dashboard suitable for committee presentations and journal publication:"
    )

    add_image_with_caption(
        "/Users/saisaran/Desktop/M.tech_desc_fp/ML_model/figures/performance/fig9_summary_onepage.png",
        "Figure 8: StereoAtlas One-Page Executive Dashboard summarizing (1) Formulation A scatter, (2) Formulation B sign accuracy, (4) Feature block ablation, (6) Formulation C ROC curves, (7) Tier calibration boxplot, and (Text) core quantitative metrics."
    )

    # -------------------------------------------------------------
    # 8. ROADMAP & NEXT PHASE
    # -------------------------------------------------------------
    add_h1("8. Next Phase: AutoDock Vina & Hybrid ML-Docking Integration")
    doc.add_paragraph(
        "The clear delineation of capabilities and limitations established in this report defines the exact roadmap for our upcoming phase:"
    )

    # Roadmap steps
    road_tbl = doc.add_table(rows=4, cols=3)
    road_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    r_headers = ["Phase & Component", "Current Status", "Objective & Expected Impact"]
    for i, h in enumerate(r_headers):
        c = road_tbl.cell(0, i)
        c.paragraphs[0].text = h
        c.paragraphs[0].runs[0].font.bold = True
        c.paragraphs[0].runs[0].font.size = Pt(9.5)
        c.paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
        set_cell_background(c, HEX_PRIMARY)
        set_cell_margins(c, 80, 80, 100, 100)

    r_rows = [
        ("AutoDock Vina Docking", "In Progress", "Running flexible exhaustiveness (exh=32) docking across 1,735 compounds to compare binding energies and pose stability against AD4-GPU."),
        ("Protein-Ligand Interaction Fingerprints (PLIP)", "Planned", "Extract 1D bit interaction vectors (hydrogen bonds, π-stacking, salt bridges) between docked enantiomers and specific ROR-γ residues (Phe-377, Leu-287, His-479)."),
        ("Hybrid ML-Docking Pipeline", "Next Milestone", "Concatenate ligand F1 chiral fingerprints with asymmetric receptor PLIP interaction bits to resolve Formulation B directionality (expected lift: Spearman ρ from ~0 to 0.4–0.6).")
    ]
    for r_idx, r_vals in enumerate(r_rows, start=1):
        for c_idx, val in enumerate(r_vals):
            c = road_tbl.cell(r_idx, c_idx)
            c.paragraphs[0].text = val
            c.paragraphs[0].runs[0].font.size = Pt(9.5)
            set_cell_background(c, "F7FAFC" if r_idx % 2 == 1 else "FFFFFF")
            set_cell_margins(c, 60, 60, 100, 100)
    set_table_borders(road_tbl)

    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # -------------------------------------------------------------
    # 9. CONCLUSION & DELIVERABLES
    # -------------------------------------------------------------
    add_h1("9. Conclusion & Project Deliverables")
    doc.add_paragraph(
        "In summary, this milestone successfully establishes the foundational computational framework for StereoAtlas on ROR-γ:"
    )
    p_c1 = doc.add_paragraph()
    p_c1.paragraph_format.left_indent = Inches(0.25)
    p_c1.add_run("1. High-Precision Potency Prediction: ").bold = True
    p_c1.add_run("LightGBM on chiral 2D fingerprints provides state-of-the-art pActivity predictions (Spearman ρ = 0.8122, RMSE = 0.5136 log units) reaching biological assay noise limits.")

    p_c2 = doc.add_paragraph()
    p_c2.paragraph_format.left_indent = Inches(0.25)
    p_c2.add_run("2. Activity Cliff Classification: ").bold = True
    p_c2.add_run("Direct differential classification (Formulation C) successfully detects ≥ 10× stereoselective pairs (AUROC = 0.8236, MCC = 0.4532), providing an automated triage tool for chiral drug synthesis.")

    p_c3 = doc.add_paragraph()
    p_c3.paragraph_format.left_indent = Inches(0.25)
    p_c3.add_run("3. Resolution of the Direction Paradox: ").bold = True
    p_c3.add_run("We mathematically and empirically demonstrated why ligand-only representations cannot predict enantiomeric preference (sign accuracy ~49.7%), establishing the theoretical justification for incorporating receptor docking data in Phase 2.")

    add_callout(
        "All data tables, out-of-fold predictions, figures, and code are fully synchronized under /Users/saisaran/Desktop/M.tech_desc_fp/ML_model/. "
        "The generated report is ready for immediate submission to the project supervisor.",
        title="DELIVERABLE STATUS"
    )

    out_docx = '/Users/saisaran/Desktop/StereoAtlas_RORg_MTech_Comprehensive_Progress_Report.docx'
    doc.save(out_docx)
    print("Report generated successfully at:", out_docx)

if __name__ == '__main__':
    create_report()
