"""
disease_registry.py v5.0 — 疾病注册表：泛化能力核心模块

功能：
  1. 自动识别疾病类型（神经退行、代谢、自身免疫、癌症等）
  2. 为每种疾病类型返回对应的实验范式（细胞模型、终点指标）
  3. 自动查询 EFO ID
  4. 提供疾病感知的提示词模板

支持的疾病类型：
  neurodegeneration / retinal / metabolic / autoimmune
  cancer / cardiovascular / rare_disease / infectious / default
"""

import re
import json
import urllib.request
import urllib.parse
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────
# 疾病类型定义
# ─────────────────────────────────────────────────────────

DISEASE_KEYWORDS = {
    "neurodegeneration": [
        "alzheimer", "parkinson", "als", "amyotrophic lateral sclerosis",
        "huntington", "frontotemporal", "dementia", "neurodegeneration",
        "multiple system atrophy", "lewy body", "prion",
    ],
    "retinal": [
        "macular degeneration", "amd", "retinitis pigmentosa", "glaucoma",
        "diabetic retinopathy", "retinal dystrophy", "geographic atrophy",
        "stargardt", "usher syndrome", "leber",
    ],
    "metabolic": [
        "diabetes", "obesity", "nafld", "nash", "fatty liver",
        "metabolic syndrome", "hyperlipidemia", "atherosclerosis",
        "insulin resistance", "hyperglycemia",
    ],
    "autoimmune": [
        "multiple sclerosis", "rheumatoid arthritis", "lupus", "sle",
        "crohn", "ulcerative colitis", "psoriasis", "ankylosing spondylitis",
        "myasthenia gravis", "inflammatory bowel", "autoimmune",
    ],
    "cancer": [
        "cancer", "carcinoma", "lymphoma", "leukemia", "melanoma",
        "glioblastoma", "sarcoma", "tumor", "glioma", "myeloma",
        "adenocarcinoma", "oncology",
    ],
    "cardiovascular": [
        "heart failure", "cardiomyopathy", "atrial fibrillation",
        "coronary artery", "hypertension", "cardiac", "myocardial",
        "aortic", "peripheral artery",
    ],
    "rare_disease": [
        "gaucher", "fabry", "niemann-pick", "pompe", "mucopolysaccharidosis",
        "phenylketonuria", "wilson disease", "cystic fibrosis",
        "spinal muscular atrophy", "rare",
    ],
    "infectious": [
        "hiv", "tuberculosis", "malaria", "hepatitis", "influenza",
        "covid", "sars", "bacterial", "viral", "fungal", "infection",
    ],
}

EFO_ID_MAP = {
    # 神经退行性
    "alzheimer's disease": "EFO_0000249",
    "alzheimer disease": "EFO_0000249",
    "parkinson's disease": "EFO_0002508",
    "parkinson disease": "EFO_0002508",
    "amyotrophic lateral sclerosis": "EFO_0000253",
    "huntington's disease": "EFO_0000339",
    # 眼科
    "age-related macular degeneration": "EFO_0001365",
    "dry age-related macular degeneration": "EFO_0001365",
    "geographic atrophy": "EFO_0009903",
    "diabetic retinopathy": "EFO_0001068",
    # 代谢
    "type 2 diabetes": "EFO_0001360",
    "type 2 diabetes mellitus": "EFO_0001360",
    "obesity": "EFO_0001073",
    "non-alcoholic fatty liver disease": "EFO_0004209",
    # 自身免疫
    "multiple sclerosis": "EFO_0003885",
    "rheumatoid arthritis": "EFO_0000685",
    "systemic lupus erythematosus": "EFO_0002690",
    "crohn's disease": "EFO_0000384",
    "ulcerative colitis": "EFO_0000729",
    # 心血管
    "heart failure": "EFO_0003144",
    "hypertension": "EFO_0000537",
    "atrial fibrillation": "EFO_0000275",
}


@dataclass
class AssayParadigm:
    """疾病类型对应的实验方案范式"""
    disease_type: str
    cell_models: list[str]
    primary_endpoints: list[str]
    key_mechanisms: list[str]
    stress_inducers: list[str]
    readout_assays: list[str]
    relevant_drug_classes: list[str]


ASSAY_PARADIGMS = {
    "neurodegeneration": AssayParadigm(
        disease_type="neurodegeneration",
        cell_models=[
            "iPSC-derived neurons", "iPSC-derived astrocytes",
            "SH-SY5Y cells", "primary cortical neurons",
            "brain organoids",
        ],
        primary_endpoints=[
            "neuronal survival (LDH, calcein-AM)",
            "protein aggregation (tau, alpha-synuclein, TDP-43)",
            "mitochondrial membrane potential",
            "lysosomal function and autophagy flux",
            "synaptic density",
        ],
        key_mechanisms=[
            "protein aggregation and clearance",
            "mitochondrial dysfunction",
            "neuroinflammation",
            "autophagy-lysosomal pathway",
            "oxidative stress",
            "ER stress",
        ],
        stress_inducers=[
            "rotenone (mitochondrial stress)",
            "oligomeric Aβ or α-synuclein",
            "okadaic acid (tau phosphorylation)",
            "H2O2 (oxidative stress)",
        ],
        readout_assays=[
            "ThT fluorescence (aggregation)",
            "MitoSOX (mitochondrial ROS)",
            "LC3-GFP puncta (autophagy)",
            "Calcium imaging",
        ],
        relevant_drug_classes=[
            "HDAC inhibitors", "mTOR inhibitors", "proteasome modulators",
            "autophagy enhancers", "mitochondrial protectants",
            "neuroinflammation inhibitors",
        ],
    ),

    "retinal": AssayParadigm(
        disease_type="retinal",
        cell_models=[
            "iPSC-derived RPE cells", "ARPE-19 cells",
            "primary RPE cells", "retinal organoids",
            "photoreceptor cells",
        ],
        primary_endpoints=[
            "RPE cell viability and phagocytic function",
            "transepithelial electrical resistance (TER)",
            "complement deposition (C3b, MAC)",
            "lipofuscin/A2E accumulation",
            "drusen formation markers",
        ],
        key_mechanisms=[
            "oxidative stress and lipid peroxidation",
            "complement dysregulation",
            "NLRP3 inflammasome activation",
            "autophagy impairment",
            "cholesterol/lipid homeostasis",
            "mitochondrial dysfunction",
        ],
        stress_inducers=[
            "H2O2 or TBHP (oxidative stress)",
            "normal human serum (complement source)",
            "A2E + blue light (lipofuscin toxicity)",
            "oxLDL (lipid stress)",
        ],
        readout_assays=[
            "immunofluorescence (C3b, MAC)",
            "high-content imaging (HCS)",
            "ELISA (IL-1β, IL-18)",
            "OCR (mitochondrial function)",
        ],
        relevant_drug_classes=[
            "complement inhibitors", "antioxidants", "NLRP3 inhibitors",
            "autophagy enhancers", "lipid-modulating agents",
        ],
    ),

    "metabolic": AssayParadigm(
        disease_type="metabolic",
        cell_models=[
            "HepG2 hepatocytes", "primary hepatocytes",
            "iPSC-derived hepatocytes", "3T3-L1 adipocytes",
            "pancreatic beta cells (MIN6, EndoC-βH1)",
            "liver organoids",
        ],
        primary_endpoints=[
            "insulin sensitivity (glucose uptake, GLUT4 translocation)",
            "lipid accumulation (oil red O, BODIPY)",
            "mitochondrial fatty acid β-oxidation",
            "hepatic steatosis markers",
            "inflammatory cytokines (TNF-α, IL-6)",
        ],
        key_mechanisms=[
            "insulin signaling (IRS1/PI3K/AKT)",
            "AMPK activation",
            "PPARα/γ pathways",
            "lipid metabolism and β-oxidation",
            "ER stress and UPR",
            "inflammasome activation",
        ],
        stress_inducers=[
            "high glucose (25mM)",
            "palmitate (lipotoxicity)",
            "fructose (metabolic stress)",
            "tunicamycin (ER stress)",
        ],
        readout_assays=[
            "2-NBDG (glucose uptake)",
            "Seahorse (OCR/ECAR)",
            "Oil Red O staining",
            "insulin secretion ELISA",
        ],
        relevant_drug_classes=[
            "PPAR agonists", "AMPK activators", "GLP-1 receptor agonists",
            "SGLT2 inhibitors", "lipid-lowering agents",
            "anti-inflammatory metabolic modulators",
        ],
    ),

    "autoimmune": AssayParadigm(
        disease_type="autoimmune",
        cell_models=[
            "primary T cells", "Jurkat T cells",
            "primary B cells", "macrophages (THP-1, RAW264.7)",
            "dendritic cells", "synoviocytes (RA)",
        ],
        primary_endpoints=[
            "T cell activation and proliferation",
            "cytokine production (IL-17, IFN-γ, TNF-α)",
            "regulatory T cell (Treg) induction",
            "B cell differentiation",
            "macrophage polarization (M1/M2)",
        ],
        key_mechanisms=[
            "JAK-STAT signaling",
            "NF-κB pathway",
            "T cell receptor signaling",
            "inflammasome activation",
            "complement activation",
            "Th17/Treg balance",
        ],
        stress_inducers=[
            "anti-CD3/CD28 (T cell activation)",
            "LPS (innate immune activation)",
            "IFN-γ (M1 polarization)",
            "IL-4/IL-13 (M2 polarization)",
        ],
        readout_assays=[
            "flow cytometry (activation markers)",
            "multiplex ELISA (cytokine panel)",
            "proliferation assay (CFSE)",
            "CXCR3/CCR6 migration",
        ],
        relevant_drug_classes=[
            "JAK inhibitors", "TNF blockers", "IL-17/23 inhibitors",
            "BTK inhibitors", "calcineurin inhibitors",
            "mTOR inhibitors (Treg induction)",
        ],
    ),

    "cancer": AssayParadigm(
        disease_type="cancer",
        cell_models=[
            "patient-derived cancer cell lines",
            "3D tumor spheroids",
            "patient-derived organoids (PDOs)",
            "co-culture with immune cells",
        ],
        primary_endpoints=[
            "cancer cell viability and proliferation",
            "apoptosis induction (Annexin V, caspase)",
            "cell cycle arrest",
            "migration and invasion (Transwell)",
            "immune cell killing (co-culture with NK/T cells)",
        ],
        key_mechanisms=[
            "oncogene addiction (KRAS, EGFR, etc.)",
            "DNA damage response",
            "cell cycle regulation",
            "apoptosis evasion",
            "immune checkpoint",
            "tumor microenvironment",
        ],
        stress_inducers=[
            "hypoxia (1% O2)",
            "nutrient deprivation",
            "standard-of-care drug (as combination partner)",
        ],
        readout_assays=[
            "CellTiter-Glo (viability)",
            "colony formation assay",
            "flow cytometry (cell cycle, apoptosis)",
            "scratch assay (migration)",
        ],
        relevant_drug_classes=[
            "kinase inhibitors", "DNA damage agents",
            "immune checkpoint inhibitors",
            "HDAC inhibitors", "proteasome inhibitors",
            "epigenetic modulators",
        ],
    ),

    "cardiovascular": AssayParadigm(
        disease_type="cardiovascular",
        cell_models=[
            "iPSC-derived cardiomyocytes",
            "primary cardiomyocytes",
            "human umbilical vein endothelial cells (HUVECs)",
            "vascular smooth muscle cells",
            "cardiac organoids",
        ],
        primary_endpoints=[
            "cardiomyocyte contractility and calcium handling",
            "endothelial barrier function",
            "vascular smooth muscle proliferation",
            "ROS production and oxidative damage",
            "lipid accumulation in foam cells",
        ],
        key_mechanisms=[
            "calcium signaling",
            "cardiac fibrosis (TGF-β/SMAD)",
            "endothelial dysfunction",
            "RAAS pathway",
            "oxidative stress",
            "cholesterol metabolism",
        ],
        stress_inducers=[
            "phenylephrine (hypertrophic stress)",
            "H2O2 (oxidative stress)",
            "oxLDL (foam cell formation)",
            "angiotensin II",
        ],
        readout_assays=[
            "calcium imaging (Fluo-4)",
            "TEER measurement",
            "contractility by video microscopy",
            "Seahorse metabolic assay",
        ],
        relevant_drug_classes=[
            "ACE inhibitors", "ARBs", "beta-blockers",
            "statins", "PCSK9 inhibitors",
            "anti-fibrotic agents",
        ],
    ),

    "rare_disease": AssayParadigm(
        disease_type="rare_disease",
        cell_models=[
            "patient-derived iPSC cells",
            "disease-relevant primary cells",
            "CRISPR-corrected isogenic controls",
        ],
        primary_endpoints=[
            "disease-specific biomarker levels",
            "enzyme activity (for enzyme deficiencies)",
            "substrate accumulation",
            "cell viability",
        ],
        key_mechanisms=[
            "lysosomal storage",
            "protein misfolding",
            "metabolic enzyme deficiency",
            "mitochondrial dysfunction",
            "protein trafficking",
        ],
        stress_inducers=[
            "substrate accumulation",
            "proteasome inhibition",
            "lysosomal stress inducers",
        ],
        readout_assays=[
            "enzyme activity assay",
            "substrate quantification (LC-MS)",
            "lysosomal pH measurement",
            "confocal imaging",
        ],
        relevant_drug_classes=[
            "enzyme replacement therapy",
            "substrate reduction therapy",
            "pharmacological chaperones",
            "read-through agents",
        ],
    ),

    "default": AssayParadigm(
        disease_type="default",
        cell_models=[
            "disease-relevant primary cells",
            "iPSC-derived disease-relevant cells",
            "established cell lines",
        ],
        primary_endpoints=[
            "cell viability",
            "disease-specific biomarker",
            "inflammatory markers",
            "oxidative stress",
        ],
        key_mechanisms=[
            "disease-specific pathway",
            "oxidative stress",
            "inflammation",
            "cell death",
        ],
        stress_inducers=["disease-relevant stressor"],
        readout_assays=["viability assay", "ELISA", "flow cytometry"],
        relevant_drug_classes=["disease-specific drug classes"],
    ),
}


class DiseaseRegistry:
    """
    疾病注册表：v5 泛化能力的核心。
    自动识别疾病类型，返回对应的实验范式和提示词模板。
    """

    @staticmethod
    def detect_type(disease_name: str) -> str:
        """根据疾病名称自动识别疾病类型"""
        name_lower = disease_name.lower()
        for dtype, keywords in DISEASE_KEYWORDS.items():
            if any(kw in name_lower for kw in keywords):
                return dtype
        return "default"

    @staticmethod
    def get_efo_id(disease_name: str) -> str:
        """获取疾病 EFO ID（先查本地映射，再调 API）"""
        name_lower = disease_name.lower()

        # 本地精确匹配
        for key, efo_id in EFO_ID_MAP.items():
            if key in name_lower or name_lower in key:
                return efo_id

        # 本地模糊匹配
        for key, efo_id in EFO_ID_MAP.items():
            key_words = set(key.split())
            name_words = set(name_lower.split())
            if len(key_words & name_words) >= 2:
                return efo_id

        # API 查询
        return DiseaseRegistry._search_efo_api(disease_name) or ""

    @staticmethod
    def _search_efo_api(disease_name: str) -> Optional[str]:
        """通过 Open Targets API 搜索 EFO ID"""
        query = """
        query searchDisease($q: String!) {
          search(queryString: $q, entityNames: ["disease"]) {
            hits {
              id
              name
            }
          }
        }
        """
        payload = json.dumps({
            "query": query,
            "variables": {"q": disease_name}
        }).encode("utf-8")

        try:
            req = urllib.request.Request(
                "https://api.platform.opentargets.org/api/v4/graphql",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "RobinLocal/5.0",
                },
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())
            hits = data.get("data", {}).get("search", {}).get("hits", [])
            if hits:
                efo_id = hits[0].get("id", "")
                name = hits[0].get("name", "")
                print(f"  [OT] 自动匹配: {disease_name} → {name} ({efo_id})")
                return efo_id
        except Exception as e:
            print(f"  [OT] EFO 查询失败: {e}")
        return None

    @staticmethod
    def get_assay_paradigm(disease_name: str) -> AssayParadigm:
        """获取疾病对应的实验范式"""
        dtype = DiseaseRegistry.detect_type(disease_name)
        return ASSAY_PARADIGMS.get(dtype, ASSAY_PARADIGMS["default"])

    @staticmethod
    def get_assay_prompt_context(disease_name: str) -> str:
        """
        生成疾病感知的实验方案上下文，
        替代之前硬编码的 AMD 特异性描述。
        """
        paradigm = DiseaseRegistry.get_assay_paradigm(disease_name)
        dtype = DiseaseRegistry.detect_type(disease_name)

        return f"""
疾病类型：{dtype}
推荐细胞模型：{', '.join(paradigm.cell_models[:3])}
核心测量终点：{', '.join(paradigm.primary_endpoints[:3])}
关键致病机制：{', '.join(paradigm.key_mechanisms[:4])}
常用应激诱导剂：{', '.join(paradigm.stress_inducers[:2])}
相关药物类别（用于跨领域搜索参考）：{', '.join(paradigm.relevant_drug_classes[:4])}
"""

    @staticmethod
    def get_cross_domain_directions(disease_name: str) -> list[str]:
        """
        根据疾病类型返回跨领域搜索方向。
        避免只在本疾病领域内搜索。
        """
        dtype = DiseaseRegistry.detect_type(disease_name)
        paradigm = ASSAY_PARADIGMS.get(dtype, ASSAY_PARADIGMS["default"])

        # 针对每个核心机制生成其他疾病领域的搜索方向
        directions = []
        for mechanism in paradigm.key_mechanisms[:3]:
            directions.append(
                f"{mechanism} drug repurposing NOT {disease_name}"
            )
        for drug_class in paradigm.relevant_drug_classes[:2]:
            directions.append(
                f"{drug_class} mechanism {dtype} non-{disease_name.split()[0]}"
            )
        return directions[:5]
