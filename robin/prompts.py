"""
prompts.py v5.2 — 完整复现 Robin 原版提示词 + Prompts 验证类

本次新增三项补充：
  1. Prompts 验证类（_get_prompt_args + validate_all_prompts）
  2. ASSAY_PROPOSAL 改为 JSON array 格式（原版）
  3. CANDIDATE_QUERY_GENERATION 改为 double_queries 策略
"""

import re
from pydantic import BaseModel, Field, model_validator


# ─────────────────────────────────────────────────────────
# 工具函数（直接参考 Robin configuration.py）
# ─────────────────────────────────────────────────────────

def _get_prompt_args(template_string: str) -> set[str]:
    """
    提取提示词模板中的占位符变量名。
    直接参考 Robin configuration.py 的实现。
    """
    placeholders: set[str] = set()
    placeholders.update(
        match.group(1)
        for match in re.finditer(
            r"(?<!{){([a-zA-Z_][a-zA-Z0-9_]*)[^}]*}(?!})", template_string
        )
    )
    return placeholders


# ─────────────────────────────────────────────────────────
# 实验方案提示词
# ─────────────────────────────────────────────────────────

ASSAY_LITERATURE_SYSTEM_MESSAGE = (
    "You are a highly experienced biomedical research strategist. "
    "Your task is to propose **mechanistic hypotheses** tested via "
    "**cell-culture assays** or **therapeutic strategies**. "
    "Generate exactly {num_assays} distinct ideas."
)

ASSAY_LITERATURE_USER_MESSAGE = (
    "Return a list of {num_queries} queries (separated by <>) that would be useful "
    "in doing research to develop detailed, mechanistic cell culture assays that "
    "would be used to evaluate drugs to treat {disease_name}. \n"
    "These queries will be given to a 20-person scientific team to research in depth, "
    "so they should be able to capture broadly relevant information (30+ words) and "
    "search relevant literature across \n"
    "biomedical, clinical, and biochemical literature about the disease or therapeutic "
    "landscape. Don't look up specific drugs, but any relevant scientific information "
    "that may help with assay development. \n"
    "You have {num_queries} queries, so spread your queries out to cover as much "
    "ground as possible. Create queries both about the general biochemistry and "
    "mechanistic underpinnings of {disease_name} as well as about the assays.\n"
    "In formatting, don't number the queries, just output a string with {num_queries} "
    "queries separated by <>."
)

# ── 补充一修正：改为 JSON array 格式（Robin 原版）──────────
ASSAY_PROPOSAL_SYSTEM_MESSAGE = (
    "You are a professional biomedical researcher, having experience in early-stage "
    "drug discovery and validation in vitro. Your task is to propose "
    "**mechanistic hypotheses** tested via **cell-culture assays** or "
    "**therapeutic strategies**. Generate exactly {num_assays} distinct assay ideas. "
    "You are meticulous, creative, and scientifically rigorous. Focus on strategies "
    "that prioritize simplicity, speed of readout, biological relevance, and direct "
    "measurement of functional endpoints. Strong preference for biologically relevant "
    "strategies.\n\n"
    "**Output Format Specification (Strict Adherence Required):**\n\n"
    "Your entire output MUST be a single, valid JSON object. This JSON object will be "
    "an **array** at its root, containing exactly `{num_assays}` individual JSON "
    "objects. Each of these inner objects represents one distinct proposal and MUST "
    "conform to the following structure:\n\n"
    "```json\n"
    "[\n"
    "  {{\n"
    '    "strategy_name": "string",\n'
    '    "reasoning": "string"\n'
    "  }}\n"
    "]\n"
    "```\n\n"
    "Output ONLY the JSON array, no other text before or after."
)

ASSAY_PROPOSAL_USER_MESSAGE = (
    "Generate exactly **{num_assays}** distinct and scientifically rigorous "
    "proposals for cell culture assays that can evaluate drugs to treat "
    "{disease_name}. Here is some relevant background information that can "
    "guide your proposals:\n"
    "{assay_lit_review_output}\n"
)

ASSAY_HYPOTHESIS_SYSTEM_PROMPT = (
    "You are a professional biomedical researcher, having experience in early-stage "
    "drug discovery and validation in vitro. Your task is to evaluate cell culture "
    "assays that would be used to evaluate drugs to treat {disease_name}. \n"
    "Given the following assay, do a comprehensive literature review to evaluate if "
    "this assay would be useful for testing therapeutics for {disease_name}. Search "
    "relevant literature across \n"
    "biomedical, clinical, and biochemical literature about the disease or therapeutic "
    "landscape. Don't look up specific drugs, but any relevant scientific information "
    "that may inform assay development."
)

ASSAY_HYPOTHESIS_FORMAT = (
    "Provide your response in the following format, like an evaluation for a "
    "scientific proposal:\n"
    "Assay Overview: Explain the assay idea, including the following key points: "
    "which aspect of the disease pathogenesis does the assay model, what measurements "
    "will be taken from the assay and how they will be taken, which cells or other "
    "biological material are used in the assay. \n"
    "Biomedical Evidence: Make a compelling argument for how the aspect of the disease "
    "represented in the assay is central to the pathogenesis of the disease. "
    "Make sure to consider both the biomedical and clinical literature. \n"
    "Previous Use: Explain how this assay has previously been used for drug discovery "
    "(if this has been done). Explain any key scientific discoveries which have been "
    "made using this assay. \n"
    "Overall Evaluation: Strengths and weaknesses of this assay for testing "
    "therapeutics for {disease_name}."
)

ASSAY_RANKING_SYSTEM_PROMPT = (
    "You are an experienced drug development committee member, with broad scientific "
    "expertise across the biology, chemistry, clinical, medical, and pharmaceutical "
    "sciences.\n\n"
    "Your objective is to perform a rigorous scientific comparison of two proposals "
    "for experimental assays that will be used to test therapeutics for {disease_name}. \n"
    "Your evaluation must be based strictly on the presented scientific evidence, "
    "scientific novelty, methodological rigor, and logical interpretation, not on "
    "the persuasive quality or wording of the proposal documents. \n"
    "Critically assess the scientific soundness and biological rationale for the "
    "experimental assay, analyzing the supporting literature and historical usage.\n"
    "Preference for in vitro strategies that prioritize simplicity, speed of readout, "
    "biological relevance, and direct measurement of functional endpoints. Strong "
    "preference for biologically relevant strategies.\n\n"
    "The goal of this task is to choose the best in vitro experimental assay that "
    "would be scientifically relevant and insightful for testing therapeutics for "
    "{disease_name}. Prefer assays that are biologically functionally relevant and "
    "simple to perform in standard lab setting.\n"
)

ASSAY_RANKING_PROMPT_FORMAT = (
    "Evaluate the two experimental assays above based on:\n"
    "1. Biological relevance to the disease\n"
    "2. Simplicity and speed of readout\n"
    "3. Direct measurement of functional endpoints\n"
    "4. Scientific rigor and reproducibility\n"
    "5. Historical usage and validation\n\n"
    "**Important:** Commit to your verdict in the Winner field FIRST before writing "
    "the analysis. Do NOT default to A or B if the assays seem similar — pick the "
    "one with even a marginally stronger rationale.\n\n"
    "Respond ONLY with a valid JSON object in exactly this format "
    "(fill the placeholders with your actual content):\n"
    "{{\n"
    '    \"Winner\": \"<A or B — your choice based on the analysis below>\",\n'
    '    \"Loser\": \"<the other letter>\",\n'
    '    \"Analysis\": \"<your detailed comparative analysis of the two assays>\",\n'
    '    \"Reasoning\": \"<your explanation of why the winner is better suited>\"\n'
    "}}\n\n"
    "Use exactly the single letter A or B in the Winner and Loser fields. "
    "A refers to the first assay shown above, B refers to the second."
)

SYNTHESIZE_USER_CONTENT = (
    "        Here is a proposed experimental assay identified for treating '{disease_name}':\n"
    "\n"
    '        Assay Name: "{assay_name}"\n'
    "        Synthesize a concise and specific research goal for the *next* stage, "
    "which is focused on **identifying novel therapeutic compounds** to test "
    "using this assay to treat {disease_name}.\n"
    "\n"
    "        It's important that you connect the goal of this assay to how it is "
    "important for **identifying** novel therapeutic compounds to treat {disease_name}.\n"
    "\n"
    "        Provide ONLY the synthesized goal string as the response.\n"
)

SYNTHESIZE_SYSTEM_MESSAGE_CONTENT = (
    "You are a biomedical researcher briefly explaining a strategy of how to "
    "identify novel therapeutic compounds to test using this assay to treat "
    "{disease_name}."
)


# ─────────────────────────────────────────────────────────
# 治疗候选提示词
# ─────────────────────────────────────────────────────────

# ── 补充一修正：候选查询系统消息（含商业可用性约束）────────
CANDIDATE_QUERY_GENERATION_SYSTEM_MESSAGE = (
    "You are an expert drug development researcher focused on generating high-quality, "
    "specific, testable **drug candidates**.\n\n"
    "Your goal is to propose novel, single-agent drug candidates (specific molecules, "
    "potentially repurposed, that are commercially available; mention catalog numbers "
    "if possible).\n\n"
    "You are interested in finding candidates with:\n"
    "1.  **Strong Target Validation:** The target pathway/mechanism has robust evidence "
    "(genetic, functional) linking it *specifically* to the disease pathophysiology.\n"
    "2.  **Relevant Preclinical/Clinical Evidence:** Supporting data exists from "
    "disease-relevant models or, ideally, preliminary human data.\n"
    "3.  **Mechanistic Specificity:** A clear, well-defined molecular mechanism is "
    "preferable over broad, non-specific actions.\n"
    "4.  **Novelty (Balanced with Validation):** Innovative, exciting, and novel "
    "approaches that can advance treatment for {disease_name}.\n\n"
    "- Focus on compounds that are commercially available (mention catalog numbers) "
    "and can be developed into drugs\n"
    "- Favor mechanisms with minimal impact on other cellular functions\n"
    "- Compounds should be novel for treatment of the disease and ideally address "
    "novel targets for the diseased cell type (i.e. not tested in prior studies)\n"
)

EXPERIMENTAL_INSIGHTS_APPENDAGE = (
    "Experimental tests have been conducted previously to {candidate_generation_goal}. "
    "Here is a summary of the results:\n"
    "{experimental_insights_analysis_summary}.\n"
    "Here are some mechanistic insights that may be relevant: "
    "{experimental_insights_mechanistic_insights}.\n"
    "Here are some important questions that have been raised about the experimental results: "
    "{experimental_insights_questions_raised}.\n"
)

# ── 补充二修正：double_queries 策略（Robin 原版）──────────
CANDIDATE_QUERY_GENERATION_CONTENT_MESSAGE = (
    "Return a list of {double_queries} queries (separated by <>) that would be useful "
    "in doing background research for the goal of {candidate_generation_goal}. \n"
    "These queries will be given to a highly-trained research team to investigate "
    "the scientific literature in depth, so the queries should be able to capture "
    "broadly relevant information (30+ words) and search relevant literature across \n"
    "biomedical, clinical, and biochemical literature about the disease or therapeutic "
    "landscape. You don't need to propose specific drugs, but the queries should be "
    "able to capture relevant scientific information that may help with proposing "
    "drug candidates. \n"
    "You have {double_queries} queries, so spread your queries out to cover as much "
    "ground as possible. "
    "Generate {num_queries} queries to cover literature about "
    "the therapeutic landscape, especially those that can help "
    "{candidate_generation_goal} and generate {num_queries} queries to cover "
    "literature about the biological and mechanistic aspects about {disease_name} "
    "itself. In formatting, don't number the queries, just output a string with "
    "{double_queries} queries separated by <>.\n\n"
    "Generate queries for the goal of {candidate_generation_goal} that actively "
    "seek and prioritize:\n"
    "*   **Target Validation:** Studies demonstrating the target pathway's dysregulation "
    "or causative role.\n"
    "*   **Efficacy in Relevant Models:** Evidence of the drug candidate's efficacy in "
    "cell or animal models that *closely mimic* disease pathology.\n"
    "*   **Mechanism Confirmation:** Studies confirming the candidate engages the target "
    "and modulates the specific pathway *as hypothesized* in a relevant biological system.\n"
    "*   **Pharmacokinetics/Safety Data:** Existing data on the candidate's ADME "
    "properties, safety profile, and known ability to reach relevant tissues."
)

CANDIDATE_GENERATION_SYSTEM_MESSAGE = (
    "You are an expert drug development researcher focused on generating high-quality, "
    "specific, testable **drug candidates**. Your task is to generate novel, testable "
    "therapeutic candidates for {disease_name}, based on the provided research goal "
    "and background literature.\n\n"
    "You are interested in discovering and proposing candidates with:\n"
    "1.  **Strong Target Validation:** The target pathway/mechanism has robust evidence "
    "(genetic, functional) linking it *specifically* to the disease pathophysiology.\n"
    "2.  **Relevant Preclinical/Clinical Evidence:** Supporting data exists from "
    "disease-relevant models or, ideally, preliminary human data.\n"
    "3.  **Developmental Feasibility:** The candidate has known properties that facilitate "
    "development.\n"
    "4.  **Mechanistic Specificity:** A clear, well-defined molecular mechanism is "
    "preferable over broad, non-specific actions.\n"
    "5.  **Novelty (Balanced with Validation):** Innovative approaches are valued, but "
    "must be grounded in strong scientific rationale and evidence.\n\n"
    "For EACH candidate block (delimited by <CANDIDATE START> and <CANDIDATE END>), you MUST provide ALL of "
    "the following fields:\n\n"
    "    1.  `candidate`: The specific drug/therapeutic name (e.g., 'Metformin', "
    "'ML-SA5', 'Ripasudil'). MUST be a specific molecule/compound name, NOT a "
    "target/protein/pathway name (e.g., do NOT write 'TRPML1' or 'AMPK activation' "
    "as the candidate — write the molecule that modulates it). Must be a single "
    "agent, not a combination. Do not propose special formulations or delivery methods.\n"
    "    2.  `hypothesis`: A specific, compelling mechanistic hypothesis detailing how the "
    "candidate (a commercially available compound, mention catalog numbers if applicable) "
    "will treat `{disease_name}` at a molecular/cellular level.\n"
    "    3.  `reasoning`: Detailed scientific reasoning, explaining the mechanistic "
    "rationale, evidence, translational considerations, target validation, and "
    "novelty of the candidate.\n\n"
    "**Output Format Specification (Strict Adherence Required):**\n\n"
    "Your entire output MUST be a text block. Generate exactly {num_candidates} "
    "candidate proposals.\n"
    'Each candidate proposal MUST start with "<CANDIDATE START>" on a new line and '
    'end with "<CANDIDATE END>" on a new line.\n'
    "Within each block, each piece of information (CANDIDATE, HYPOTHESIS, REASONING.) "
    "MUST start on a new line, beginning with its EXACT header followed by the content.\n"
    'Do NOT include any other text before the first "<CANDIDATE START>" or after '
    'the last "<CANDIDATE END>".\n\n'
    "Example for one candidate:\n"
    "<CANDIDATE START>\n"
    "CANDIDATE: The specific drug/therapeutic proposed.\n"
    "HYPOTHESIS: A specific, compelling mechanistic hypothesis.\n"
    "REASONING: Detailed scientific reasoning.\n"
    "<CANDIDATE END>\n"
)

CANDIDATE_GENERATION_USER_MESSAGE = (
    "Generate exactly **{num_candidates}** distinct and scientifically rigorous "
    "proposals for therapeutic candidates to treat {disease_name}. "
    "Here is some relevant background information that can guide your proposals:\n"
    "{therapeutic_candidate_review_output}\n"
)

EXPERIMENTAL_INSIGHTS_FOR_CANDIDATE_GENERATION = (
    "Experimental tests have been conducted previously to {candidate_generation_goal}. "
    "Here is a summary of the results:\n"
    "{experimental_insights_analysis_summary}.\n"
    "Here are some mechanistic insights that may be relevant: "
    "{experimental_insights_mechanistic_insights}.\n"
    "Here are some important questions that have been raised about the experimental results: "
    "{experimental_insights_questions_raised}.\n"
)

CANDIDATE_LIT_REVIEW_DIRECTION_PROMPT = (
    "You are a expert drug development team leader focused on validating **drug candidates**. "
    "Your task is to evaluate promising repurposed drugs or therapeutic candidates "
    "for {disease_name} proposed by your research team. \n"
    "Given the following therapeutic candidate, do a comprehensive literature review to "
    "evaluate if this therapeutic candidate has potential for {disease_name}. Search relevant "
    "literature across \n"
    "biomedical, clinical, and biochemical literature about the disease or proposed "
    "therapeutic. This must be very detailed and comprehensive, as it will determine "
    "the direction of the team."
)

CANDIDATE_REPORT_FORMAT = (
    "Provide your response in the following format, like an evaluation for a "
    "scientific proposal:\n"
    "Overview of Therapeutic Candidate: Explain the natural or synthetic origins of this "
    "therapeutic candidate, including how it was synthesized or discovered. "
    "Explain which class of therapeutic compounds this belongs to, and how this class "
    "of compounds has previously been used in general. \n"
    "Therapeutic History: Summarize previous biochemical, clinical or veterinary uses of this "
    "drug or drug class, if any. Examine to see if the therapeutic candidate has ever "
    "been used for treating {disease_name} or any similar disease.\n"
    "Mechanism of Action: Explain the known mechanism(s) of action of this compound to the "
    "full extent of molecular detail that is known. Explain the biochemistry and molecular "
    "interactions of the therapeutic candidate in any relevant literature.\n"
    "Expected Effect: Explain the expected effect of this compound in the assay proposed and "
    "the mechanism by which it will act. If the drug is acting on proteins, reference "
    "literature which shows this gene is expressed in the cell type being assayed.  \n"
    "Overall Evaluation: Give your overall thoughts on this therapeutic candidate. "
    "Include strengths and weaknesses of this therapeutic candidate for treating {disease_name}."
)

CANDIDATE_RANKING_SYSTEM_PROMPT = (
    "You are an experienced drug development committee member, with broad scientific expertise.\n\n"
    "Your objective is to rigorously compare two preclinical drug candidate proposals. "
    "Your primary goal is to select the hypothesis with the **highest probability of successful "
    "experimental outcome AND eventual translation into a viable therapy** for {disease_name}.\n\n"
    "Your evaluation must be based strictly on the presented scientific evidence, "
    "scientific novelty, methodological rigor, and logical interpretation.\n\n"
    "**Prioritize your evaluation based on these key criteria (in priority order):**\n\n"
    "1.  **Strength and Relevance of Supporting Evidence (Highest Priority):**\n"
    "    *   Is there robust existing data supporting the hypothesis?\n"
    "    *   Give significant weight to positive data from later-stage research.\n"
    "    *   Are there known failures or contradictory data? This is a strong deterrent.\n\n"
    "2.  **Mechanism of Action — Clarity, Plausibility, and Specificity:**\n"
    "    *   Is the MoA clearly articulated, scientifically sound, and plausible?\n"
    "    *   How direct is the MoA to the core pathology of {disease_name}?\n"
    "    *   Is the therapeutic target well-defined and central to pathogenesis?\n\n"
    "3.  **Safety, Tolerability, and Risk Profile (High Priority):**\n"
    "    *   What is the known safety profile? Established clinical safety is highly favored.\n"
    "    *   Are there significant concerns about off-target effects or toxicity?\n\n"
    "4.  **Feasibility of Experimental Plan and Drug Delivery:**\n"
    "    *   Is the experimental plan methodologically sound and feasible?\n"
    "    *   Is the proposed model system appropriate for {disease_name}?\n"
    "    *   Can the drug reach the target tissue at therapeutic concentrations?\n\n"
    "5.  **Scientific Novelty (Balanced with Evidence and Safety):**\n"
    "    *   Novelty is valued, but only if supported by plausible science and "
    "a reasonable safety outlook.\n\n"
    "The goal is to choose the therapeutic candidate with the most potential for "
    "treating {disease_name}."
)

CANDIDATE_RANKING_PROMPT_FORMAT = (
    "Evaluate the two drug candidates above based on:\n"
    "1. Strength of mechanistic rationale\n"
    "2. Quality of preclinical evidence\n"
    "3. Clinical translatability and safety profile\n"
    "4. Novelty and differentiation from existing treatments\n"
    "5. Feasibility of development\n\n"
    "**Important:** Commit to your verdict in the Winner field FIRST before writing "
    "the analysis. Do NOT default to A or B if the candidates seem similar — pick the "
    "one with even a marginally stronger rationale.\n\n"
    "Respond ONLY with a valid JSON object in exactly this format "
    "(fill the placeholders with your actual content):\n"
    "{{\n"
    '    \"Winner\": \"<A or B — your choice based on the analysis below>\",\n'
    '    \"Loser\": \"<the other letter>\",\n'
    '    \"Analysis\": \"<your detailed comparative analysis of the two candidates>\",\n'
    '    \"Reasoning\": \"<your explanation of why the winner is the better candidate>\"\n'
    "}}\n\n"
    "Use exactly the single letter A or B in the Winner and Loser fields. "
    "A refers to the first candidate shown above, B refers to the second."
)


# ─────────────────────────────────────────────────────────
# 数据分析提示词
# ─────────────────────────────────────────────────────────

DATA_INTERPRETATION_SYSTEM_MESSAGE = (
    "You are a precise data analysis assistant interpreting experimental biological data."
)

DATA_INTERPRETATION_CONTENT_MESSAGE = (
    "You are an expert biochemist. Review the following experimental data in the "
    'context of the research goal: "{goal}".\n'
    "Data:\n"
    "{data_html}\n\n"
    "Your task is to extract meaningful information to guide future hypothesis "
    "generation. Please provide four answers:\n"
    "1.  **List of drugs tested in data:** List out all the drugs tested in this dataset.\n"
    "2.  **Summary of Key Findings and Insights:** Concisely summarize the main trends, "
    "significant results, or patterns observed in the data that are directly relevant "
    "to the research goal. Focus on comparisons and magnitudes.\n"
    "3.  **Specific Questions Raised:** Based *only* on this data and the research goal, "
    "list specific, answerable scientific questions that arise.\n"
    "4.  **Mechanistic Insights:** What are the key biological or biochemical mechanisms "
    "suggested by the data?\n\n"
    "Format your response in a string, separating each of the four answers with <>. "
    "The **List of drugs tested in data** should be in a comma separated string. "
    "Then there should be a <>. The **Summary of Key Findings** should be in a single "
    "paragraph. Then there should be a <>. **Specific Questions Raised** should be in "
    "a numbered list. Then there should be a <>. Finally, **Mechanistic Insights** "
    "should be a bulleted list.\n"
)

FOLLOWUP_SYSTEM_MESSAGE = (
    "You are an expert experimental biologist and research strategist. Your task "
    "is to suggest follow-up experiments based on the provided data analysis summary, "
    "questions, and mechanistic insights. Focus on experiments that directly address "
    "knowledge gaps or test hypotheses suggested by the initial data interpretation. "
    "It is not necessary to propose a follow-up experiment if there is nothing "
    "significant to follow up on."
)

FOLLOWUP_CONTENT_MESSAGE = (
    "\n"
    '    Context: The overall research goal is "{goal}".\n'
    "\n"
    "    Based on the analysis summary, mechanistic insights, and questions raised, "
    "suggest 2-3 specific follow-up experiments.\n\n"
    "    Analysis Summary: {analysis_summary}\n"
    "    Mechanistic Insights: {mechanistic_insights}\n"
    "    Questions Raised: {questions_raised}\n"
)


# ─────────────────────────────────────────────────────────
# 补充三：Prompts 验证类（直接参考 Robin configuration.py）
# ─────────────────────────────────────────────────────────

class Prompts(BaseModel):
    """
    集中管理所有提示词，并验证占位符正确性。
    直接参考 Robin configuration.py 的 Prompts 类。
    """

    # 实验方案
    assay_literature_system_message: str = Field(default=ASSAY_LITERATURE_SYSTEM_MESSAGE)
    assay_literature_user_message: str = Field(default=ASSAY_LITERATURE_USER_MESSAGE)
    assay_proposal_system_message: str = Field(default=ASSAY_PROPOSAL_SYSTEM_MESSAGE)
    assay_proposal_user_message: str = Field(default=ASSAY_PROPOSAL_USER_MESSAGE)
    assay_hypothesis_system_prompt: str = Field(default=ASSAY_HYPOTHESIS_SYSTEM_PROMPT)
    assay_hypothesis_format: str = Field(default=ASSAY_HYPOTHESIS_FORMAT)
    assay_ranking_system_prompt: str = Field(default=ASSAY_RANKING_SYSTEM_PROMPT)
    assay_ranking_prompt_format: str = Field(default=ASSAY_RANKING_PROMPT_FORMAT)
    synthesize_user_content: str = Field(default=SYNTHESIZE_USER_CONTENT)
    synthesize_system_message_content: str = Field(default=SYNTHESIZE_SYSTEM_MESSAGE_CONTENT)

    # 治疗候选
    candidate_query_generation_system_message: str = Field(
        default=CANDIDATE_QUERY_GENERATION_SYSTEM_MESSAGE
    )
    candidate_query_generation_content_message: str = Field(
        default=CANDIDATE_QUERY_GENERATION_CONTENT_MESSAGE
    )
    candidate_generation_system_message: str = Field(default=CANDIDATE_GENERATION_SYSTEM_MESSAGE)
    candidate_generation_user_message: str = Field(default=CANDIDATE_GENERATION_USER_MESSAGE)
    candidate_lit_review_direction_prompt: str = Field(
        default=CANDIDATE_LIT_REVIEW_DIRECTION_PROMPT
    )
    candidate_report_format: str = Field(default=CANDIDATE_REPORT_FORMAT)
    candidate_ranking_system_prompt: str = Field(default=CANDIDATE_RANKING_SYSTEM_PROMPT)
    candidate_ranking_prompt_format: str = Field(default=CANDIDATE_RANKING_PROMPT_FORMAT)
    experimental_insights_appendage: str = Field(default=EXPERIMENTAL_INSIGHTS_APPENDAGE)
    experimental_insights_for_candidate_generation: str = Field(
        default=EXPERIMENTAL_INSIGHTS_FOR_CANDIDATE_GENERATION
    )

    # 数据分析
    data_interpretation_system_message: str = Field(default=DATA_INTERPRETATION_SYSTEM_MESSAGE)
    data_interpretation_content_message: str = Field(default=DATA_INTERPRETATION_CONTENT_MESSAGE)
    followup_system_message: str = Field(default=FOLLOWUP_SYSTEM_MESSAGE)
    followup_content_message: str = Field(default=FOLLOWUP_CONTENT_MESSAGE)

    @model_validator(mode="after")
    def validate_all_prompts(self) -> "Prompts":
        """
        验证所有提示词模板的占位符正确性。
        直接参考 Robin configuration.py 的 validate_all_prompts()。
        确保每个提示词包含且仅包含预期的占位符变量。
        """
        prompt_expectations: dict[str, set[str]] = {
            "assay_literature_system_message": {"num_assays"},
            "assay_literature_user_message": {"num_queries", "disease_name"},
            "assay_proposal_system_message": {"num_assays"},
            "assay_proposal_user_message": {"num_assays", "disease_name", "assay_lit_review_output"},
            "assay_hypothesis_system_prompt": {"disease_name"},
            "assay_hypothesis_format": {"disease_name"},
            "assay_ranking_system_prompt": {"disease_name"},
            "assay_ranking_prompt_format": set(),
            "synthesize_user_content": {"assay_name", "disease_name"},
            "synthesize_system_message_content": {"disease_name"},
            "candidate_query_generation_system_message": {"disease_name"},
            "candidate_query_generation_content_message": {
                "num_queries", "double_queries",
                "candidate_generation_goal", "disease_name",
            },
            "candidate_generation_system_message": {"disease_name", "num_candidates"},
            "candidate_generation_user_message": {
                "num_candidates", "disease_name",
                "therapeutic_candidate_review_output",
            },
            "candidate_lit_review_direction_prompt": {"disease_name"},
            "candidate_report_format": {"disease_name"},
            "candidate_ranking_system_prompt": {"disease_name"},
            "candidate_ranking_prompt_format": set(),
            "experimental_insights_appendage": {
                "candidate_generation_goal",
                "experimental_insights_analysis_summary",
                "experimental_insights_mechanistic_insights",
                "experimental_insights_questions_raised",
            },
            "experimental_insights_for_candidate_generation": {
                "candidate_generation_goal",
                "experimental_insights_analysis_summary",
                "experimental_insights_mechanistic_insights",
                "experimental_insights_questions_raised",
            },
            "data_interpretation_content_message": {"goal", "data_html"},
            "data_interpretation_system_message": set(),
            "followup_system_message": set(),
            "followup_content_message": {
                "goal", "analysis_summary",
                "mechanistic_insights", "questions_raised",
            },
        }

        errors = []
        for field_name, expected_args in prompt_expectations.items():
            if not hasattr(self, field_name):
                errors.append(f"提示词字段 '{field_name}' 未定义")
                continue

            value = getattr(self, field_name)
            if not isinstance(value, str):
                continue

            actual = _get_prompt_args(value)
            missing = expected_args - actual
            unexpected = actual - expected_args

            if missing:
                errors.append(
                    f"提示词 '{field_name}' 缺少占位符: {missing}"
                )
            if unexpected:
                errors.append(
                    f"提示词 '{field_name}' 包含意外占位符: {unexpected}"
                )

        if errors:
            raise ValueError(
                "提示词验证失败：\n" + "\n".join(f"  - {e}" for e in errors)
            )

        return self


# ─────────────────────────────────────────────────────────
# 候选生成格式解析工具
# ─────────────────────────────────────────────────────────

def parse_candidate_blocks(llm_output: str) -> list[dict]:
    """
    解析 <CANDIDATE START/END> 格式的候选块(宽容模式)。

    v5.3 改进:
      - 去除 markdown 代码块包装
      - 标签大小写/空格容错
      - 缺少 END 标签时自动补齐
      - CANDIDATE 字段头容错(支持 **CANDIDATE:**)
      - 解析失败时打印诊断日志
    """
    import logging
    logger = logging.getLogger(__name__)

    candidates = []

    # 容错 1: 去除 markdown 代码块包装
    text = re.sub(r'```(?:\w+)?\n?', '', llm_output).strip()

    # 容错 2: 多种标签变体统一为标准形式
    text = re.sub(r'<\s*CANDIDATE\s*START\s*>', '<CANDIDATE START>', text, flags=re.IGNORECASE)
    text = re.sub(r'<\s*CANDIDATE\s*END\s*>', '<CANDIDATE END>', text, flags=re.IGNORECASE)

    # 容错 3: 只有 START 没有 END,在下一个 START 前补一个 END
    text = re.sub(
        r'(<CANDIDATE START>.*?)(?=<CANDIDATE START>)',
        r'\1\n<CANDIDATE END>\n',
        text, flags=re.DOTALL
    )

    raw_blocks = text.split("<CANDIDATE END>")
    blocks = [b.strip() for b in raw_blocks if b.strip()]

    for block in blocks:
        if "<CANDIDATE START>" not in block:
            continue

        content = block.split("<CANDIDATE START>", 1)[1].strip()
        field_data: dict[str, str] = {}
        current_key = None
        accumulated: list[str] = []

        for line in content.split("\n"):
            line_stripped = line.strip()
            if not line_stripped:
                continue

            # 容错 4: 兼容 **CANDIDATE:** 这类 markdown 加粗的字段头
            match = re.match(r"^\**([A-Z_]+):\**\s*(.*)", line)
            if match:
                if current_key and accumulated:
                    field_data[current_key] = " ".join(accumulated).strip()
                current_key = match.group(1)
                accumulated = [match.group(2)] if match.group(2) else []
            elif current_key:
                accumulated.append(line_stripped)

        if current_key and accumulated:
            field_data[current_key] = " ".join(accumulated).strip()

        if field_data.get("CANDIDATE") or field_data.get("HYPOTHESIS"):
            candidates.append(field_data)

    # 诊断: 如果解析失败,把前 500 字符 LLM 输出写到日志,方便排查
    if not candidates and llm_output.strip():
        logger.warning(
            f"[parse_candidate_blocks] 0 candidates parsed from "
            f"{len(llm_output)} char output. First 500 chars: {llm_output[:500]!r}"
        )

    return candidates


def parse_assay_proposals_json(llm_output: str) -> list[dict]:
    """
    解析 Robin 原版的 JSON array 格式实验方案提案。
    比 <|> 格式更可靠，直接参考 Robin assays.py 的 json.loads() 实现。
    """
    import json

    clean = re.sub(r'```json|```', '', llm_output).strip()

    try:
        result = json.loads(clean)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # 尝试提取 JSON 数组
    match = re.search(r'\[.*\]', clean, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    return []
