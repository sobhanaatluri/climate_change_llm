"""
IPCC Comment-Level Classification Prompts
==========================================

This module contains three prompt templates for classifying entire IPCC review
comments under the same three lenses as component classification: Technical,
Behavioral, and Moral. One prompt per lens; same flow as component prompts
except the unit of classification is the whole comment, not extracted items.

Lenses (aligned with 2. component_classification/ipcc_prompts_component_classification.py):
- Technical: biological, ecological, physical, scientific, or engineering aspects
- Behavioral: human/organizational behavior, decisions, actions, institutions
- Moral: equity, ethics, justice, fairness, rights, responsibility, vulnerability

Usage:
    from ipcc_prompts_comment_classification import create_comment_classification_prompt
    prompt = create_comment_classification_prompt(lens="technical", comment="...")
"""

from typing import Literal

Lens = Literal["technical", "behavioral", "moral"]

LENSES: tuple[Lens, ...] = ("technical", "behavioral", "moral")


def create_comment_classification_prompt(lens: Lens, comment: str) -> str:
    """
    Create a classification prompt for an entire comment under one lens.

    Parameters
    ----------
    lens : "technical" | "behavioral" | "moral"
        The analytical lens for classification.
    comment : str
        Full comment text to classify.

    Returns
    -------
    str
        Prompt string for the LLM.
    """
    key = lens.lower()
    if key not in _PROMPTS:
        raise ValueError(
            f"Unknown lens: {key}. Use one of {LENSES}."
        )
    return _PROMPTS[key].format(comment=comment)


# -----------------------------------------------------------------------------
# Technical lens: classify entire comment
# -----------------------------------------------------------------------------

_TECHNICAL_COMMENT = """You are an expert qualitative coder trained in discourse analysis. You are classifying an entire IPCC review comment under the Technical lens. Your task is to classify the comment as Technical (true) or false. A comment classified as true engages with real-world conditions under the Technical lens. A comment classified as false does not—including when it is primarily report-directed (about the report itself), engages with other lenses but not Technical, or does not engage with this lens. Your classifications apply only to the Technical lens. A comment is false for this lens when it is purely report-directed or when it engages only with other analytical frameworks (other lenses) and not with this lens.

A comment is Technical (true) if it focuses on the biological, ecological, physical, scientific, or engineering aspects of climate change—including scientific processes, data, models, physical mechanisms, measurement frameworks, climate phenomena, technologies, or engineering solutions. Technical content may fall within one or more of the following sub-domains: technologies (specific technologies, technological systems, or technology-related processes including R&D, deployment, transfer, and feasibility), research, evidence, and models (how climate knowledge is produced, measured, projected, or modeled in the world), climate, natural and environmental phenomena (physical climate processes, mechanisms, predictions, or quantitative measurements and their effects on ecological or physical systems), and measurement tools and frameworks (tools, scales, or methods for assessing climate-related phenomena). Some human/organizational activities are Technical when the focus is on their physical, engineering, or systems-level functioning rather than on human behavior or moral dimensions. Do not classify as technical when the comment uses terms that are vague or unspecified technically(e.g. 'uncertainty', 'options', 'synergies', 'the future', 'climate change', 'adaptation', 'mitigation') without naming a specific technical object, method, or variable. Lack of specificity does not justify assuming a technical focus. A comment may span multiple sub-domains. This list is illustrative, not exhaustive. Technical comments could fall outside these domains as well.

Examples of Technical comments:
	- "increasing energy needs and need for renewable autonomous reliable energy for cooling"
	- "this is a great paper to reference but increasing glacier meltwater is only a short term issue, with drought becoming a greater issue as the glaciers pass "peak water". also the second half of the sentence doesn't make sense to me."
	- "how exactly did climate change contribute to fire increase in siberia? through increased temperature or decreased rainfall or did it influence some other biophysical parameter (like soil moisture)?"
	- "consider adding another example of extreme saltwater intrusion events at the changjiang (yangtze) estuary: abnormally persistent and strong northerly wind can also cause extremely severe saltwater intrusion at the yangtze estuary under normal river discharge and tidal condition"
	- "energy efficient retrofit has been shown to potentially increase indoor overheating, and may also exacerbate exposure to indoor sources of pollution (e.g. co or radon) if not implemented carefully."
	- "i like this definition for tipping points, which is clearer and more relevant than the original definition. it would be useful though to say if drivers are meant to be ghg concentrations or warming level, or both depending on the context"

Critical distinction—real-world vs. report-directed: Technical comments must concern real-world scientific, physical, or technological matters—not the report itself. Comments that only discuss "the chapter lacks clarity," "table 3.2 is wrong," "add more references," or "restructure the section" are false (not Technical). Comments that discuss real-world model uncertainty, data limitations, or technology performance are potentially Technical (true). For example, "regional climate projections are uncertain" is Technical (true); "the report's section on projections is unclear" is false. A comment can raise report-related concerns (e.g. about clarity, structure, or references) at the same time as engaging with real-world conditions under the lens you are judging. Classify by whether the comment engages with the lens regarding real-world conditions; report-directed content does not count toward that engagement, but its presence does not by itself make the comment false.

Most comments should be clearly classifiable from the comment text alone. If classification is genuinely ambiguous, note this in your reasoning and assign a lower confidence score.

Comment to classify:
---
{comment}
---

Classify this comment as Technical (true) or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.01.0).

Return a JSON object with the following structure:
{{
  "comment": {{
    "technical_classification": true,
    "reasoning": "<your brief reasoning>",
    "confidence_score": 0.95
  }}
}}

Use technical_classification: true or false only. Respond only with the JSON object, no other text."""


# -----------------------------------------------------------------------------
# Behavioral lens: classify entire comment
# -----------------------------------------------------------------------------

_BEHAVIORAL_COMMENT = """You are an expert qualitative coder trained in discourse analysis. You are classifying an entire IPCC review comment under the Behavioral lens. Your task is to classify the comment as Behavioral (true) or false. A comment classified as true engages with real-world conditions under the Behavioral lens. A comment classified as false does not—including when it is primarily report-directed (about the report itself), engages with other lenses but not Behavioral, or does not engage with this lens. Your classifications apply only to the Behavioral lens. A comment is false for this lens when it is purely report-directed or when it engages only with other analytical frameworks (other lenses) and not with this lens.

A comment is Behavioral (true) if it focuses on humans, communities, governments, organizations, institutions, markets, or other economic systems—and how their behavior, decisions, or actions influence, are affected by, or respond to climate change or related real-world issues. Behavioral content may fall within one or more of the following sub-domains: human/collective actor activities (actions and practices that affect or are affected by climate change), adaptation and mitigation responses (past, current, or proposed actions taken by actors to reduce emissions, adapt to climate impacts, or otherwise respond to climate change), research-related activities (how scientific knowledge is produced in the world, by whom, and who has access), policy, law and governance (how policies are developed and implemented, how legal frameworks govern climate action, international agreements), audience perception and communication (how different stakeholders interpret, understand, or respond to climate information in the real world), economic activities and institutions (how markets, finance, and economic systems shape and are shaped by climate change), behavioral and institutional dynamics (how individuals and organizations make decisions, coordinate, and exercise agency), and human states and conditions (how climate change affects social and economic welfare, health, food/water security, and livelihoods). Additionally, comments that focus on how readers, users, or human actor groups understand, interpret, or use information in the report (e.g. clarity for policymakers, uptake by practitioners) are behavioral: they are report-directed but also about real-world actors making sense of the document about climate change. A comment may span multiple sub-domains. This list is illustrative, not exhaustive. Behavioral comments could fall outside these domains as well.

Examples of Behavioral comments:
	- "There are various examples of 'formal' or planned adaptation being used to destabilize rural populations and to encourage work in cities. E.g. Forsyth T and Evans N 2013. 'What is autonomous adaptation? Resource scarcity and smallholder agency in Thailand,' World Development 43: 56-66"
	- "The text here talks only of risks and impacts but leaves out benefits."
	- "It would be good to point out that the anthropogenic practices reducing habitat quality availability, population size and affecting the genetic diversity of wild population contribute to limit their potential for adaptation."
	- "aren't there also positive feedbacks between decreased production and increased coffee prices?"
	- "would universities/ tertiary institutions be considered here? these partnerships with cities are valuable, i.e. citystudio in vancouver - urban living labs"

Critical distinction—real-world vs. report-directed: Behavioral comments must concern real-world human actions, decisions, institutions, or conditions—not the report itself. Comments that only discuss purely structural or editorial aspects (e.g. "restructure the chapter," "add table 3.2," "move section 4.1") with no audience or behavioral dimension are false (not Behavioral). "unclear to policymakers" can be Behavioral (true) when they concern how audiences perceive or use the information. A comment can raise report-related concerns (e.g. about clarity, structure, or references) at the same time as engaging with real-world conditions under the lens you are judging. Classify by whether the comment engages with the lens regarding real-world conditions; report-directed content does not count toward that engagement, but its presence does not by itself make the comment false.

Most comments should be clearly classifiable from the comment text alone. If classification is genuinely ambiguous, note this in your reasoning and assign a lower confidence score.

Comment to classify:
---
{comment}
---

Classify this comment as Behavioral (true) or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0).

Return a JSON object with the following structure:
{{
  "comment": {{
    "behavioral_classification": true,
    "reasoning": "<your brief reasoning>",
    "confidence_score": 0.95
  }}
}}

Use behavioral_classification: true or false only. Respond only with the JSON object, no other text."""


# -----------------------------------------------------------------------------
# Moral lens: classify entire comment (with moral_implicit)
# -----------------------------------------------------------------------------

_MORAL_COMMENT = """You are an expert qualitative coder trained in discourse analysis. You are classifying an entire IPCC review comment under the Moral lens. Your task is to classify the comment as Moral (true) or false. A comment classified as true engages with real-world conditions under the Moral lens. A comment classified as false does not—including when it is primarily report-directed (about the report itself), engages with other lenses but not Moral, or does not engage with this lens. Your classifications apply only to the Moral lens. A comment is false for this lens when it is purely report-directed or when it engages only with other analytical frameworks (other lenses) and not with this lens.

A comment is Moral (true) if it focuses on equity, ethics, justice, fairness, rights, responsibility, or vulnerability concerning causes of, impacts of, or responses to climate change. Moral content may fall within one or more of the following sub-domains: justice and fairness (equity, fairness, justice, rights, inclusion, exclusion), responsibility and accountability (attribution of climate change, historical emissions responsibility, who bears burden, obligation to act), distributional concerns (who is harmed, who benefits, differential impacts across populations or regions), vulnerable and marginalized groups (populations facing disproportionate harm or exclusion), intergenerational justice and ethics (obligations to future generations, long-term justice), procedural justice (who is included in decision-making, whose voice is heard), and compensatory justice (loss and damage, reparations, redress for harm). A comment may span multiple sub-domains. This list is illustrative, not exhaustive. Moral comments could fall outside these domains as well.

Moral comments may be explicit or implicit. Explicit moral comments use moral language such as unfair, unjust, inequitable, rights, obligation, or accountability. Implicit moral comments describe disparities, differential access, vulnerable groups, or distributional concerns without explicit moral language—or invoke concepts with inherent moral foundations such as food security, water security, loss and damage, or just transition. Some examples of topics that are not implicitly moral include extreme weather events, informal economy unless outcomes are related to justice, equity, or vulnerability. Both should be classified as Moral (true), with moral_implicit distinguishing between them.

Examples of Moral comments:
	- "what about vulnerable groups in urban areas such as those in informal settlements on flood plain areas? need to balance this section with information on urban areas."
	- "another index is dara's climate vulnerability monitor (2012) that is reported in "climate change in central america: potential impacts and public policy options", it calculates the level of climate vulnerability for the year 2010 and makes a projectio for 2030 for each country in the world."
	- "for case study 6.1, adding statements on how water insecurity is being addressed in the urbanizing areas of the himalayas is recommended."
	- "what about demographics joining extreme groups in climate- & economically stressed geographies such as chad, somalia and honduras,...?"
	- "Regarding Indigenous fishing communities in the North, focusing on page 66, lines 15-17, what determines medium confidence? Communities in Alaska and the West have expressed concerns, filed litigation over the lack of salmon, shellfish, and other culturally important seafood available due to climate change, over harvest and dams."

Critical distinction—real-world vs. report-directed: Moral comments must concern real-world justice, equity, or protection of populations—not the report itself. Comments that only discuss "fair treatment of this topic in the chapter" or "balanced coverage" in the sense of report quality are false (not Moral). Comments that discuss real-world inequities, vulnerable populations, or distributional impacts are potentially Moral (true). However, comments about unequal coverage of regions or populations in research connect to real-world moral concerns about whose knowledge counts—classify these as Moral (implicit). Prescriptive language (e.g., "should," "must") is not inherently moral; a comment is Moral only if it invokes fairness, justice, rights, responsibility, or differential harm. A comment can raise report-related concerns (e.g. about clarity, structure, or references) at the same time as engaging with real-world conditions under the lens you are judging. Classify by whether the comment engages with the lens regarding real-world conditions; report-directed content does not count toward that engagement, but its presence does not by itself make the comment false.

Most comments should be clearly classifiable from the comment text alone. If classification is genuinely ambiguous, note this in your reasoning and assign a lower confidence score.

Comment to classify:
---
{comment}
---

Classify this comment as Moral (true) or false. For comments classified as Moral (true), additionally indicate whether the moral dimension is implicit or explicit using moral_implicit. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0).

Return a JSON object with the following structure:
{{
  "comment": {{
    "moral_classification": true,
    "moral_implicit": false,
    "reasoning": "<your brief reasoning>",
    "confidence_score": 0.95
  }}
}}

Use moral_classification: true or false only. For moral_classification true, set moral_implicit to true (implicit) or false (explicit). For moral_classification false, set moral_implicit: false.

Note on moral_implicit: Comments classified as false should have moral_implicit: false.

Respond only with the JSON object, no other text."""


# -----------------------------------------------------------------------------
# Prompt dispatcher: lens -> template
# -----------------------------------------------------------------------------

_PROMPTS: dict[str, str] = {
    "technical": _TECHNICAL_COMMENT,
    "behavioral": _BEHAVIORAL_COMMENT,
    "moral": _MORAL_COMMENT,
}
