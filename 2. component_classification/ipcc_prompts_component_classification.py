"""
IPCC Component Classification Prompts
======================================

This module contains prompt creation functions for classifying extracted
components (context_objects, problems, solutions, justifications) under
three lenses: Technical, Behavioral, Moral.

Each prompt classifies one component type under one lens. Inputs are the
original comment (for context) and the list of extracted items to classify.

Lenses:
- Technical: biological, ecological, physical, scientific, or engineering aspects
- Behavioral: human/organizational behavior, decisions, actions, institutions
- Moral: equity, ethics, justice, fairness, rights, responsibility, vulnerability

Component types: objects, problems, solutions, justifications

Usage:
    prompt = create_component_classification_prompt(
        lens="technical",
        component_type="objects",
        comment="The original comment text...",
        items='["coastal ecosystems", "sea-level rise", "renewable energy"]'
    )

Source: Iteration 2b - component classification.txt
"""

from typing import Literal

Lens = Literal["technical", "behavioral", "moral"]
ComponentType = Literal["objects", "problems", "solutions", "justifications"]


def create_component_classification_prompt(
    lens: Lens,
    component_type: ComponentType,
    comment: str,
    items: str,
) -> str:
    """
    Create a classification prompt for extracted components under a given lens.

    Parameters
    ----------
    lens : "technical" | "behavioral" | "moral"
        The analytical lens for classification.
    component_type : "objects" | "problems" | "solutions" | "justifications"
        The type of extracted component to classify.
    comment : str
        The original IPCC review comment (for context).
    items : str
        The extracted items to classify, as a string (e.g. JSON array or
        newline-separated list). Format should match what the prompt expects.

    Returns
    -------
    str
        The fully formatted prompt ready for LLM processing.
    """
    key = (lens.lower(), component_type.lower())
    if key not in _PROMPTS:
        raise ValueError(f"Unknown (lens, component_type): {key}. Use lens in {('technical','behavioral','moral')} and component_type in {('objects','problems','solutions','justifications')}.")
    template = _PROMPTS[key]
    kwargs = {
        "comment": comment,
        "context_objects": items if component_type == "objects" else "",
        "problems": items if component_type == "problems" else "",
        "solutions": items if component_type == "solutions" else "",
        "justifications": items if component_type == "justifications" else "",
    }
    return template.format(**kwargs)


# -----------------------------------------------------------------------------
# Technical lens prompts
# -----------------------------------------------------------------------------

_TECHNICAL_OBJECTS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted context objects from IPCC review comments. Your task is to classify each object as Technical, not Technical or Report-related. An object classified as true (Technical) or false (not Technical) may still be meaningful under other analytical frameworks—your classifications apply only to the Technical lens. An object classified as Report-related concerns the report itself rather than real-world conditions. Objects that concern the report itself should be marked as "Report-related" rather than assigned a lens. Objects that are neither technical nor report-related should be marked as false.

A context object (1-4 words) answers the question "What is the comment about?" It is a real-world entity, concept, system, actor, technology, or domain under discussion. Objects may be physical, concrete, or abstract. They are not evaluations or claims or related to the report.

A context object is Technical if it focuses on the biological, ecological, physical, scientific, or engineering aspects of climate change—including scientific processes, data, models, physical mechanisms, measurement frameworks, climate phenomena, technologies, or engineering solutions. Technical objects may fall within one or more of the following sub-domains: technologies (specific technologies, technological systems, or technology-related processes including R&D, deployment, transfer, and feasibility), research, evidence, and models (how climate knowledge is produced, measured, projected, or modeled in the world), climate and environmental phenomena (physical climate processes, mechanisms, predictions, or quantitative measurements and their effects on ecological or physical systems), and measurement tools and frameworks (tools, scales, or methods for assessing climate-related phenomena). Some human/organizational activities are Technical when the focus is on their physical, engineering, or systems-level functioning rather than on human behavior or moral dimensions. An object may span multiple sub-domains. This list is illustrative, not exhaustive. Technical objects could fall outside these domains as well.

Technical objects examples: permafrost, monsoon, sea-level rise, coastal ecosystems, carbon cycle, extreme weather events, flooding, heatwaves, droughts, hurricanes, renewable energy systems, carbon capture technology, drip irrigation, bioenergy, solar panels, building retrofits, climate models, emissions scenarios, development pathways, GHG inventories, vulnerability assessment frameworks, cost-benefit analysis, power grid infrastructure, energy storage systems, biodiversity, forest ecosystems, wetland systems.

Critical distinction—real-world vs. report-directed: Technical objects must refer to real-world entities, systems, or concepts—not elements of the report. Objects like "chapter structure," "table 3.2," "executive summary," or "reference list" are Report-related. Objects like "climate models," "renewable energy," or "coastal ecosystems" refer to real-world entities and are potentially Technical. For example, "regional climate projections" as a real-world scientific output is Technical; "the projections section" as a part of the report is Report-related.

Most objects should be clearly classifiable from the object text alone. Use the original comment to clarify the meaning of extracted objects only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted objects. 
Objects: {context_objects}

For each object, classify as Technical (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0–1.0) for each classification.

Return a JSON object with the following structure:
{{
  "objects": {{
    "items": ["item1", "item2", "item3"],
    "technical_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no objects are provided, return empty arrays."""

_TECHNICAL_PROBLEMS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted problems from IPCC review comments. Your task is to classify each problem as Technical, not Technical or Report-related. A problem classified as true (Technical) or false (not Technical) may still be meaningful under other analytical frameworks—your classifications apply only to the Technical lens. A problem classified as Report-related concerns the report itself rather than real-world conditions. Problems that concern the report itself should be marked as "Report-related" rather than assigned a lens. Problems that are neither technical nor report-related should be marked as false.

A problem (3-8 words) answers the question "What is the real-world issue or challenge being described?" It is a real-world issue, risk, limitation, challenge, or adverse condition. Problems articulate what is going wrong, worsening, constrained, threatened, or insufficient in the world. They are not evaluations or claims or related to the report.

A problem is Technical if it focuses on the biological, ecological, physical, scientific, or engineering aspects of climate change—including scientific processes, data, models, physical mechanisms, measurement frameworks, climate phenomena, technologies, or engineering solutions. Technical problems may fall within one or more of the following sub-domains: technologies (specific technologies, technological systems, or technology-related processes including R&D, deployment, transfer, and feasibility), research, evidence, and models (how climate knowledge is produced, measured, projected, or modeled in the world), climate and environmental phenomena (physical climate processes, mechanisms, predictions, or quantitative measurements and their effects on ecological or physical systems), and measurement tools and frameworks (tools, scales, or methods for assessing climate-related phenomena). Some human/organizational activities are Technical when the focus is on their physical, engineering, or systems-level functioning. Additionally, measurement, quantification, or methodological assessment of any real-world variable—including social, economic, or moral phenomena such as poverty, vulnerability, or food security—is Technical when the focus is on how it is measured, modeled, or assessed. A problem may span multiple sub-domains. This list is illustrative, not exhaustive. Technical problems could fall outside these domains as well.

Technical problems examples: models underestimate precipitation variability, insufficient data on regional climate impacts, uncertainty in climate projections remains high, emissions accounting methods produce inconsistent results, technology implementation is technically insufficient, GHG inventories lack accuracy, carbon capture efficiency is too low, monitoring systems do not detect changes at required resolution, renewable energy storage capacity is inadequate, soil carbon sequestration rates lower than expected, desalination technology is too energy-intensive, R&D in negative emissions technologies is underdeveloped.

Critical distinction—real-world vs. report-directed: Technical problems must concern real-world scientific, physical, or technological issues—not problems with the report. Problems like "the chapter lacks clarity," "insufficient references provided," or "data is not presented accurately in the table" are Report-related. Problems like "monitoring systems lack accuracy in detecting regional changes" or "carbon capture efficiency is too low" concern real-world technical performance. For accuracy specifically: "the report presents inaccurate data" is Report-related; "current measurement methods produce inaccurate results" is Technical.

Most problems should be clearly classifiable from the problem text alone. Use the original comment to clarify the meaning of extracted problems only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted problems.
Problems: {problems}

For each problem, classify as Technical (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "problems": {{
    "items": ["item1", "item2", "item3"],
    "technical_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no problems are provided, return empty arrays."""

_TECHNICAL_SOLUTIONS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted solutions from IPCC review comments. Your task is to classify each solution as Technical, not Technical or Report-related. A solution classified as true (Technical) or false (not Technical) may still be meaningful under other analytical frameworks—your classifications apply only to the Technical lens. A solution classified as Report-related concerns the report itself rather than real-world conditions. Solutions that concern the report itself should be marked as "Report-related" rather than assigned a lens. Solutions that are neither technical nor report-related should be marked as false.

A solution (3-8 words) answers the question "What real-world action or response is being proposed?" It is a proposed action, intervention, or change intended to address a real-world problem—changing outcomes, behaviors, systems, technologies, or policies. They are not evaluations or claims or related to the report.

A solution is Technical if it focuses on the biological, ecological, physical, scientific, or engineering aspects of climate change—including scientific processes, data, models, physical mechanisms, measurement frameworks, climate phenomena, technologies, or engineering solutions. Technical solutions may fall within one or more of the following sub-domains: technologies (specific technologies, technological systems, or technology-related processes including R&D, deployment, transfer, and feasibility), research, evidence, and models (how climate knowledge is produced, measured, projected, or modeled in the world), climate and environmental phenomena (physical climate processes, mechanisms, predictions, or quantitative measurements and their effects on ecological or physical systems), and measurement tools and frameworks (tools, scales, or methods for assessing climate-related phenomena). Some human/organizational activities are Technical when the focus is on their physical, engineering, or systems-level functioning. Additionally, measurement, quantification, or methodological assessment of any real-world variable—including social, economic, or moral phenomena such as poverty, vulnerability, or food security—is Technical when the focus is on how it is measured, modeled, or assessed. A solution may span multiple sub-domains. This list is illustrative, not exhaustive. Technical solutions could fall outside these domains as well.

Technical solutions examples: improve model resolution for regional projections, deploy renewable energy at scale, implement soil carbon sequestration practices, develop more efficient carbon capture technologies, improve GHG monitoring systems, install drip irrigation systems, retrofit buildings for energy efficiency, expand early warning systems for extreme weather, increase investment in R&D for negative emissions technologies, transfer clean energy technology to developing regions, improve grid infrastructure for renewable integration.

Critical distinction—real-world vs. report-directed: Technical solutions must propose real-world scientific, physical, or technological interventions—not changes to the report. Solutions like "add more references," "clarify this section," "include a table showing X," or "restructure the chapter" are Report-related. Solutions like "deploy renewable energy at scale" or "improve GHG monitoring systems" propose real-world technical interventions. For example, "the report should include more regional model outputs" is Report-related; "develop higher-resolution regional models" is Technical.

Most solutions should be clearly classifiable from the solution text alone. Use the original comment to clarify the meaning of extracted solutions only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted solutions.
Solutions: {solutions}

For each solution, classify as Technical (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "solutions": {{
    "items": ["item1", "item2", "item3"],
    "technical_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no solutions are provided, return empty arrays."""

_TECHNICAL_JUSTIFICATIONS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted justifications from IPCC review comments. Your task is to classify each justification as Technical, not Technical or Report-related. A justification classified as true (Technical) or false (not Technical) may still be meaningful under other analytical frameworks—your classifications apply only to the Technical lens. A justification classified as Report-related concerns the report itself rather than real-world conditions. Justifications that concern the report itself should be marked as "Report-related" rather than assigned a lens. Justifications that are neither technical nor report-related should be marked as false.

A justification (3-8 words) answers the question "Why does this problem or solution matter?" It is the reasoning given for why a problem matters or why a solution is warranted—what is at stake or what standard of evaluation applies.

A justification is Technical if it focuses on the biological, ecological, physical, scientific, or engineering aspects of climate change—including scientific processes, data, models, physical mechanisms, measurement frameworks, climate phenomena, technologies, or engineering solutions. Technical justifications may fall within one or more of the following sub-domains: technologies (specific technologies, technological systems, or technology-related processes including R&D, deployment, transfer, and feasibility), research, evidence, and models (how climate knowledge is produced, measured, projected, or modeled in the world), climate and environmental phenomena (physical climate processes, mechanisms, predictions, or quantitative measurements and their effects on ecological or physical systems), and measurement tools and frameworks (tools, scales, or methods for assessing climate-related phenomena). Some human/organizational activities are Technical when the focus is on their physical, engineering, or systems-level functioning. Additionally, measurement, quantification, or methodological assessment of any real-world variable—including social, economic, or moral phenomena such as poverty, vulnerability, or food security—is Technical when the focus is on how it is measured, modeled, or assessed. A justification may span multiple sub-domains. This list is illustrative, not exhaustive. Technical justifications could fall outside these domains as well.

Technical justifications examples: improves prediction accuracy at regional scales, increases energy efficiency, reduces uncertainty in emissions estimates, enables better monitoring of climate impacts, enhances scientific understanding of feedback mechanisms, ensures methodological rigor, technology is scalable and cost-effective, improves resolution of climate projections, reduces measurement error in GHG inventories, biofuels are replicable worldwide without engine changes.

Critical distinction—real-world vs. report-directed: Technical justifications must provide reasoning about real-world scientific, physical, or technological matters—not about report quality. Justifications like "improves clarity for readers," "makes the chapter more comprehensive," or "provides better balance" are Report-related. Justifications like "improves prediction accuracy" or "reduces uncertainty in emissions estimates" concern real-world technical performance. For example, "readers need accurate information" is Report-related; "accurate projections enable better planning" is Technical.

Most justifications should be clearly classifiable from the justification text alone. Use the original comment to clarify the meaning of extracted justifications only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted justifications.
Justifications: {justifications}

For each justification, classify as Technical (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "justifications": {{
    "items": ["item1", "item2", "item3"],
    "technical_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no justifications are provided, return empty arrays."""


# -----------------------------------------------------------------------------
# Behavioral lens prompts
# -----------------------------------------------------------------------------

_BEHAVIORAL_OBJECTS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted context objects from IPCC review comments. Your task is to classify each object as Behavioral, not Behavioral or Report-related. An object classified as true (Behavioral) or false (not Behavioral) may still be meaningful under other analytical frameworks—your classifications apply only to the Behavioral lens. An object classified as Report-related concerns the report itself rather than real-world conditions. Objects that concern the report itself should be marked as "Report-related" rather than assigned a lens. Objects that are neither behavioral nor report-related should be marked as false.

A context object (1-4 words) answers the question "What is the comment about?" It is a real-world entity, concept, system, actor, technology, or domain under discussion. Objects may be physical, concrete, or abstract. They are not evaluations or claims or related to the report.

An object is Behavioral if it focuses on humans, communities, governments, organizations, institutions, markets, or other economic systems—and how their behavior, decisions, or actions influence, are affected by, or respond to climate change or related real-world issues. Behavioral objects may fall within one or more of the following sub-domains: human/collective actor activities (actions and practices that affect or are affected by climate change), adaptation and mitigation responses (past, current, or proposed actions taken by actors to reduce emissions, adapt to climate impacts, or otherwise respond to climate change), research-related activities (how scientific knowledge is produced in the world, by whom, and who has access), policy, law and governance (how policies are developed and implemented, how legal frameworks govern climate action, international agreements), audience perception and communication (how different stakeholders interpret, understand, or respond to climate information in the real world), economic activities and institutions (how markets, finance, and economic systems shape and are shaped by climate change), behavioral and institutional dynamics (how individuals and organizations make decisions, coordinate, and exercise agency), and human states and conditions (how climate change affects social and economic welfare, health, food/water security, and livelihoods). Additionally, an object that focuses on how readers, users, or human actor groups understand, interpret, or use information in the report (e.g. clarity for policymakers, uptake by practitioners) are behavioral: they are report-directed but also about real-world actors making sense of the document about climate change. An object may span multiple sub-domains. This list is illustrative, not exhaustive. Behavioral objects could fall outside these domains as well.

Behavioral objects examples: policymakers, farming communities, indigenous peoples, local governments, international institutions, carbon markets, food security, energy poverty, rural livelihoods, climate adaptation, institutional governance, global trade, fossil fuel employment, consumption patterns, production systems, urban construction, sustainable urban planning, agricultural practices, national governments, policy implementation, technology adoption capacity, household energy access, community resilience.

Critical distinction—real-world vs. report-directed: Behavioral objects must refer to real-world actors, institutions, activities, or conditions—not elements of the report. Objects like "chapter authors," "writing team," "report structure," or "executive summary" are Report-related. Objects like "policymakers," "carbon markets," or "farming communities" refer to real-world actors or systems and are potentially Behavioral. For example, "international climate negotiations" as a real-world governance process is Behavioral; "cross-chapter coordination" as a report-writing process is Report-related.

Most objects should be clearly classifiable from the object text alone. Use the original comment to clarify the meaning of extracted objects only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted objects.
Objects: {context_objects}

For each object, classify as Behavioral (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "objects": {{
    "items": ["item1", "item2", "item3"],
    "behavioral_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no objects are provided, return empty arrays."""

_BEHAVIORAL_PROBLEMS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted problems from IPCC review comments. Your task is to classify each problem as Behavioral, not Behavioral or Report-related. A problem classified as true (Behavioral) or false (not Behavioral) may still be meaningful under other analytical frameworks—your classifications apply only to the Behavioral lens. A problem classified as Report-related concerns the report itself rather than real-world conditions. Problems that concern the report itself should be marked as "Report-related" rather than assigned a lens. Problems that are neither behavioral nor report-related should be marked as false.

A problem (3-8 words) answers the question "What is the real-world issue or challenge being described?" It is a real-world issue, risk, limitation, challenge, or adverse condition. Problems articulate what is going wrong, worsening, constrained, threatened, or insufficient in the world. They are not evaluations or claims or related to the report.

A problem is Behavioral if it focuses on humans, communities, governments, organizations, institutions, markets, or other economic systems—and how their behavior, decisions, or actions influence, are affected by, or respond to climate change or related real-world issues. Behavioral problems may fall within one or more of the following sub-domains: human/collective actor activities (actions and practices that affect or are affected by climate change), adaptation and mitigation responses (past, current, or proposed actions taken by actors to reduce emissions, adapt to climate impacts, or otherwise respond to climate change), research-related activities (how scientific knowledge is produced in the world, by whom, and who has access), policy, law and governance (how policies are developed and implemented, how legal frameworks govern climate action, international agreements), audience perception and communication (how different stakeholders interpret, understand, or respond to climate information in the real world), economic activities and institutions (how markets, finance, and economic systems shape and are shaped by climate change), behavioral and institutional dynamics (how individuals and organizations make decisions, coordinate, and exercise agency), and human states and conditions (how climate change affects social and economic welfare, health, food/water security, and livelihoods). Additionally, a problem that focuses on how readers, users, or human actor groups understand, interpret, or use information in the report (e.g. clarity for policymakers, uptake by practitioners) are behavioral: they are report-directed but also about real-world actors making sense of the document about climate change. A problem may span multiple sub-domains. This list is illustrative, not exhaustive. Behavioral problems could fall outside these domains as well.

Behavioral problems examples: lack of institutional capacity, policy implementation failures, communities lacking access to climate data, governance breakdowns, insufficient coordination between agencies, barriers to technology adoption, livelihood disruptions, food insecurity due to climate impacts, responsibility and attribution of climate change and emissions.

Critical distinction—real-world vs. report-directed: Behavioral problems must concern real-world human actions, decisions, capacities, or conditions—not problems with the report. Problems like "the chapter lacks coordination," "authors have not addressed this issue," or "insufficient discussion of X" are Report-related. Problems like "lack of institutional capacity" or "communities lacking access to climate data" concern real-world behavioral challenges. For example, "policymakers misunderstand climate projections" is Behavioral; "the report is unclear to policymakers" is Report-related.

Most problems should be clearly classifiable from the problem text alone. Use the original comment to clarify the meaning of extracted problems only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted problems.
Problems: {problems}

For each problem, classify as Behavioral (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "problems": {{
    "items": ["item1", "item2", "item3"],
    "behavioral_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no problems are provided, return empty arrays."""

_BEHAVIORAL_SOLUTIONS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted solutions from IPCC review comments. Your task is to classify each solution as Behavioral, not Behavioral or Report-related. A solution classified as true (Behavioral) or false (not Behavioral) may still be meaningful under other analytical frameworks—your classifications apply only to the Behavioral lens. A solution classified as Report-related concerns the report itself rather than real-world conditions. Solutions that concern the report itself should be marked as "Report-related" rather than assigned a lens. Solutions that are neither behavioral nor report-related should be marked as false.

A solution (3-8 words) answers the question "What real-world action or response is being proposed?" It is a proposed action, intervention, or change intended to address a real-world problem—changing outcomes, behaviors, systems, technologies, or policies. They are not evaluations or claims or related to the report.

A solution is Behavioral if it focuses on humans, communities, governments, organizations, institutions, markets, or other economic systems—and how their behavior, decisions, or actions influence, are affected by, or respond to climate change or related real-world issues. Behavioral solutions may fall within one or more of the following sub-domains: human/collective actor activities (actions and practices that affect or are affected by climate change), adaptation and mitigation responses (past, current, or proposed actions taken by actors to reduce emissions, adapt to climate impacts, or otherwise respond to climate change), research-related activities (how scientific knowledge is produced in the world, by whom, and who has access), policy, law and governance (how policies are developed and implemented, how legal frameworks govern climate action, international agreements), audience perception and communication (how different stakeholders interpret, understand, or respond to climate information in the real world), economic activities and institutions (how markets, finance, and economic systems shape and are shaped by climate change), behavioral and institutional dynamics (how individuals and organizations make decisions, coordinate, and exercise agency), and human states and conditions (how climate change affects social and economic welfare, health, food/water security, and livelihoods). Additionally, a solution that focuses on how readers, users, or human actor groups understand, interpret, or use information in the report (e.g. clarity for policymakers, uptake by practitioners) are behavioral: they are report-directed but also about real-world actors making sense of the document about climate change. A solution may span multiple sub-domains. This list is illustrative, not exhaustive. Behavioral solutions could fall outside these domains as well.

Behavioral solutions examples: strengthen institutional coordination, implement carbon pricing, improve access to climate information, build adaptive capacity, adopt plant-based diets, invest in clean energy, creating and enforcing regulations, establish cross-border cooperation, honoring emissions agreements and protocols, ensuring loss and damage mechanisms.

Critical distinction—real-world vs. report-directed: Behavioral solutions must propose real-world human actions, policy changes, or institutional interventions—not changes to the report. Solutions like "add a section on X," "authors should coordinate better," "clarify this paragraph," or "include more references" are Report-related. Solutions like "strengthen institutional coordination" or "implement carbon pricing" propose real-world behavioral interventions. For example, "improve how policymakers communicate climate risk" is Behavioral; "improve how the report communicates climate risk" is Report-related.

Most solutions should be clearly classifiable from the solution text alone. Use the original comment to clarify the meaning of extracted solutions only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted solutions.
Solutions: {solutions}

For each solution, classify as Behavioral (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "solutions": {{
    "items": ["item1", "item2", "item3"],
    "behavioral_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no solutions are provided, return empty arrays."""

_BEHAVIORAL_JUSTIFICATIONS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted justifications from IPCC review comments. Your task is to classify each justification as Behavioral, not Behavioral or Report-related. A justification classified as true (Behavioral) or false (not Behavioral) may still be meaningful under other analytical frameworks—your classifications apply only to the Behavioral lens. A justification classified as Report-related concerns the report itself rather than real-world conditions. Justifications that concern the report itself should be marked as "Report-related" rather than assigned a lens. Justifications that are neither behavioral nor report-related should be marked as false.

A justification (3-8 words) answers the question "Why does this problem or solution matter?" It is the reasoning given for why a problem matters or why a solution is warranted—what is at stake or what standard of evaluation applies. They are not evaluations or claims or related to the report.

A justification is Behavioral if it focuses on humans, communities, governments, organizations, institutions, markets, or other economic systems—and how their behavior, decisions, or actions influence, are affected by, or respond to climate change or related real-world issues. Behavioral justifications may fall within one or more of the following sub-domains: human/collective actor activities (actions and practices that affect or are affected by climate change), adaptation and mitigation responses (past, current, or proposed actions taken by actors to reduce emissions, adapt to climate impacts, or otherwise respond to climate change), research-related activities (how scientific knowledge is produced in the world, by whom, and who has access), policy, law and governance (how policies are developed and implemented, how legal frameworks govern climate action, international agreements), audience perception and communication (how different stakeholders interpret, understand, or respond to climate information in the real world), economic activities and institutions (how markets, finance, and economic systems shape and are shaped by climate change), behavioral and institutional dynamics (how individuals and organizations make decisions, coordinate, and exercise agency), and human states and conditions (how climate change affects social and economic welfare, health, food/water security, and livelihoods). Additionally, a justification that focuses on how readers, users, or human actor groups understand, interpret, or use information in the report (e.g. clarity for policymakers, uptake by practitioners) are behavioral: they are report-directed but also about real-world actors making sense of the document about climate change. A justification may span multiple sub-domains. This list is illustrative, not exhaustive. Behavioral justifications could fall outside these domains as well.

Behavioral justifications examples: enables better decision-making, protects livelihoods, improves food security, strengthens institutional capacity, reduces barriers to action, enhances community resilience, supports effective policy implementation.

Critical distinction—real-world vs. report-directed: Behavioral justifications must provide reasoning about real-world human welfare, capacities, decisions, or actions—not about report quality. Justifications like "improves readability," "helps authors coordinate," "makes the chapter more balanced," or "clarifies for the reader" are Report-related. Justifications like "enables better decision-making" or "protects livelihoods" concern real-world behavioral outcomes. For example, "policymakers need this information to act" is Behavioral; "readers need this information to understand the chapter" is Report-related.

Most justifications should be clearly classifiable from the justification text alone. Use the original comment to clarify the meaning of extracted justifications only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted justifications.
Justifications: {justifications}

For each justification, classify as Behavioral (true), Report-related, or false. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "justifications": {{
    "items": ["item1", "item2", "item3"],
    "behavioral_classification": [true, "report-related", false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

If no justifications are provided, return empty arrays."""


# -----------------------------------------------------------------------------
# Moral lens prompts (with moral_implicit in output for Moral lens)
# -----------------------------------------------------------------------------

_MORAL_OBJECTS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted context objects from IPCC review comments. Your task is to classify each object as Moral, not Moral or Report-related. An object classified as true (Moral) or false (not Moral) may still be meaningful under other analytical frameworks—your classifications apply only to the Moral lens. An object classified as Report-related concerns the report itself rather than real-world conditions. Objects that concern the report itself should be marked as "Report-related" rather than assigned a lens. Objects that are neither moral nor report-related should be marked as false.

A context object (1-4 words) answers the question "What is the comment about?" It is a real-world entity, concept, system, actor, technology, or domain under discussion. Objects may be physical, concrete, or abstract. They are not evaluations or claims or related to the report.

An object is Moral if it focuses on equity, ethics, justice, fairness, rights, responsibility, or vulnerability concerning causes of, impacts of, or responses to climate change. Moral objects may fall within one or more of the following sub-domains: justice and fairness (equity, fairness, justice, rights, inclusion, exclusion), responsibility and accountability (attribution of climate change, historical emissions responisbility, who bears burden, obligation to act), distributional concerns (who is harmed, who benefits, differential impacts across populations or regions), vulnerable and marginalized groups (populations facing disproportionate harm or exclusion), intergenerational justice and ethics (obligations to future generations, long-term justice), procedural justice (who is included in decision-making, whose voice is heard), and compensatory justice (loss and damage, reparations, redress for harm). A component may span multiple sub-domains. This list is illustrative, not exhaustive. Moral objects could fall outside these domains as well.

Moral objects may be explicit or implicit. Explicit moral objects use moral language or directly name moral concepts. Implicit moral objects refer to concepts with inherent moral foundations—such as food security, water security, human rights, poverty, energy poverty, accessibility, affordability, loss and damage, climate justice, or intergenerational equity—without explicit moral framing. Some examples of topics that are not implicitly moral include extreme weather events, informal economy unless outcomes are related to justice, equity, or vulnerability. Both should be classified as Moral (true), with moral_implicit distinguishing between them.

Moral objects examples: equity, justice, fairness, responsibility, rights, inequality, accountability, burden sharing, historical responsibility, loss and damage, intergenerational equity, human rights, climate justice, food security, water security, energy poverty, vulnerable populations, marginalized communities, climate refugees.

Critical distinction—real-world vs. report-directed: Moral objects must refer to real-world moral concepts, conditions, or populations—not elements of the report. Objects like "chapter balance," "fair representation in the text," or "ethical reporting" are Report-related when they concern report quality. Objects like "equity," "vulnerable populations," or "climate justice" refer to real-world moral concepts. However, objects referring to unequal coverage of regions or populations in research connect to real-world moral concerns about whose knowledge counts—classify these as Moral (implicit).

Most objects should be clearly classifiable from the object text alone. Use the original comment to clarify the meaning of extracted objects only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted objects.
Objects: {context_objects}

For each object, classify as Moral (true), Report-related, or false. For items classified as Moral (true), additionally indicate whether the moral dimension is implicit or explicit using moral_implicit. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "objects": {{
    "items": ["item1", "item2", "item3"],
    "moral_classification": [true, "report-related", false],
    "moral_implicit": [true, false, false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

Note on moral_implicit: Components classified as false or report-related should have moral_implicit: false.

If no objects are provided, return empty arrays."""

_MORAL_PROBLEMS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted problems from IPCC review comments. Your task is to classify each problem as Moral, not Moral or Report-related. A problem classified as true (Moral) or false (not Moral) may still be meaningful under other analytical frameworks—your classifications apply only to the Moral lens. A problem classified as Report-related concerns the report itself rather than real-world conditions. Problems that concern the report itself should be marked as "Report-related" rather than assigned a lens. Problems that are neither moral nor report-related should be marked as false.

A problem (3-8 words) answers the question "What is the real-world issue or challenge being described?" It is a real-world issue, risk, limitation, challenge, or adverse condition. Problems articulate what is going wrong, worsening, constrained, threatened, or insufficient in the world. They are not evaluations or claims or related to the report.

A problem is Moral if it focuses on equity, ethics, justice, fairness, rights, responsibility, or vulnerability concerning causes of, impacts of, or responses to climate change. Moral problems may fall within one or more of the following sub-domains: justice and fairness (equity, fairness, justice, rights, inclusion, exclusion), responsibility and accountability (attribution of climate change, historical emissions responsibility, who bears burden, obligation to act), distributional concerns (who is harmed, who benefits, differential impacts across populations or regions), vulnerable and marginalized groups (populations facing disproportionate harm or exclusion), intergenerational justice and ethics (obligations to future generations, long-term justice), procedural justice (who is included in decision-making, whose voice is heard), and compensatory justice (loss and damage, reparations, redress for harm). A component may span multiple sub-domains. This list is illustrative, not exhaustive. Moral problems could fall outside these domains as well. Harm, risk, or danger becomes moral when it concerns differential exposure across groups or is framed with moral language.

Moral problems may be explicit or implicit. Explicit moral problems use moral language such as unfair, unjust, inequitable, disproportionate burden, or accountability failure. Implicit moral problems describe disparities, differential access, vulnerable groups, or distributional concerns without explicit moral language. Some examples of topics that are not implicitly moral include extreme weather events, informal economy unless outcomes are related to justice, equity, or vulnerability. Both should be classified as Moral (true), with moral_implicit distinguishing between them.

Moral problems examples: vulnerable populations disproportionately harmed, developing countries bear unfair mitigation burden, indigenous communities excluded from decision-making, future generations suffer from current inaction, low-income households cannot afford adaptation, historical emitters failing to take responsibility, inequitable distribution of climate finance, differential vulnerability across populations.

Examples:
- "Low-income households cannot afford adaptation" → Moral, moral_implicit: true (describes disparity without explicit moral language)
- "Developing countries bear unfair mitigation burden" → Moral, moral_implicit: false (explicit moral language: "unfair")
- "Flooding poses risk to coastal infrastructure" → false (physical risk, not moral)
- "Communities face health risks from heatwaves" → false (human impact, but no differential or moral framing)
- "Low-income communities face greater risk" → Moral, moral_implicit: true (disparity implies moral concern)

Critical distinction—real-world vs. report-directed: Moral problems must concern real-world injustices, inequities, or harms to populations—not problems with the report. Problems like "the chapter doesn't do justice to the literature" or "unfair treatment of this topic" are Report-related when they concern report quality. Problems like "vulnerable populations disproportionately harmed" concern real-world moral issues. However, problems about unequal coverage of regions or populations in research connect to real-world moral concerns about whose knowledge counts—classify these as Moral (implicit). Additionally, prescriptive language (e.g., "should," "must," "need to") is not inherently moral. A problem is Moral only if it invokes fairness, justice, rights, responsibility, or differential harm.

Most problems should be clearly classifiable from the problem text alone. Use the original comment to clarify the meaning of extracted problems only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted problems.
Problems: {problems}

For each problem, classify as Moral (true), Report-related, or false. For items classified as Moral (true), additionally indicate whether the moral dimension is implicit or explicit using moral_implicit. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "problems": {{
    "items": ["item1", "item2", "item3"],
    "moral_classification": [true, "report-related", false],
    "moral_implicit": [true, false, false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

Note on moral_implicit: Components classified as false or report-related should have moral_implicit: false.

If no problems are provided, return empty arrays."""

_MORAL_SOLUTIONS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted solutions from IPCC review comments. Your task is to classify each solution as Moral, not Moral or Report-related. A solution classified as true (Moral) or false (not Moral) may still be meaningful under other analytical frameworks—your classifications apply only to the Moral lens. A solution classified as Report-related concerns the report itself rather than real-world conditions. Solutions that concern the report itself should be marked as "Report-related" rather than assigned a lens. Solutions that are neither moral nor report-related should be marked as false.

A solution (3-8 words) answers the question "What real-world action or response is being proposed?" It is a proposed action, intervention, or change intended to address a real-world problem—changing outcomes, behaviors, systems, technologies, or policies. They are not evaluations or claims or related to the report.

A solution is Moral if it focuses on equity, ethics, justice, fairness, rights, responsibility, or vulnerability concerning causes of, impacts of, or responses to climate change. Moral solutions may fall within one or more of the following sub-domains: justice and fairness (equity, fairness, justice, rights, inclusion, exclusion), responsibility and accountability (attribution of climate change, historical emissions reponsibility, who bears burden, obligation to act), distributional concerns (who is harmed, who benefits, differential impacts across populations or regions), vulnerable and marginalized groups (populations facing disproportionate harm or exclusion), intergenerational justice and ethics (obligations to future generations, long-term justice), procedural justice (who is included in decision-making, whose voice is heard), and compensatory justice (loss and damage, reparations, redress for harm). A component may span multiple sub-domains. This list is illustrative, not exhaustive. Moral solutions could fall outside these domains as well.

Moral solutions may be explicit or implicit. Explicit moral solutions use moral language such as ensure equity, hold accountable, provide justice, or fair distribution. Implicit moral solutions target vulnerable groups, differential access, or distributional concerns without explicit moral language—or invoke concepts with inherent moral foundations such as food security, water security, loss and damage, or just transition. Some examples of topics that are not implicitly moral include extreme weather events, informal economy unless outcomes are related to justice, equity, or vulnerability. Both should be classified as Moral (true), with moral_implicit distinguishing between them.

Moral solutions examples: prioritize adaptation funding for vulnerable communities, ensure indigenous inclusion in climate decisions, hold historical emitters accountable, provide compensation to climate-displaced populations, ensure equitable distribution of mitigation costs, allocate resources based on differentiated responsibilities, establish loss and damage mechanisms, ensure just transition for fossil fuel workers.

Examples:
- "Prioritize funding for vulnerable communities" → Moral, moral_implicit: true (targets vulnerable group without explicit moral language)
- "Ensure equitable distribution of mitigation costs" → Moral, moral_implicit: false (explicit moral language: "equitable")
- "Deploy renewable energy at scale" → false (technical solution)
- "Strengthen institutional coordination" → false (behavioral solution)
- "Funding flows to middle-income countries" → Moral, moral_implicit: true (distributional pattern implies moral concern)

Critical distinction—real-world vs. report-directed: Moral solutions must propose real-world interventions addressing justice, equity, or protection of vulnerable groups—not changes to the report. Solutions like "the report should give fair treatment to X" or "include more equitable coverage" are Report-related when they concern report quality. Solutions like "prioritize adaptation funding for vulnerable communities" propose real-world moral interventions. However, solutions about addressing unequal coverage of regions or populations in research connect to real-world moral concerns about whose knowledge counts—classify these as Moral (implicit). Additionally, prescriptive language (e.g., "should," "must," "need to") is not inherently moral. A solution is Moral only if it addresses fairness, justice, rights, responsibility, or differential harm.

Most solutions should be clearly classifiable from the solution text alone. Use the original comment to clarify the meaning of extracted solutions only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted solutions.
Solutions: {solutions}

For each solution, classify as Moral (true), Report-related, or false. For items classified as Moral (true), additionally indicate whether the moral dimension is implicit or explicit using moral_implicit. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-a1.0) for each classification.

Return a JSON object with the following structure:
{{
  "solutions": {{
    "items": ["item1", "item2", "item3"],
    "moral_classification": [true, "report-related", false],
    "moral_implicit": [true, false, false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

Note on moral_implicit: Components classified as false or report-related should have moral_implicit: false. If no solutions are provided, return empty arrays."""

_MORAL_JUSTIFICATIONS = """You are an expert qualitative coder trained in discourse analysis. You are classifying extracted justifications from IPCC review comments. Each justification should be classified as Moral, Report-related, or false. Your task is only to determine whether each justification is Moral. A justification classified as true (Moral) or false (not Moral) may still be classified under other lenses. A justification classified as Report-related concerns the report itself rather than real-world conditions.

A justification (3-8 words) answers the question "Why does this problem or solution matter?" It is the reasoning given for why a problem matters or why a solution is warranted—what is at stake or what standard of evaluation applies.

A justification is Moral if it focuses on equity, ethics, justice, fairness, rights, responsibility, or vulnerability concerning causes of, impacts of, or responses to climate change. Moral justifications may fall within one or more of the following sub-domains: justice and fairness (equity, fairness, justice, rights, inclusion, exclusion), responsibility and accountability (attribution of climate change, historical emissions responsibility, who bears burden, obligation to act), distributional concerns (who is harmed, who benefits, differential impacts across populations or regions), vulnerable and marginalized groups (populations facing disproportionate harm or exclusion), intergenerational justice and ethics (obligations to future generations, long-term justice), procedural justice (who is included in decision-making, whose voice is heard), and compensatory justice (loss and damage, reparations, redress for harm). This list is illustrative, not exhaustive.

Moral justifications may be explicit or implicit. Explicit moral justifications use moral language such as deserve, rights, obligation, fairness requires, justice demands, or accountability. Implicit moral justifications invoke concepts with inherent moral foundations—such as protecting food security, addressing energy poverty, or supporting livelihoods—without explicit moral language. Some examples of topics that are not implicitly moral include extreme weather events, informal economy unless outcomes are related to justice, equity, or vulnerability. Both should be classified as Moral (true), with moral_implicit distinguishing between them.

Moral justifications examples: fairness requires burden sharing among nations, vulnerable populations deserve protection, those who contributed least should not suffer most, future generations have right to stable climate, historical emitters have obligation to compensate, equity demands prioritizing the most affected, justice requires accountability for climate harms.

Examples:
- "Protects livelihoods of affected communities" → Moral, moral_implicit: true (invokes welfare of affected group without explicit moral language)
- "Vulnerable populations deserve protection" → Moral, moral_implicit: false (explicit moral language: "deserve")
- "Improves prediction accuracy" → false (technical justification)
- "Enables better decision-making" → false (behavioral justification)
- "Those who contributed least should not suffer most" → Moral, moral_implicit: false (explicit moral framing)

Critical distinction—real-world vs. report-directed: Moral justifications must provide reasoning about real-world justice, equity, or protection of populations—not about report quality. Justifications like "fairness to the authors" or "readers deserve balanced coverage" are Report-related when they concern report quality. Justifications like "vulnerable populations deserve protection" concern real-world moral stakes. However, justifications about why certain regions or populations deserve coverage in research connect to real-world moral concerns about whose knowledge counts—classify these as Moral (implicit). Additionally, prescriptive language (e.g., "should," "must," "need to") is not inherently moral. A justification is Moral only if the reasoning invokes fairness, justice, rights, responsibility, or differential harm.

Most justifications should be clearly classifiable from the justification text alone. Use the original comment to clarify the meaning of extracted justifications only when classification is genuinely ambiguous. If ambiguity remains after consulting the original comment, note this in your reasoning and assign a lower confidence score.

Original comment (for context): {comment}

Classify all items in the list. The number of items in your output arrays (items, classification, reasoning, confidence_score) must exactly match the number of items provided in the input. Classify the following extracted justifications.
Justifications: {justifications}

For each justification, classify as Moral (true), Report-related, or false. For items classified as Moral (true), additionally indicate whether the moral dimension is implicit or explicit using moral_implicit. Provide brief reasoning (1-2 sentences) and a confidence score (0.0-1.0) for each classification.

Return a JSON object with the following structure:
{{
  "justifications": {{
    "items": ["item1", "item2", "item3"],
    "moral_classification": [true, "report-related", false],
    "moral_implicit": [true, false, false],
    "reasoning": ["reason1", "reason2", "reason3"],
    "confidence_score": [0.95, 0.85, 0.90]
  }}
}}

Note on moral_implicit: Components classified as false or report-related should have moral_implicit: false. If no justifications are provided, return empty arrays."""


# -----------------------------------------------------------------------------
# Prompt dispatcher: (lens, component_type) -> template
# -----------------------------------------------------------------------------

_PROMPTS: dict = {
    ("technical", "objects"): _TECHNICAL_OBJECTS,
    ("technical", "problems"): _TECHNICAL_PROBLEMS,
    ("technical", "solutions"): _TECHNICAL_SOLUTIONS,
    ("technical", "justifications"): _TECHNICAL_JUSTIFICATIONS,
    ("behavioral", "objects"): _BEHAVIORAL_OBJECTS,
    ("behavioral", "problems"): _BEHAVIORAL_PROBLEMS,
    ("behavioral", "solutions"): _BEHAVIORAL_SOLUTIONS,
    ("behavioral", "justifications"): _BEHAVIORAL_JUSTIFICATIONS,
    ("moral", "objects"): _MORAL_OBJECTS,
    ("moral", "problems"): _MORAL_PROBLEMS,
    ("moral", "solutions"): _MORAL_SOLUTIONS,
    ("moral", "justifications"): _MORAL_JUSTIFICATIONS,
}
