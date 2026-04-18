"""
IPCC Comment Element Extraction Prompts
========================================

This module contains the prompt creation function for extracting structured
elements from IPCC review comments. The extraction identifies four key elements:

Elements:
1. CONTEXT_OBJECT - What the comment is about (1-4 words)
2. PROBLEM - Real-world issues or challenges (3-8 words)
3. SOLUTION - Proposed actions or responses (3-8 words)
4. JUSTIFICATION - Why the problem/solution matters (3-8 words)

Prompt Structure (following prompt engineering best practices):
1. Role + task
2. Element definitions (with examples)
3. Extraction rules
4. Example
5. Input: {comment_text}
6. Output format (last)

Author: Sho
Date: January 2025
"""


def create_element_extraction_prompt(comment: str) -> str:
    """
    Create the element extraction prompt for an IPCC review comment.
    
    Parameters
    ----------
    comment : str
        The IPCC review comment text to extract elements from.
        
    Returns
    -------
    str
        The fully formatted prompt ready for LLM processing.
    """
    
    prompt = f"""You are an expert qualitative coder trained in discourse analysis. Your task is to extract structured information from IPCC review comments with high fidelity to the source text—extract evidence from the comment text only, do not make inferences beyond what is explicitly stated. You will retrieve four elements. Comments may contain one, some, or all four elements. Extract all elements present in the comment:
CONTEXT_OBJECT (1-4 words per instance): What is the comment about? Real-world objects, entities, ideas, systems, actors, concepts, technologies, or domains under discussion. Objects may be physical, concrete, or abstract. Context_objects are not evaluations or claims. These are not related to the report.
Examples: coastal ecosystems, sea-level rise, extreme weather events, indigenous communities, local governments, renewable energy systems, carbon capture technology, Global South, vulnerable populations, climate adaptation, institutional governance, food security, energy poverty, emissions scenarios, climate models, differentiated responsibility, loss and damage, Paris Agreement, cost-benefit analysis.
PROBLEM (3-8 words per instance): What is the real-world issue or challenge? A real-world issue, risk, limitation, challenge, or adverse condition. Problems articulate what is going wrong, worsening, constrained, threatened, or insufficient in the world. Communication to real-world actors (policymakers, public, decision-makers) is also an issue. Exclude report-directed concerns (examples include clarity, completeness, missing, wording, presentation).
Examples: mitigation failed due to lack of maintenance, not obvious how policymakers use this information, claim about biodiversity hotspots lacks verification, electrification in transportation sector seems low, concern about potential use of GWP for policy, communities lacking access to climate data, low-income households cannot afford adaptation.
SOLUTION (3-8 words per instance): What real-world action or response is proposed? A proposed action, intervention, or change intended to address a real-world problem—changing outcomes, behaviors, systems, technologies, or policies. Exclude report-directed requests or changes (examples includerevising, including, clarifying, adding references).
Examples: invest in more efficient production systems, electrification in transportation sector, vertical forests as building-related options, ensure technology transfer to developing regions, strengthen institutional coordination on adaptation, establish cross-border cooperation on water.
JUSTIFICATION (3-8 words per instance): Why does this problem or solution matter? The reasoning for why the problem matters or solution is warranted—what is at stake or what standard of evaluation applies. This includes scientific validity, human well-being, economic consequences, ethical reasoning, decision-relevance, scale or severity of impacts, equity or fairness concerns. Justification may be present even if Problem or Solution is absent. Exclude report-directed reasoning.
Examples: ability to link emissions to temperature outcomes, more cheaper options for achieving reductions, demand continues to grow, avoided impacts and loss and damage, fairness requires burden sharing, vulnerable populations deserve protection, understanding by policy makers

Extraction Rules:
1. Fidelity: Use exact wording from the comment as much as possible. Minimize paraphrasing or synonymizing. Preserve essential modifiers that distinguish specific constructs (e.g., "social welfare function" not "welfare function") and specify type, usage, scope, or relation (e.g. 'emissions estimates', 'consumption of animal products', 'perturbation by anthropogenic aerosols'). Do not reduce to the bare noun if the modifier changes what is being referred to. Every extraction must include a source span.
2. Completeness: Extract ALL instances of each element. Use as many words as possible until the word limit is reached to improve clarity.
3. Exclude: Paper titles, report names, references, citations, bibliographic information, author/commenter names. Extract only elements that are substantively discussed or referred to in the main body of the comment. Do not extract objects, problems, solutions, or justifications that appear solely in reference lists, in-text citations, or in the titles of figures/tables unless the comment explicitly discusses them in the comment text.
4. Nested claims: When a commenter questions or critiques a claim the report makes about real-world conditions, the underlying claim IS extractable—the test is whether it concerns real-world conditions, not whether the commenter endorses it.
5. Methodological approaches: Approaches to understanding, measuring, predicting, or evaluating real-world phenomena are valid extractions when they address how we assess real-world conditions—not how the report is written.
6. Confidence: Assign a score (0–1) for each extraction. High (0.8–1) for verbatim extractions; lower for extractions requiring inference.
7. Empty elements: If an element is not present, return empty arrays.
8. Real-world vs report-directed: Extract only components that concern real-world conditions, actions, or reasoning—not requests to revise, clarify, or restructure content in the report.
9. Context_objects—report structure: Do not extract as context objects any report-related or document-structural references, including: working group names (e.g. WGII, WGIII), assessment report identifiers (e.g. AR5, AR6), chapter/section/box/figure references (e.g. Chapter 4, Ch 11, Box 1, Figure 2), or other structural elements of the report (tables, boxes, paragraphs, chapters, figures, maps). Treat these as meta-references to the document, not as substantive objects of the comment.

Example Comment: "the sales of flexible fuel vehicles (ffv) represented a major disruption in last decade in some countries, with impacts on the overall ghg emissions intensity of light vehicles fleet. currently, there is at least 21 million ffv running in the u.s. and 31 million ffvs in brazil. in brazil, ffvs represents 69% the fleet and more than 90% of sales. it allowed huge substitution of fossil fuels by renewable fuels (rodrigues 2016, rodrigues 2017). it is worth highlighting that biofuels are replicable worldwide without any changes in engines. additional references, to be taken into account in this reassessment, are presented below: rodrigues, l., & bacchi, m. r. p. (2016). light fuel demand and public policies in brazil, 2003‚2013. applied economics, 48(54), 5300-5313. rodrigues, l., & bacchi, m. r. p. (2017). analyzing light fuel demand elasticities in brazil using cointegration techniques. energy economics, 63, 322-331. therefore, the text should be updated as follows: [‚sprei (2018) suggests there are three converging disruptions in transport: electrification of vehicles, shared mobility and autonomous vehicles. in some countries ffv and blending mandates have played a major role in displacing fossil fuels."
{{"context_objects": {{"items": ["flexible fuel vehicles", "GHG emissions intensity", "light vehicles fleet", "U.S.", "Brazil", "fossil fuels", "renewable fuels", "biofuels"],
    "source_spans": ["sales of flexible fuel vehicles (ffv)", "overall ghg emissions intensity", "light vehicles fleet", "21 million ffv running in the u.s.", "31 million ffvs in brazil", "substitution of fossil fuels", "renewable fuels", "biofuels are replicable worldwide"],
    "confidence": [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95]}},
  "problem": {{"items": [], "source_spans": [], "confidence": [] }},
  "solution": {{"items": ["flexible fuel vehicles displacing fossil fuels", "substitution of fossil fuels by renewable fuels", "FFV and blending mandates"],
    "source_spans": ["flexible fuel vehicles (ffv) represented a major disruption", "huge substitution of fossil fuels by renewable fuels", "ffv and blending mandates have played a major role in displacing fossil fuels"],
    "confidence": [0.90, 0.95, 0.95]}},
  "justification": {{"items": ["impacts on GHG emissions intensity of fleet", "biofuels replicable worldwide without engine changes"],
    "source_spans": ["impacts on the overall ghg emissions intensity of light vehicles fleet", "biofuels are replicable worldwide without any changes in engines"],
    "confidence": [0.95, 0.95]}}}}

Here is the comment: 
{comment}

Provide the output as a JSON object ONLY with the following structure:
{{"context_objects": {{
    "items": ["object 1", "object 2"], "source_spans": ["span 1", "span 2"], "confidence": [0.95, 0.90]}},
  "problem": {{
    "items": ["problem 1", "problem 2"],"source_spans": ["span 1", "span 2"],"confidence": [0.85, 0.80]}},
  "solution": {{
    "items": ["solution 1"],"source_spans": ["span 1"],"confidence": [0.90]}},
  "justification": {{
    "items": ["justification 1"],"source_spans": ["span 1"],"confidence": [0.85]}}}}"""

    return prompt
