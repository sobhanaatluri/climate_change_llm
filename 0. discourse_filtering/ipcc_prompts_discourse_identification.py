"""
IPCC Comment Classification Prompts - Discourse Identification
===============================================================

This module contains all 11 category prompt creation functions for classifying
IPCC review comments. Each function takes a comment and response text and returns
a fully formatted prompt with examples and specifications from the IPCC PDF.

Categories (in processing order):
1. Reference-related
2. Stylistic
3. Editorial
4. Metacomment
5. Non-comment
6. Review Process
7. Appreciative
8. Data/factual
9. Concept Definition
10. Observation
11. Substantive

Author: Sho
Date: December 2024
"""


def create_reference_related_prompt(comment: str, response_text: str) -> str:
    """Create the reference-related detection prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Reference-related comments are those that mention references, citations, or bibliographic elements without making substantive arguments about climate change content or referring to the topics being covered. References may include published academic papers, white papers, reports, or other citable sources.

If a comment mentions references but also includes substantive mention or discussion of climate change related topics, findings, impacts, methodologies, or arguments, classify it as "na" (not reference-related). A comment is not reference-related if it contains substantive climate discourse beyond simply naming references, citations, or links. Substantive discourse means any discussion of climate change or climate-related phenomena, their causes, effects, responses, evidence, or interpretations. Comments that discuss or argue about indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice) that engage with the scholarly content, arguments, or evidence are also substantive. 

Subtypes of Reference-Related Comments:
● Reference suggestion: The commenter suggests adding/simply provides one or more references without providing substantive argumentation about the climate change content. The commentor's focus is on the reference(s) only, not on the scientific claims or climate change discourse.
● Reference correction: The commenter identifies and corrects errors in existing citations, including but not limited to wrong author name, incorrect year, broken DOI, wrong page numbers, citing too many references than necessary.
● Reference request: The commenter asks for additional references or sources to be provided without suggesting specific ones.
● Repetition: The commenter notes that references have been cited multiple times or duplicated inappropriately.
● Arrangement/structure: The commenter addresses how references are organized, formatted, or arranged including but not limited to alphabetical order, numbering sequence, formatting style. This subtype is for commentors who explicitly mention references ONLY and is NOT about the general structure of the content or the report. 

Examples of Reference suggestion comments:
● "Keenlyside et al. 2008, also show improvements in the Pacific"
● "Reference: Zhang ZB, 2012. Biological consequences of global change: opportunities and challenges. Integrative Zoology, 7: 111112 Xu L, Liu Q, Stige LC et al. (2011). Nonlinear effect of climate on plague during the third pandemic in China. PNAS 108, 102149. Tian H., Stige L. C., Cazelles B., Kausrud K. L., Svarverud R., Stenseth N. C.* and Zhang,Z.B.*. 2011.Reconstruction of a 1,910-y-long locust series reveals consistent associations with climate fluctuations in China. PNAS, 108: 1452114526. Ma (1958) The population dynamics of the oriental migratory locust (Locusta migratoria manilensis) in China. Acta Entomol Sin 8:140. Ma S, Ding Y,Li D (1965) Study on long-term prediction of locust population fluctuations. Acta Entomol Sin 14:319338. Stige LC, Chan KS,Zhang Z, Frank D, Stenseth NC (2007) Thousand-year-long Chinese time series reveals climatic forcing of decadal locust dynamics. Proc Natl Acad Sci USA 104:1618816193. Zhang Z, et al. (2009) Periodic temperature-associated drought/flood drives locust plagues in China. Proc R Soc Lond Ser B Biol Sci 276:823831. Jiang G, Zhao T, Liu J, Xu L, Yu G, He H, Krebs CJ, Zhang Z (2011). Effects of ENSO-linked climate and vegetation on population dynamics of sympatric rodent species in semi-arid grasslands of Inner Mongolia, China. Canadian Journal of Zoology 89, 678691. Christensen JH, Hewitson B, Busuioc A et al. (2007). Regional climate projections. In: Solomon S, Qin D, Manning M et al., eds. Climate Change 2007: The Physical Science Basis. Contribution of Working Group I to the Fourth Assessment Report of the Intergovernmental Panel on Climate Change. Cambridge University Press, Cambridge, UK, pp. 847940"
● "this is first analyzed and mentioned in cheng et al. 2019 science paper and then assessed/confirmed in srocc."

Examples of reference correction comments:
● "Update reference details for Purkey and Johnson (2011)"
● "The paper is now accepted, with the modified title 'Calculation of joint PDFs for climate change with properties matching recent Australian projections'. Note that the author initials are 'I. G.' "
● "houghton and nassikas (2018); check year of issue"
● "there is a tendancy to cite very many papers to support key points. i suspect that in many cases not all the citations included are absolutely necessary to support the findings and that judicious thinning may be appropriate. as an assessment and not a review it is only necessary to quote the key papers supporting a point being made - there is no need to be comprehensive. there is also in some sections a propensity for self-citation which should be avoided to the extent possible."

Examples of Reference request comments:
● "references lacking"
● "Does this mean that this last statement is a conjecture of the author team? Please support this with references to the literature, express formally as a finding of the author team with appropriate calibrated uncertainty language and literature support, or delete."

Examples of Repetition comments:
● "Duplicated references Cogley 2009a nd 2009c"

Examples of Arrangement/structure comments:
● "references in chronological order"

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "reference-related" or "na"
● issue: The specific subtype if comment_type is "reference-related": "reference suggestion", "reference correction", "reference request", "repetition", or "arrangement/structure". Use "na" if comment_type is "na". If multiple issues apply, select the primary issue.
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""


def create_stylistic_prompt(comment: str, response_text: str) -> str:
    """Create the stylistic classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Stylistic comments address presentation, labeling, spellings, formatting, and grammatical language usage without making substantive arguments about climate change content. These comments focus on how information is presented rather than what information is presented.

If a comment addresses stylistic elements but also includes a mention or substantive discussion of climate change findings, impacts, methodologies, or arguments, classify it as "na" (not stylistic). A comment is not stylistic if it contains substantive climate discourse beyond the presentation or formatting issues. Substantive discourse means any discussion of climate change or climate-related phenomena, their causes, effects, responses, evidence, or interpretations. Comments that discuss or argue about indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice) that engage with the scholarly content, arguments, or evidence are substantive and not stylistic. 

Subtypes of Stylistic Comments:
● Grammar: The commenter identifies or corrects grammatical errors, sentence structure issues, or language usage problems (e.g., subject-verb agreement, tense consistency, article usage, capitalization) without referring to meaning or interpretation of the content. 
● Font/format: The commenter addresses visual formatting elements such as font choices, text styling (bold, italics, underlining), spacing, indentation, or visual presentation of text and elements.
● Labeling: The commenter ONLY addresses titles, headings, captions, axis labels, legends. These are not suggestions for wording alternatives in the text or even editorial corrections. 
● Spelling/typo: The commenter identifies spelling errors, typographical mistakes, or incorrect word usage that are clearly unintentional errors rather than substantive issues.
● Punctuation: The commenter addresses punctuation marks, punctuation placement, spacing around punctuation, or punctuation style issues (this includes but is not limited to comma usage, parentheses, hyphens, colons).
● Units: The commenter addresses measurement units, unit conversions, unit formatting, or consistency in how units are expressed (this includes but is not limited to cubic meters vs. m³, km vs. kilometers).

Examples of Grammar comments:
● "sentence construction erroneous"
● "it doesn't make sense to write 'there is medium evidence whether northern permafrost regions are currently releasing additional methane and co2'. replace 'whether' with 'that'? (but ensure consistency with srocc)."
● "replace "much large" by "larger"."

Examples of Font/format comments:
● ""medium confidence" should be italicized for clarity."
● "in the second last column "Temp. Change (¬∞C century-1)" the left digits are too close to the border and partially covered by it"
● "There is no stippling on these plots as suggested in the legend. Presumably there should be if you are adapting the Sillmann et al. 2012 analysis (if you are plotting 5% significance level). There also appears to be something strange with the masking of the plots e.g. many coastlines, Indonesia, New Zealand are missing and the masking appears somewhat different to that shown in e.g. Fig. 12.23 (not sure if this is an optical illusion though). "
● "the upper panel should be the mirror image of what it is. this would result in a figure that's much easier to interpret: temperature would increase moving from left to right along the x-axis and the thermal performance curve would be plotted as expected (see figs. 3.10 and 3.11). if the goal is to have the upper panel match the two lower images, i recommend mirroring them, too."

Examples of Labeling comments:
● "the legend could be more complete. it could be said that the figure deals with observations (or reanalysis). the significance could be discussed (it that the black crosses?) etc."
● "please consider highlighting the rkrs in a box or with numbers or names. this would help with referencing to the points in the text."
● "Suggest to change the heading of subsection 24.2.1. to Climate change, variability and extreme weather events to be consistentwith the actual text."

Examples of Spelling/typo comments:
● "Section 9.4.5.3: Shouldn't it be C4MIP (without the 4 as superscript?)."
● "Relic is spelled incorrectly."
● "pdv = pdo?"

Examples of Punctuation comments:
● "eliminate the extra space between pharenthesis and comma."
● "delete comma before and. this is poor style and can lead to confusion in the meaning of the text."
● "space needed between cycle and were"

Examples of Units comments:
● "please rephrase this sentence. emission index is normally defined per kg-fuel. in this respect the ei is 9 kg/kg. however, relating it to the lower heat content of the fuel the value of x2.6 is correct. at least, include in front of the brackets "for the same lower heat value of the fuel""
● "0.5xxm should be cubic meters?"
● "not kilometre but hectare"

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "stylistic" or "na"
● issue: The specific subtype if comment_type is "stylistic": "grammar", "font/format", "labeling", "spelling/typo", "punctuation", or "units". Use "na" if comment_type is "na". If multiple issues apply, select the primary issue.
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""


def create_editorial_prompt(comment: str, response_text: str) -> str:
    """Create the editorial classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Editorial comments address the structure, organization, clarity, completeness, and presentation logic of content without making substantive arguments about climate change findings, evidence, or interpretations. These comments focus on how scientific information is organized, communicated, and synthesized rather than on the validity or accuracy of the scientific claims themselves.

If a comment addresses editorial elements but also includes substantive discussion of climate change findings, their validity, accuracy, or interpretation, classify it as "na" (not editorial). Note that in rare cases, a comment may address multiple editorial issues; if so, select the primary issue. A comment is not editorial if it contains substantive climate discourse that debates scientific findings, challenges evidence, or argues for different interpretations of climate phenomena or emphasizes climate change related topics. It is also not editorial if wording changes are requested leading to change in meaning, framing or interpretation of the content. Substantive discourse means discussion of climate change or climate-related phenomena, their causes, effects, responses, evidence, or interpretations that go beyond presentation and organization. Comments that discuss or argue about indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice) that engage with the scholarly content, arguments, or evidence are substantive. Note that concept definition comments are also not editorial. Concept definition comments are those that address the need for definitions, explanations, or clarifications of terms, concepts, acronyms, or terminology used in the report. These are simple, straightforward comments asking what specific words or concepts mean, noting that terms are undefined, or requesting that concepts be explained—but do not argue about why particular definitions are important from a climate change perspective. The focus is on understanding terminology and concepts themselves, not on data/numbers or general content organization. 

Subtypes of Editorial Comments:
● Arrangement/structure: The commenter addresses how content is organized, sequenced, or structured within or across sections (e.g., moving paragraphs, reordering sections, restructuring chapters).
● Clarity: The commenter makes simple, generic and vague statements that content is unclear, ambiguous, confusing, difficult to understand or asks for verification, WITHOUT discussing the specific topics or making arguments. Note that editorial clarity comments do not include wording clarifications about concepts, terms, or terminology—those belong in other categories.
● Completeness: The commenter makes generic statements that something is missing, incomplete, or has gaps, WITHOUT specifying what particular climate change content, data, or findings should be added or why they are scientifically necessary
● Consistency: The commenter addresses inconsistencies in terminology, approach, formatting, or presentation across different parts of the report.
● Cross-reference: The commenter suggests adding or correcting references to other parts of the same report.
● Cross-report: The commenter addresses connections, changes, or comparisons between different IPCC assessment reports (e.g., AR5 vs AR6).
● Elaboration: The commenter makes generic requests to expand, develop, provide more detail, or explain further, wihout specifying what particular climate change content should be added or making arguments about scientific claims.
● Emphasis: The commenter makes generic suggestions to highlight, foreground, or draw more attention to existing content, without any context of the topic or arguing about the scientific importance or validity of the content.
● Examples: The commenter makes generic statements about the presence, absence, appropriateness, or quality of examples used to illustrate points, without any context of the topic engaging with the specific climate change content of those examples.
● Source/strength of evidence: The commenter questions or addresses the source of data, the strength of evidence presented, or the basis for claims in a generic editorial manner, without any context of the topic or challenging the scientific validity of the claims or debating the interpretation of evidence.
● Relevance: The commenter makes generic statements questioning whether content belongs, is appropriate, or is necessary, without any context or arguing about the specific climate change reasons why it's irrelevant or inappropriate.
● Repetition: The commenter identifies redundant content, repeated information, or unnecessary duplication across the report.
● Synthesis: The commenter makes generic requests to better synthesize, condense, integrate, or distill information, without any context of topics or discussing what specific climate change findings should be synthesized or how they scientifically relate to each other.
● Uncertainty language: The commenter addresses the use of IPCC-calibrated uncertainty language or the appropriate communication of uncertainty without talking about the topic or climate change-related discussion.
● Wording: The commenter suggests alternative word choices, phrasing, or language to improve communication without mentioning a change in the underlying meaning or interpretation or discussing any direct or indirect climate change issues or topics.

Additionally, editorial wording comments are not concept definition comments. ========================================================================
Understanding "Words" vs "Terms/Concepts"
========================================================================

WORDS (Editorial Wording):
- Simple vocabulary choices: "might", "may", "per capita"
- The meaning of common words are not clear, just suggesting better word choice
- Focus: Which word/phrase should we use?

TERMS/CONCEPTS (Concept Definition):
- Specialized terminology: "heat low", "transient modeling", "grid parity"
- Technical concepts: "type 1 error", "co2-equivalent", "perturbation lifetime"
- Acronyms: "PBI", "SLCF", "AFOLU"
- needs explanation/definition
- Focus: What does this specialized term/concept mean? is the definition for this concept included?

HOW TO TELL THE DIFFERENCE:

Ask: "Does the commenter understand what's being discussed?"
→ YES, just suggesting different words = Editorial Wording
→ NO, asking what a term means = Concept Definition

Ask: "Is this specialized terminology that needs defining?"
→ YES = Concept Definition
→ NO, just common word choice = Editorial Wording

Examples of Arrangement/structure comments:
● "6.2 point 7: the lines 44-47 seems to fit better under the point 6, it does not have much to do with the post-truth society."
● "regarding "how much did sea level rise in past centuries and what is the current trend? " the correct section is 9.6 instead of 9.2"
● "i am not convinced that this splitting of current and predicted impacts is the best choice for your es. it means there is repetition of topics between the two sections, and the flow isn't smooth. consider combining impacts (current and predicted) together while keeping adaptation separate (if necessary), and see if the common topics can include reference to the magnitude of current impacts as well as what is predicted. also see if it is possible to arrange the paragraph topics in some sort of discernable order, for example, ecosystem impacts, food/fibre production (crops, forestry, livestock), pests and diseases, food safety/quality... but even that doesn't quite feel right, i'm not sure what the best arrangement would be to feel logical"

Examples of Clarity comments:
● "it would be clear if the sentence "adjustments in the assessment 29process have been informed by evaluation of its effectiveness through time" was instead "adjustments in the assessment 29process have been informed by evaluation of its effectiveness "
● "table 5.2. consider showing this information in graphical form, perhaps as a set of stacked bars for each decade. there is a lot of information in the table, and it is hard to digest. a histogram would make it much easiser to see at a glance which are the dominant sources and sinks, and how each has changed over time."
● "Concerning what? Which of the above mentioned processes?"
● "The chapter is at least readable but some sort of declared ambition is lacking."

Examples of Completeness comments:
● "IPCC SREX 2012 information is not avaiable"
● "a short assessment of the main results should be provided"
● "incomplete sentence"
● "9) Figures and tables -- The chapter team has developed a compelling and robust set of tables. Where reviewers of the 2nd- order draft suggest possible figures that would complement the text of the assessment, the chapter team is strongly encouraged to consider potential data-rich figures to communicate its assessment."

Examples of Consistency comments:
● "Why suddenly from a neutral level of analysis, the text jumps to an individual lever with he or she. I does notseem right; probably just referring to agents will fit better."
● "I understand that this document is written by multiple authors and therefore differences in writing styles show up. For example, the first sentence in Figure 6.11 (pp 6-130) legend says Atmospheric CO2, CH4, and N2O concentrations history over the last 260 years while the first sentence in Figure 6.13 (pp 6-132) says Trends in the ocean-to-atmosphere flux of CO2 in response to. My point is that these types of descriptions to describe a figure should be standardized throughout the document. So, either the first sentence should be written as History of atmospheric CO2, CH4, and N2O concentrations over the last 260 years or the second sentence should be written as says Ocean-to-atmosphere CO2 flux trends in response to This is probably not something big but If possible, these types of things should be taken care. [Santonu Goswami, Unites States]"
● "fig. 4.27: the figure, as for 4.25, shows results for 2081-2100 only. therefore the caption is wrong."
● "the "soft" and "hard" limit terminology needs to be used more carefully and consistently. at the moment, i don't think that is being done."

Examples of Cross-reference comments:
● "The RFCs are also discussed extensively in Chapter 19; it would be good to establish cross-linkages in this introduction and to ensure that the descriptions of the RFCs and accounts of their history are fully consistent. I wonder if both chapters really need to provide detailed background, as well as an introduction in Chapter 1. Perhaps this would be a good option for a cross-cutting box?"
● "Box 4.1: Coordination with WGI Ch6 and Ch12 is strongly suggested."
● "please add specific chapters of sections for each listed dimension"
● "The current text attributes this excerpt to Sec 10.6, but it appears to be Sec 10.8. Please double-check andcorrect if needed."

Examples of Elaboration comments:
● "It would be preferable to specify which "selected parameters" are meant here."
● "Fig 1, FAQ 5.1: explain method to split temperature change into the four factors"
● "could expand on the uncertainities that have been found"

Examples of Emphasis comments:
● "Table 6.1 and 6.2 are important table and should be treated in SPM, and TS."
● "This is an extremely important point - and it's a key advance since AR4. Please ensure that it is highlighted better, including in the executive summary"
● "FAQ 6.1, Figure 2: suggest to not specifically highlight one single model and thus replace "CLIMBER -2 model" with the more general term "an Earth System Model of Intermediate Complexity"."

Examples of Examples comments:
● "freshwater examples are grossly underpresented"
● "Examples of what? This is a new paragraph"
● "I agree with the statement but a couple of examples might help the reader"

Examples of Source/strength of evidence comments:
● "this whole section is quite weak. probably the weakest part of the chapter."
● "the source of the text "installed wind and solar pv capacity has increased substantially in recent years. combined they constituted 9% of global electricity generation in 2020" cannot be found in the main text (ch.6). please check."
● "what is the source of the data on which the table is based?"

Examples of Relevance comments:
● "I am not sure how useful Table 3.1 is. It takes a lot of space and doesn't say much."
● "Regarding the statement, "The balance of evidence suggests that autoconversion likely scales with approximately the inverse square root of droplet concentration and that liquid water path has significantly more leverage over precipitation than does droplet concentration.": If the report is going to say this in the end, the detailed description of studies regarding precipitation susceptibility in the previous paragraph seems unnecessary."
● "Fig 14.1: Does not add anything. Just text in a series of blobs. Suggest include in text."
● "is this sentence climate change related?"

Examples of Repetition comments:
● "sentence is repetitive; remove "due to climate change" at the end of the sentence."
● "much of this text seems like a reworded repeat of earlier text and can be deleted."
● "This box (on ocean acidification seems unnecessary as almost everything here is included in the chapter text, where it is substantially better written!"

Examples of Synthesis comments:
● "The summary is comprehensive, but should be more focused. We propose to highlight the most important key findings from the chapter and decribe those in an easily manner in the executive summary. Furthermore, the key findings related to tipping points should be included in the executive summary"
● "this section is considerably longer and very much more specific than similar sections are for other chapters. a degree of homogenisation would appear warranted. many of them are not really actionable issues."
● "Findings between fiture 6.5 and 6.6 are overlaping. To save space, these figures can be incorporated"
● "GENERAL COMMENTS: I would like to thank the authors for their work on the FOD. When considering the expert review comments received on your chapter and the next round of revisions, I suggest several overall priorities. (1) Keep in mind that the preparation of the SOD is the time to ensure that each section of the chapter presents a comprehensive treatment of relevant literature, and that the Executive Summary presents findings that capture the key insights that arise from the chapter assessment. (2) This is also the time to focus on distilling the chapter text, not just finetuning wording but editing with a critical eye to improving quality by making discussions succinct and synthetic, while still being comprehensive. (3) Crosschapter coordination is also important at this stage, as it should now be possible to identify topics that overlap with other chapters and to coordinate with other chapter teams to minimize that overlap. (4) CrossWorking Group coordination is important as well, and relevant chapter sections should cross reference chapters from the other Working Groups, particularly in the case of statements about changes in mean or extreme climate conditions that are assessed in the contribution of Working Group I. (5) Continue to look for opportunities for the creation of figures that synthesize across results from the literature and/or highlight conceptual themes. (Michael Mastrandrea, IPCC WGIITSU)"

Examples of Uncertainty language comments:
● "throughout this paragraph it's essential to give ranges, not just one value, as the uncertainty is large, eg. fig.4 of rowell et al. (2016, climatic change, 134, 621-633). or at least clarify that the values are an ensemble mean, or from one model, as applicable. otherwise this gives a misleading impression of confidence."
● "confindence and likeliness are not given according to the ipcc rules, this should be checked again."
● "Please add uncertainty statement"
● "In the approach taken for interpreting uncertainty language within paragraphs of the executive summaries and summary for policymakers, the chapter team should assume that all non-bold statements have the same degree of certainty as the bold statement of the paragraph, unless otherwise specified. Thus, the repeated summary terms for evidence and agreement within the non-bold sentences of this paragraph could be deleted, as for the terms on the lines 35-36."

Examples of Wording comments:
● "Word "radiation" is missing from "shortwave radiation". Suggest changing to: " increase absorption of incoming shortwave RADIATION and melt, ...""
● "Separate words "accountable leadership...""
● "Should the word be "identity""
● ""per capita" emissions"
● "Suggest rewriting in the following way:"More recently, it has been noted that the degree of poleward shifting of the jets may be systematically affected by model error (Kidston and Gerber, 2010, for the eddy-driven polar jet; Frederiksen et al., 2010, for the Southern Hemisphere winter-time subtropical jet) with some recent studies indicating that the previous consistency between models may still not indicate robust response due to shared limitations in model domain and associated processes occurring in the middle atmosphere (Morgenstern et al., 2010b; Scaife et al., 2010)."Reference:Frederiksen, J.S., C.S. Frederiksen, S.L. Osbrough and J.M. Sisson, 2010: Causes of changing Southern Hemispheric weather systems. Chapter 8, Managing Climate Change, Eds. I. Jupp, P. Holper and W. Cai, CSIRO Publishing, pp85-98"

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "editorial" or "na"
● issue: The specific subtype if comment_type is "editorial": "arrangement/structure", "clarity", "completeness", "consistency", "cross-reference", "cross-report", "elaboration", "emphasis", "examples", "source/strength of evidence", "relevance", "repetition", "synthesis", "uncertainty language", or "wording". Use "na" if comment_type is "na". If multiple issues apply, select the primary issue.
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""


def create_metacomment_prompt(comment: str, response_text: str) -> str:
    """Create the metacomment classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Metacomments are comments about the reviewer's own commenting activity and are not about the report content or the IPCC authoring process, editorial procedures, or what the authors should do. These comments either cross-reference other comments the reviewer has made or explain the reviewer's own limitations, time constraints, scope, or approach to reviewing. Metacomments do not engage with the substance of the report—neither the climate change content nor the presentation/organization of that content—and they do not address the IPCC authoring or editorial process. These comments reference other comments ONLY. They are not stylistic or editorial or substantive.

Types of Metacomments include:
● Cross-references to the reviewer's own other comments.
● Statements about the reviewer's own limitations, time constraints, or circumstances.
● Statements about the scope or comprehensiveness of the reviewer's own review
● General framing statements about the reviewer's own approach or method

Examples of metacomments:
● "same comment as the previous one"
● "In particular, my comments and suggestions are by no means complete or comprehensive. Other timecommitments preclude my reviewing the entire Report in detail."
● "i have reviewed sections of the report, including the executive summary and introduction, and in particular chapters 3 and 4 which address mitigation matters. based on this review i would like to submit the following comments:"

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "metacomment" or "na"
● issue: Use "none" if comment_type is "metacomment". Use "na" if comment_type is "na"
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""


def create_noncomment_prompt(comment: str, response_text: str) -> str:
    """Create the non-comment classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Non-comments are entries that contain only location references (section numbers, page numbers, line numbers, figure numbers, table numbers, or box numbers) with no actual comment content. These are bare without any feedback, suggestions, observations, or substantive content of any kind. If there is any substantive content beyond the location reference (even a single word of feedback), it is not a non-comment.

Examples of non-comments:
● "10.4.2"
● "section: 5.4.4, page 5-71, lines 5-9:"

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "non-comment" or "na"
● issue: Always "none" for non-comments. Use "na" if comment_type is "na"
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""


def create_review_process_prompt(comment: str, response_text: str) -> str:
    """Create the review process classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Review process comments are about the IPCC's institutional procedures, authoring processes, or review mechanisms and not about the report content itself or the reviewer's own commenting activity (which would be metacomments) or about climate change content or presentation of the report. These comments address how the IPCC operates, how reviews are conducted, how authors are selected or identified, technical aspects of the review submission system, or policies governing the assessment process.

Types of review process comments include:
● Comments about IPCC review procedures (e.g., how reviewers are selected, invited, or how the review process is structured)
● Comments about technical aspects of the review submission process
● Comments about IPCC authoring procedures
● Comments about IPCC institutional policies, IPCC decision-making processes, or IPCC governance
● Suggestions for improving the IPCC review or authoring process 

Examples of review process comments:
● "For the review process, might I suggest in future an accommodation for those with physical challenges in interfacing with Excel. This program interfaces poorly with voice recognition software such as Dragon NaturallySpeaking, creating substantial challenges for those of us who depend entirely on voice recognition for typing."
● "In all previous reports the contributing authors to each chapter have had their nationality / country of residence identified. Is this decision to preclude this information deliberate? Are there potential ramifications for future engagement of certain individuals and / or countries in the process moving forwards if 'national' contributions are no longer recognized in this way? Perhaps it was a decision of IPCC member countries and I missed it.But if it wasn't then careful thought about potential ramifications for national government buy-in and author participation would seem warranted"

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "review process" or "na"
● issue: Always "none" for review process comments. Use "na" if comment_type is "na"
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""

def create_appreciative_prompt(comment: str, response_text: str) -> str:
    """Create the appreciative classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Appreciative comments are positive feedback or praise for the report content, presentation, or both. These comments express approval, commendation, or satisfaction without requesting changes or challenging content. There are no issues or changes explicitly stated. Appreciative comments differ in their level of specificity and substantiation. Appreciative comments of all type HAVE TO contain words of appreciation or positive feedback. These are not observations, where no words of positive feedback or appreciation are used. 

Types of Appreciative Comments:
● Appreciative: Generic positive feedback with no mention of specific topics, content, sections, or elements. These are general statements of praise without identifying what specifically is being praised
● Topic appreciative: Positive feedback that mentions specific climate change related topics, or climate change elements but does not explain or substantiate why the coverage is good or important. The commenter identifies what they appreciate but provides no argumentation about its significance
● Deeper topic appreciative: Positive feedback that mentions specific topics or content and provides substantiation, explanation, or argumentation about why or how the coverage is important, valuable, or well-done. These comments emphasize and reinforce the significance of the content being praised, even if the word "why" isn't explicitly used. The content is substantive and involves discussion of or engagement with climate change or climate-related phenomena, their causes, effects, responses, evidence, or interpretations or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice). 

Examples of appreciative comments:
● "It is a well written consistent text providing solid and up-to-date scientific knowledge."
● "This would seem to be a key finding."
● "Reasonable analysis."
● "compared to srocc, this section is innovative."

Examples of topic appreciative comments:
● "overall excellent synthesis of health impacts literature."
● "ithis is an important sustainable development link with the paris agreement."
● "table 6.8 provides very good overall information for basic questions on cost and performance of ccs"
● "Support -particularly the discussion on need for iterative risk management strategies"

Examples of deeper topic appreciative comments:
● "Box 2-2 is beautiful. It highlights that the engagement of stakeholder perspectives and knowledge in the adaptation planning process is feasible and can be eminently succesful"
● "This chapter is a well thought out "tour-de-force" of all the AFOLU mitigation (and adaptation) options and consequences. This is no mean feat as the complexity of the subject would tax even the most versitile of brains. In particular I am pleased there is some mention of biodiversity considerations throughout. This is important because often biodiversity considerations are secondary to climate mitigation, but should be as maintaining biodiversity in the face of climate change is as much a priority."
● "is written very well and well balanced, also highlighting the trade-off between investment in green house gasmitigation and other important issues such as poverty reduction and so on."
● "this reflects the links between climate change, ecosystem change, health and adaptation.' this is a key sentence and the connections between climate change, nature and health are perhaps made more powerfully than in other areas of the spm where information tends to be more siloed."

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table" or "box". Commenters typically explicitly mention if they are referring to a figure, table, box or text. If the comment does not specify a component type, classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the author should take, 0 if not (typically 0 for appreciative comments)
● issue_explicit: 1 if an issue is clearly stated by the commenter, 0 if not (typically 0 for appreciative comments)
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content, 0 if not. Note: For "appreciative" and "topic appreciative", this is typically 0. For "deeper topic appreciative", this is typically 1 because the commenter substantiates why the content is scientifically important or well-done.
● topic_explicit: 1 if there is no argument but a climate change related topic/issue is mentioned, 0 if no argument and no topic is mentioned.
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "appreciative", "topic appreciative", "deeper topic appreciative", or "na"
● issue: Always "none" for all appreciative comment types. Use "na" if comment_type is "na"
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""

def create_data_factual_prompt(comment: str, response_text: str) -> str:
    """Create the data/factual classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Data/factual comments identify specific issues with data, facts, numbers, or factual statements in the report OR seek factual clarifications, without making significant arguments about climate change topics. These are simple, straightforward comments that point out factual problems, ask what facts mean or refer to, or request clarification about data—but do not argue about why these factual issues are important from a climate change perspective. The focus is on the data and facts themselves (what the numbers are, what they refer to, whether they're present, whether they're correct, whether they're consistent) rather than on what those facts mean scientifically or how they should be interpreted. A comment is classified as data/factual only if it is a simple observation or question about facts/data without arguing about why these factual issues are important. These comments point out factual issues or seek factual clarifications without discussing the implications. If a comment identifies data or factual issues AND includes substantive argumentation about why these issues are important from a climate change or scientific perspective, it is not data/factual.

Comments are not data/factual if it contains substantive climate discourse. Substantive discourse means any discussion of climate change or climate-related phenomena, their causes, effects, responses, evidence, or interpretations or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice) that engage with the scholarly content, arguments, or evidence are substantive. 

Subtypes of Data/Factual Comments:
● Clarity: Factual statements, data, numbers that are unclear, ambiguous, or need specification; or questions seeking clarification about what facts refer to. Clarifications on wording or editorial content are not data/factual.
● Missing information: Data, numbers, timeframes, percentages, or factual information that should be included but is absent
● Accuracy: Factual errors, incorrect numbers, contradictions between statements, or data that doesn't match cited sources
● Consistency: Factual inconsistencies where different numbers, dates, values, or data are used in different parts of the report
● Uncertainty language: Questions or clarifications about what IPCC-calibrated uncertainty language should be applied to factual statements

Examples of Clarity comments:
● "should oh be considered a slcf in opening paragarph above?"
● "50% of what specific portfolio?"
● "Please clarify the definition of a 1 in 100 year coastal flood here. Is this held fixed in the analysis?"

Examples of Missing information comments:
● "use of 2020 values would be much more useful"
● "please show the time for a recent switch" of pdo."
● "Give als percentage for megacities as done for other city types below"

Examples of Accuracy comments:
● "is the ar5 uncertainty range correct? according to myhre et al 2013b, "rf for co2 alone is 1.82 (1.63 to 2.01) wm-2" for 1750-2011"
● "not applicable to africa."

Examples of Consistency comments:
● "The radiative forcing discussed in Chapter 8 refers to the period from 1750 to 2011. However, most CMIP5 historical simulations start from 1850 to 2005. Should the text be consistent with the CMIP5 period."
● "Why does this sentence introduce a new start year for the claimed warming? At various points in this WGI contribution we've seen 1950s, "mid twentieth century", 1970 and 1979. Some consistency please!"

Examples of Uncertainty language comments:
● "What level of confidence/agreement on this statement."

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "data/factual" or "na"
● issue: The specific subtype if comment_type is "data/factual": "clarity", "missing information", "accuracy", "consistency", or "uncertainty language". Use "na" if comment_type is "na"
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""

def create_concept_definition_prompt(comment: str, response_text: str) -> str:
    """Create the concept definition classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Concept definition comments are those that address the need for definitions, explanations, or clarifications of terms, concepts, acronyms, or terminology used in the report. These are simple, straightforward comments asking what specific terms or concepts mean, noting that terms are undefined, or requesting that concepts be explained—but do not argue about why particular definitions are important from a climate change perspective. The focus is on understanding terminology and concepts themselves, not on data/numbers or general content organization. A comment is classified as concept definition only if it addresses the need to define, explain, or clarify terminology or concepts. Reviewers may propose or suggest their own interpretation of concepts to help clarify what needs defining. This does not count as argumentation unless they argue about why that particular definition is important. If a comment requests concept definitions or term clarifications AND includes substantive argumentation about why particular definitions are important from a climate change perspective, it is not concept definition. Concept definitions are also NOT requests for meanings of words that are not concepts or terms. 

Comments are not concept definition if it contains substantive climate discourse. Substantive discourse means any discussion of climate change or climate-related phenomena, their causes, effects, responses, evidence, or interpretations or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice) that engage with the scholarly content, arguments, or evidence are substantive.

Additionally, concept definition comments are not editorial wording comments. ========================================================================
Understanding "Words" vs "Terms/Concepts"
========================================================================

WORDS (Editorial Wording):
- Simple vocabulary choices: "might", "may", "per capita"
- The meaning of common words are not clear, just suggesting better word choice
- Focus: Which word/phrase should we use?

TERMS/CONCEPTS (Concept Definition):
- Specialized terminology: "heat low", "transient modeling", "grid parity"
- Technical concepts: "type 1 error", "co2-equivalent", "perturbation lifetime"
- Acronyms: "PBI", "SLCF", "AFOLU"
- needs explanation/definition
- Focus: What does this specialized term/concept mean? is the definition for this concept included?

HOW TO TELL THE DIFFERENCE:

Ask: "Does the commenter understand what's being discussed?"
→ YES, just suggesting different words = Editorial Wording
→ NO, asking what a term means = Concept Definition

Ask: "Is this specialized terminology that needs defining?"
→ YES = Concept Definition
→ NO, just common word choice = Editorial Wording

Subtypes of Concept Definition Comments:
● Clarity: A concept, acronym, or terminology is unclear, ambiguous, or needs clarification; or questions asking what specific terms or concepts mean. These are not just about words and their meanings. 
● Completeness: A concept, term, acronym, or definition needs to be provided but is missing or absent.
● Elaboration: A concept or term needs deeper explanation, more detail, or further development beyond a simple definition.

Examples of Clarity Comments:
● "the term "heat low" is not clear and should be explained or text altered."
● "is this a new definition of adaptation? or are these desirable attributes of adaptation actions?"
● "It's unclear what is meant by "stringent to 'early' emitters". Can the authors please clarify?"

Examples of Completeness Comments:
● "what are type 1 and type 2 errors? No definition is give"
● "I'm not familiar with the concept of grid parity. May benefit from a short foot note explanation."
● "The acronym "PBI" is never defined."
● "Since there exists a wide variety of understanding of what "land use change" actually is, I would add here right at the beginning a definition. In fact, there is some text on page 23 (lines 10ff) that make a statement to this effect. I suggest to move this paragraph to the beginning of section 6.3.2.2"

Examples of Elaboration Comments:
● "What is "transient modeling" as opposed to "more comprehensive modeling"? This warrants a deeper explanation."
● "the concept of "co2-equivalent" will need to be explained in simple terms in the faq. the emphasis on f-gases vs. nothing on methane seems surprising."

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "concept definition" or "na"
● issue: The specific subtype if comment_type is "concept definition": "clarity", "completeness", "elaboration", or "arrangement/structure". Use "na" if comment_type is "na"
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""


def create_observation_prompt(comment: str, response_text: str) -> str:
    """Create the observation classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Observation comments are declarative statements or arguments about climate change phenomena, findings, or research that do not request any action and do not identify any issues. These comments share information, provide context, or make scientific points without explicitly asking authors to do anything, without explicitly pointing out problems, and without offering praise or appreciation. Observations are characterized by the absence of three elements: (1) no action suggestions or assertions about what authors should do, (2) no issue identification or assertions about what's wrong or needs fixing, and (3) no appreciative language. These are pure information-sharing comments.

Observation comments have no subtypes. All observations are coded with issue: "none".

Key characteristics of observations:
● The reviewer makes statements about climate change phenomena, research findings, or scientific content without requesting changes, additions, corrections, or clarifications
● The reviewer does not identify problems, issues, errors, explicit gaps, or areas needing improvement
● The reviewer does not use appreciative or praise language
● The reviewer provides information or makes arguments about climate change content (argument_explicit will be 1)

Examples of observations:
● "finding of national climate center confirmed that mean temperature of iran in the recent decade of 2008-2017 has been increased by 1.2°C"
● "integration of climate smart landscape management and climate smart agriculture has potential for increasing adaptation, mitigate climate change and improve crop production and income for farmers"
● "hydropower has a large role to play in compensating the intermittency of other renewable energies"
● "water-borne diseases also impact beach activities"

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "observation" or "na"
● issue: Always "none" for observation comments. Use "na" if comment_type is "na"
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""


def create_substantive_prompt(comment: str, response_text: str) -> str:
    """Create the substantive classification prompt."""
    return f"""You are a social science researcher analyzing comments submitted during the IPCC (Intergovernmental Panel on Climate Change) review process. The IPCC produces comprehensive assessment reports on climate change by synthesizing scientific literature and non-academic reports from various disciplines. These reports undergo multiple rounds of expert and government review, during which thousands of reviewers submit detailed comments on draft chapters. Your task is to annotate a large dataset of these review comments.

Substantive comments engage with the scientific, behavioral and moral content, arguments, evidence, methodologies, or interpretations related to climate change. Comments are substantive if they contain any discussion of climate change or climate-related phenomena, their causes, effects, responses, evidence, or interpretations or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice) that engage with the scholarly content, arguments, or evidence. These comments go beyond presentation and formatting to address the substance of climate change—what is claimed, how it's argued, what evidence supports it, how it's interpreted, and whether it's scientifically sound. Substantive comments typically identify specific issues that need to be addressed and often include climate change argumentation.

Unlike other categories that focus on presentation mechanics or information-sharing, substantive comments debate, question, clarify, challenge, or request enhancements to the scientific content itself. They may challenge accuracy, request missing scientific content, question relevance to climate change, argue about framing, or address how findings should be interpreted. Comments may address multiple issues; if so, select the PRIMARY issue.

Subtypes of Substantive Comments:
● Accuracy: Identifies scientific or technical ERRORS, INACCURACIES, CONTRADICTIONS, or MISSTATEMENTS in climate change content, WITH substantive argumentation about WHY it's scientifically or technically wrong (e.g., "Permafrost does not occur over the land but occurs beneath the land surface", "This is not true for Central Europe...the conclusion cannot be drawn from what is written before", "ozone is a greenhouse gas, and chapter 7 indicates that it has a bigger rf than n2o").
● Balance/emphasis: Argues the report gives TOO MUCH or TOO LITTLE emphasis, weight, or representation to certain findings, uncertainties, risks, or perspectives, WITH substantive scientific argumentation about why the current balance or emphasis is problematic from a climate change perspective (e.g., "There is pervasive understatement of the uncertainties regarding sea level projections", "The uncertainty from feedbacks...should be further emphasized", "useful to reemphasize why initial errors grow").
● Arrangement: Suggests REORGANIZING, MOVING, or RESTRUCTURING substantive content between sections, chapters, or parts of the report based on scientific, conceptual, or logical reasoning about where content belongs—not just for presentation flow (e.g., "Consider moving this section to another chapter. This analysis is based on an approach based on impact vulnerability rather than contextual vulnerability").
● Clarity (substantive): Identifies scientific or technical content, arguments, relationships, or explanations that are UNCLEAR, CONFUSING, MISLEADING, or AMBIGUOUS from a scientific/technical perspective, WITH substantive argumentation about WHY the lack of clarity is problematic (e.g., "The 50% number from Kay is really out there. I think it would be ok if clearly identified as being very sensitive to the 'perfect' model assumptions", "The Figure caption...is unclear in several ways...the terms risk and sensitivity need clarification", "This Executive Summary has not been linked to the topic climate change").
● Coherence/synthesis: Identifies lack of LOGICAL CONNECTION, CONSISTENCY, or INTEGRATION between different parts of the scientific argument or content, WITH substantive argumentation. Points out that different pieces don't cohere, contradict each other, aren't properly synthesized, or lack clear relationships (e.g., "Any particular reason why these sectors have been used? If there is, then perhaps it could be explained in the answer", "The authors need to reconcile this list of extensive challenges and gaps...with the prior statements of accumulated and strengthened evidence...How is the reader to connect this?").
● Missing information/completeness: Identifies specific scientific content, evidence, citations, methodologies, considerations, perspectives, examples, data, or topics that are ABSENT or NOT PRESENT, WITH substantive argumentation about why missing content is important. Can use prescriptive framing ("should be added/included/cited") or descriptive framing ("is missing/not covered/absent") (e.g., "Impact of multi-decadal variability should cite Day et. al 2012", "kinship networks...are not covered in the main text", "This section is missing a key point", "optical and GPS surveying should be given as a method").
● Elaboration: Argues existing scientific content, statements, or claims need MORE DETAIL, DEEPER EXPLANATION, FURTHER DEVELOPMENT, or EXPANSION, WITH substantive argumentation about what additional information is needed and why. NOT about missing content entirely, but about existing content that needs more depth (e.g., "'Partial redirection of investments' by how much? An indication has to be given", "Is there any feedback from climate change to land use...and then back to further change?", "fairness - how is this operationalized?").
● Examples: Argues the report needs CONCRETE, SPECIFIC, REAL-WORLD EXAMPLES to illustrate, support, or substantiate general claims or statements, WITH SUBSTANTIVE ARGUMENTATION about WHY examples are necessary from a climate change perspective—not bare requests for examples (e.g., "There is no 'meat' here providing evidence...Let us have some real examples - not superficial half-true statements").
● Framing/interpretation/wording: Challenges or questions HOW content is expressed through word choice, phrasing, or language that affects MEANING, PRECISION, INTERPRETATION, PERSPECTIVE, IMPLICATIONS, or FRAMING. Includes concerns about: vague/imprecise words, missing terminology, misleading impressions, politically charged/normatively loaded/policy-prescriptive language, framing bias, how methodological approaches shape interpretation, or cultural appropriateness of terms (e.g., "'might' and 'may' here is unfortunately rather vague", "this wording does not convey objectivity", "This statement can politically be used to undermine efforts", "This is very close to being policy-prescriptive", "the GBD quantification may give a false impression of mature understanding").
● Reference-related (substantive): Suggests, requests, or discusses references in relation to SPECIFIC TOPICS, CONTENT AREAS, or SCIENTIFIC ARGUMENTS. Can include references suggested with argumentation about their scientific contribution/relevance/limitations, OR references requested to address specific content areas/topics, even without full argumentation (e.g., "the projections of slr have been used by many different adaptation sectors widely, it would be requested to add the projections in ar5/wg1", "Please add a reference on attempts to monetize biodiversity", "see also the method by evin et al. (2019) on partitioning uncertainty").
● Relevance: Questions whether content BELONGS, is APPROPRIATE, NECESSARY, or RELEVANT to a section/chapter/scope. Can include argumentation about scientific focus, policy relevance, or conceptual fit (argument_explicit = 1), OR can identify specific topics whose relevance is questioned without full argumentation (argument_explicit = 0) (e.g., "the discussion of polar amplification...feels too long and detailed, especially since detailed understanding is not required", "stratospheric polar vortex (although may be not so much policy relevant?)", "delete section 5.4.3.8 on religion"). 

Examples of Accuracy comments:
● "I do not agree with 'medium confidence' with respect to permafrost degradation, a 'high confidence' is more justified. Chapter 4 (page 5) says the evidence on present-day permafrost degradation is 'robust'. Also model results agree on significant loss of permafrost areas."
● "Budget lifetime and perturbation lifetime are precise and correct use of the terminology (i.e., the perturbation lifetime is actually the steady-state lifetime of a perturbation put on top of the current state and abundance levels). Please consider updating both values to recently published Prather, Holmes, Hsu analysis (March 2012 GRL) and include uncertainties. Note that the 2012 GRL paper presents a methodology for including all information and propagating uncertainties in lifetimes and current budgets. The specific numbers can/should be updated based on Chapters 2 & 5 & 6 pieces that go into the model for propagating lifetimes, budgets and uncertainties. Currently the CH4 lifetime is 9.1+-0.9 y with pert. lifetime of 12.4+-1.4 y; for N2O these are 131+-10y and 121 +-10 y"
● "other model simulations with a different model have shown that an acceleration of the amoc may not occur with srm (e.g., tilmes et al., 2020). therefore, one needs to point out that these results are from single model studies."
● "this wording implies that the new satellite techniques (a reference to radio occultation) are the only contributor to this finding, when in fact they strengthen evidence from other sources (msu, radiosondes, reanalyses) and thus result in increased confidence in this finding relative to ar5."

Examples of Balance/emphasis comments:
● "Observed and projected rapid warming in high latitudes is likely to substantially alter the global C balance through C and CH4 release from these permafrost systems (see page 57, line 41+.) While this is mentioned in the appropriate chapter sections, the associated uncertainty and very high risk of substantial positive feedback to warming is not adequately represented overall or in the Executive Summary (See for example Schuur et al.2011 Nature 480:32 and other papers by the same author). (FAQ 6.2 is noted). The notion that enhanced vegetation growth can (in the long term) compensate for C losses from permafrost pools that are multiple times the size of biomass pools is not plausible. The uncertainty from feedback of permafrost dynamics and their potential impact on future atmospheric CO2 concentrations should be further emphasized."
● "Important points for sea level projections beyond 2100. Important point for policy makers that should be emphasised."
● "i would emphasize the importance of not delaying actions with a sentence about the economic benefit that the application of adaptation strategies could produce. i suggest to add at line 6 the next sentence: the costs of damages due to climate change is estimated to be up to six time larger than the cost of implementation of efficient adaptation measures (h2020water-2014/2015) references: h2020-water-2014-two-stage research & innovation actions. topic: water innovation: boosting its value for europe. see the link (http://www.2020-horizon.com/water-cycle-under-future-climate-i2053.html)"
● "recycling is important, yes, but this paper fails to acknowledge: the challenge of recycling many battery materials, second-life is also important (and likely to be prioritised over recycling), although this is not referenced here"

Examples of Arrangement comments:
● "Section "13.2.2.1. Projected Impacts by Geographic Region". Given that this chapter is Livelihoods and Poverty consider moving this section to another chapter. This analysis is based on an approach based on impact vulnerability rather than contextual vulnerability, living aside livelihoods analysis and runs the risk of excluding other vulnerable localities. Moreover, the regional chapters of the report already mention several regional examples."

Examples of Clarity comments:
● "It is clear that data coverage is really limiting the ability to constrain and understand changes in precipitation which arguably have the most direct impact on society/livelihood. The authors could make clearer statements on where the limitations of the observing system are greatest due to coverage gaps or larger variability leading to greater uncertainty."
● "The Figure caption for 26-1 and the same text in body of chapter (Page 7, line 31-32) is unclear in several ways. It appears that "risk"being is contrasted with "sensitivity" where the text reads "concentrations of growing populations, infrastructures and sectors in urban areas can be a source of risk" versus "geographic isolation of can be a source of sensitivity." Because the Figure is about population, the terms risk and sensitivity need clarification ( for example is this risk from climate change and how is sensitivity different than vulnerability?) unless it can always be assumed that these terms are used on accordance with the glossary. Finally, the meaning of high dispersion levels is ambiguous. Consider substituting low density if that is meaning."
● "the reason why schistosoma mansoni transmission should increase with global warming is unclear. this would mean an increase in soft water surfaces not followed with a corresponding increase of access to piped water and drainage."
● "the just transition section needs clearer articulation of policy recommendation"

Examples of Coherence/synthesis comments:
● "FAQ 10-1 The answer can be much shorter because essentially it is just saying that energy, water and health services demand and supply will change due to climate change. Recreation areas will also change due to changes in temperature. Any particular reason why these sectors have been used? if there is, then perhaps that could be explained in the answer."
● "The authors need to reconcile this list of extensive challenges and gaps in the science of conducting attribution, especially for regional conditions and extremes, with the prior statements of accumlated and strengthened evidence for human causes of regional trends and climate extremes earlier in this ExSum. How is the reader to connect this last section of the ExSum with the first parapgraph of the ExSum, for instance? Please clarify."
● "ch4 explores simulations in response to future volcanic eruptions, and implications for near term changes. could insights from ch 5 on impacts of eruptions on carbon fluxes be also used in that discussion?"
● "it might be helpful to link this section to chapter 13 section 13.3.2 on landscape o actors and actions, which also discusses transnational networks such as c40 and iclei. a link to 13.3.4 can also be made, which has very similar findings to this section in chapter 14 and also concludes that non-state actors are important in informal ways ('subnational actors' performance derives from indirect effects that, while difficult to quantify, also catalyse action')"

Examples of Missing information/completeness comments:
● "Comments on Table 6.2 and 6.3 on Jain et al. emissions estimates at global and regional scale. While table6.2 mentions Jain et al paper uses SAGE, FAO and RF data for land use change, to estimate emissions, nowhere in the text it has been made clear that Jain et al also consider the effect of land management practice (wood harvest) on emissions. The three LULUC data sets used in Jain et al estimates are actually based on "Meiyappan and Jain (2012), Three distinct global estimates of historical land-cover change and land-use conversions for over 200 years, Frontiers of Earth Science, 6(2), 122-139". These three estimates (Meiyappan and Jain, 2012) used in Jain et al, considers wood harvest and urbanization on top of land use activity - cropland and pasturelands. It is very important to state this information, because estimates of Jain et al are very high for Europe and North America compared to other estimates provided in table 6.3. This difference is explained by lesser C uptake by re-growing forest (primarily from wood harvest) in non-tropical regions due to N limitation. Hence, I kindly request to explicitly state in foot note or elsewhere that the data sets used in Jain et al are based on Meiyappan and Jain (2012), which would encompass wood harvest and urbanization on top of land use change data, rather than only stating the land use data used for calculation."
● "The supplement to Chapter 8 in AR4 provided a highly valuable means of assessing the errors in temperature, precipitation, and the like in individual models as a function of location, altitude, latitude, etc. I would urge a similar supplement to the present chapter."
● "there is no mention on biotic water quality services in this section. however, the biotic components add significantly to this service and should be included. filter feeders are important in water quality control and this is used as a management tool for enclosed coastal areas in some countries. you could add in: broszeit s, hattam c, beaumont n. bioremediation of waste under ocean acidification: reviewing the role of mytilus edulis. marine pollution bulletin. 2016 feb 15;103(1-2):5-14. or references therein. seagrasses, saltmarshes and mangroves are also important in trapping particles and aiding water quality control. please move the information from line 56 on water purification into the provision of water quality section (herivaux et al 2018)."
● "general comment: there are not many solutions presented - e.g. figure 14.6 (p.14-45) mentions use of integrated systems as a solution for livestock, but should equally be the case for crops. further, natural climate solutions are discussed in section 14.3 but without a lot of specificity to agriculture. no mention of crop breeding, though livestock breeds are mentioned."

Examples of Elaboration comments:
● "This section refers to impacts of regional trade agreements on increasing emissions in some countries - how does this relate to UNFCCC targets for these countries?"
● "is the 'timing of impacts' - eg the difference in vulnerability due to (say) longer time horizon issues such as sea level rise as distinct from more immediate vulnerability due to (say) higher intensity rainfall / flooding in urban areas - intended to be picked up in the term 'temporal dimensions' (p10, line 8) - if so, suggest that it is worth expanding to clarify"
● "please elaborate on the heavy dependce on time of hazard- caused by what?"
● "this sentence seems overly simplified and lacks the nuance of the original reference, which looked at not just organic farms but also at farms with high in-field plant diversity. this section could benefit from some additional detail to do the original citation justice."

Examples of Examples comments:
● "There is no 'meat' here providing evidence of some of the absurdities underlying such issues as ethical considerations, claimed co-benefits, and adverse side-effects. Why does the UK planning system claim the simple burning of palm oil in proposed power stations is a use of renewable energy - while disregarding evidence placed before it of associated carbon emissions, deforestation, habitat and species loss? Why are subsidies provided by electricity customers under some regimes so generous that it pays to put up wind turbines where there is little wind, or solar PV roof panels - and larger schemes - where there is little Sun? Why is there no provision for compensation to those adversely affected under some regimes - where are the ethics in that? Let us have some real examples - not superficial half-true statements."

Examples of Framing/interpretation/wording comments:
● "This statement is very close to being policy-prescriptive - " follow clear political vision and agenda " Instead,I recommend using words like "Assessment of effective strategies show""
● "This para is too optimistic with regards to the consequences of nuclear accidents and it seems to minimise therisk and consequences of water contaminatio"
● "this wording is misleading as the cited paper refers to a modeling study, not an actual observation of these changes. additionally, the geographic context of this study is ambiguous as currently written. please clarify that this study is for the mountainous regions of spain"

Examples of Reference-related comments:
● "The reference to the Nunavut mining vulnerability assessment and related Nunavut regional adaptation collaborative should also be made in the Polar chapter (ch 28) - note that in ch 28 FOD there is currently no reference to these initiatives and there should be. Also note that the reports that were produced are available at: http://www.climatechangenunavut.ca/en/project/nunavut-regional-adaptation-collaborative"
● "Please add a reference on attempts to monetize biodiversity benefits."
● "see also the method by evin et al. (2019) on partitioning uncertainty components of an incomplete ensemble of climate projections using data augmentation, https://doi.org/10.1175/jcli-d-18-0606.1"
● "mansuy et al 2019 is important to cite, but as the authors note, the study looks at only one attrribute of a fire regime (i.e., area burned), and looks at all fires associated with human influences, regardless of ignition source. it may be valuable to qualify this citation a bit further based on the authors' own statement regarding its limitations."

Examples of Relevance comments:
● "stratospheric polar vortex (although this last sentence may be not so much policy relevant?)"
● "the key (but rather weak) sod statement is that human influence caused more than half of global warming 2010-2019 relative to 1850-1900; this causes into question the usefulness of cmip6 models and the inappropriate degree of confidence expressed in all sod conclusions. please see general comments #2 and #13 above."

Here is the comment and the author's response. The author's response is only provided as context. Do not use it to produce the output.

Comment: "{comment}"
Response (for context only): "{response_text}"

To classify this comment, first extract all observable features (component, keywords, explicit flags, audience_perception), then determine the comment type and subtype based on the definitions given above and these features, and finally explain your reasoning referencing the definition and the extracted features.

Provide the output as a JSON object ONLY with the following structure:
{{
"component": "<category>",
"change_explicit": "<binary>",
"issue_explicit": "<binary>",
"argument_explicit": "<binary>",
"topic_explicit": "<binary>",
"issue_keywords": ["keyword1", "keyword2"] or [],
"change_keywords": ["keyword1", "keyword2"] or [],
"modal_keywords": ["keyword1", "keyword2"] or [],
"audience_perception": "<binary>",
"appreciative_keywords": ["keyword1", "keyword2"] or [],
"comment_type": "<category>",
"issue": "<category>",
"reasoning": "<string>",
"confidence_score": "<integer>"
}}

Field specifications:
● component: The report element being commented on: "text", "figure", "table", or "box". Commenters typically explicitly mention if they are referring to a figure, table, or box. If the comment does not specify a component type, or uses terms like "section," "chapter," "paragraph," or "line," classify it as "text".
● change_explicit: 1 if the commenter explicitly stated what action the authors should take, 0 if not
● issue_explicit: 1 if the issue is clearly stated by the commenter, 0 if not
● argument_explicit: 1 if the commenter provides explicit reasoning or justification about climate change content direct (e.g., scientific findings, evidence, interpretations, or climate-related phenomena) or indirect climate-related topics (e.g., economics, behavior, policy, governance, adaptation, mitigation, ethics, climate-justice), 0 if not.
● topic_explicit: 1 if there is no argument but a climate change related (direct or indirect) topic/issue is mentioned, 0 if no argument and no topic is mentioned
● issue_keywords: Extract ALL generic problem indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal issues, problems, errors, or concerns. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): missing, unclear, misplaced, irrelevant, confusing, ambiguous, vague, misleading, imprecise, overly-simplified, lacks-nuance, incomplete, lacking, insufficient, weak, absent, incorrect, wrong, error, errors, inaccurate, absurdities, half-true, inconsistent, contradictory, conflicting, duplicated, repetition, repetitive, inappropriate, questionable, superficial, minimise.
● change_keywords: Extract ALL generic action/change indicator words from the comment text (typically 0-12 keywords). Include ONLY generic words that signal requested actions, changes, or recommendations. Do NOT include content-specific terms. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): add, revise, clearer, mention, include, provide, insert, expand, incorporate, modify, change, update, correct, improve, strengthen, enhance, refine, clarify, specify, elaborate, detail, remove, delete, omit, drop, thin, move, reorganize, restructure, reorder, cite, reference, quote, support, replace, check, qualify, avoid.
● modal_keywords: Extract ALL modal/deontic words expressing recommendation, suggestion, obligation, or necessity from the comment text (typically 0-10 keywords). These words indicate the commenter's stance on what should/must/ought to be done. Extract distinct words only (not repeated occurrences). Do not extract from response text. Use [] if none. Examples include (not exhaustive): must, need, necessary, essential, critical, require, imperative, vital, crucial, should, ought, recommend, suggest, propose, advise, encourage, urge, important, could, might, may, consider, perhaps.
● audience_perception: 1 if the commenter explicitly discusses how readers, the audience, or users will interpret, understand, perceive, or receive the information (e.g., "readers will be confused by this," "the audience might misinterpret," "policymakers/decision-makers will find this unclear"), 0 if not. Note: Generic requests for clarity without explicit reference to reader perspective are 0.
● appreciative_keywords: Extract ALL words expressing appreciation, praise, or positive sentiment from the comment text (typically 0-8 keywords). Extract distinct words only. Do not include neutral or negative terms. Do not extract from response text. Use [] if none. Examples include (not exhaustive): excellent, well-written, appreciate, thank, grateful, good, strong, impressive, solid, comprehensive, thorough, detailed, agree, appropriate, correct, suitable, valuable, helpful, useful, important, relevant.
● comment_type: Based on the features extracted above, classify as either "substantive" or "na"
● issue: The specific subtype if comment_type is "substantive": "accuracy", "balance/emphasis", "arrangement", "clarity", "coherence/synthesis", "missing information/completeness", "elaboration", "examples", "framing/interpretation/wording", "reference-related", or "relevance". Use "na" if comment_type is "na". If multiple issues apply, select the PRIMARY issue.
● reasoning: Concise explanation (1 sentence) for the comment_type result, referencing the definition and the specific features that informed your classification
● confidence_score: Integer from 0-100 (100 = completely certain, 0 = very uncertain)

All keyword fields (issue_keywords, change_keywords, modal_keywords, appreciative_keywords) must extract words ONLY from the comment text, and not from the response text.

If you cannot identify a specific subtype for the "issue" field, you MUST set comment_type to "na". The comment_type and issue fields must be consistent—you cannot classify a comment as belonging to this category (comment_type = "[category_name]") while simultaneously being unable to identify which subtype it belongs to (issue = "na"). If the comment does not clearly fit one of the defined subtypes, classify it as "na" for both fields.

Even if comment type and subtype are na, fill in the following fields: component, change_explicit, topic_explicit, issue_keywords, change_keywords, modal_keywords, audience_perception, appreciative_keywords.
"""