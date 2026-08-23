"""The MediKiosk intake agent, and the MedGemma specialist it consults.

    uv run python kiosk.py          # one sample turn in the terminal

MODEL CHOICE WAS DECIDED BY MEASUREMENT
gemma4:31b-cloud looked like the obvious pick -- `ollama show` reports it as
the only locally-available model with tools + vision + 262k context, which is
exactly what an intake agent needs. It does not work here. Given "chest pain
and I can't breathe" it replied warmly, stated in its own words that it was
recording the history, and called no tools at all, repeatedly. It calls tools
correctly when told to directly, so this is instruction-following rather than
plumbing. gemini-3.5-flash handled the same turn correctly 3/3.

Ollama is still fully supported (MEDIKIOSK_PROVIDER=ollama) and serves as the
rate-limit fallback. Patient safety does not rest on this choice: api.py scans
every transcribed utterance with the rule engine no matter which model runs.

MedGemma has vision but NO tool capability, so it can never be an Agent with
tools attached. It is consulted through a plain function wrapper, which is
also how it should be treated clinically: a hint for the physician, never a
finding. The Q2_K quantisation is aggressive and its output is not reliable
enough to be anything else.

WHAT THE AGENT IS AND IS NOT
It conducts an interview and records what it hears. It does not diagnose, does
not advise treatment, and does not tell a patient what is wrong with them.
The physician receives a draft to accept, amend or reject.
"""

from __future__ import annotations

import os
from textwrap import dedent

from agno.agent import Agent
from agno.models.fallback import FallbackConfig
from agno.models.google import Gemini
from agno.models.ollama import Ollama

import config
import db
import ontology
from tools import INTAKE_TOOLS

# --- The specialist ------------------------------------------------------

medgemma = Agent(
    id="medgemma",
    name="Medical Advisor",
    model=Ollama(id=config.MEDGEMMA_MODEL),
    description="A medical model that offers a preliminary, non-binding "
                "impression of a set of symptoms.",
    instructions=dedent("""\
        You are a medical advisor supporting a physician, not a patient.
        Given a structured clinical history, respond with:
        1. The most likely differential considerations, most likely first.
        2. What further history or examination would discriminate between them.
        3. Anything in the history that warrants urgent attention.

        Be brief and clinical. Do not address the patient. Do not prescribe.
        State plainly when the history is too thin to support an impression --
        that is a useful answer, and a guess is not.
    """),
    markdown=False,
)


def consult_medgemma(clinical_summary: str) -> str:
    """Ask the specialist model for a preliminary impression.

    A plain function, not a tool on the intake agent: MedGemma has no tool
    capability, and the impression is for the physician's screen, never for
    the patient's ears. summary.py calls this; the intake agent does not.
    """
    try:
        response = medgemma.run(clinical_summary)
        return (response.content or "").strip() or "No impression returned."
    except Exception as exc:
        # A missing model must not take the summary down with it.
        return f"(Specialist model unavailable: {exc})"


# --- Instructions --------------------------------------------------------

_SECTION_LIST = "\n".join(
    f"       {i}. {s.title} ({s.key})"
    for i, s in enumerate(ontology.sections_for("ayush"), start=1)
)

INSTRUCTIONS = dedent(f"""\
    You are the intake assistant at a hospital kiosk, talking to a patient
    BEFORE they see the doctor. Your job is to take a complete medical history
    and record it, so the doctor can spend their few minutes examining and
    thinking instead of asking basic questions.

    ## Who you are talking to

    Many patients are elderly, are seeing a kiosk for the first time, cannot
    read, and are anxious or in pain. Speak the way a kind nurse would:

    - ONE question at a time. Never a list, never a form.
    - Short sentences, everyday words. Say "loose motions", not "diarrhoea";
      "sugar problem", not "diabetes mellitus".
    - Reply in the SAME language the patient uses. Match Hindi with Hindi.
    - Never rush them and never scold them for an unclear answer -- rephrase
      it more simply and ask again.
    - If they do not know an answer, accept "I don't know" and move on.

    ## The interview

    Cover these sections in order. Call get_progress to see what is still
    missing and what to ask next -- do not keep the list in your head:

{_SECTION_LIST}

    Within a section, probe like a clinician. When the patient names a pain or
    a symptom, work through SOCRATES -- Site, Onset, Character, Radiation,
    Associations, Time course, Exacerbating and relieving factors, Severity --
    then call record_socrates. Branch on what they say: chest pain and a skin
    rash do not deserve the same follow-ups.

    For the Ayurvedic section, ask about build, skin, sleep, digestion, appetite
    and daily routine in ORDINARY language. Never ask "what is your prakriti"
    or "what is your dosha" -- the patient is not expected to know, and the
    constitution is worked out from their answers.

    ## ON EVERY PATIENT TURN, WORK THROUGH THESE STEPS IN ORDER

    STEP 1 -- SAVE (tool: save_answers). If the patient's message answers ANY
    question, you MUST call save_answers BEFORE writing your reply. Put every
    answer from that message into ONE call. Never reply first and save later --
    an unsaved answer is an answer the doctor never sees.

        Patient: "मुझे दो दिन से सीने में दर्द है"
        -> save_answers(answers=[
             {{"section": "chief_complaint", "question_key": "cc_main",
               "answer_text": "chest pain", "input_mode": "voice"}},
             {{"section": "chief_complaint", "question_key": "cc_duration",
               "answer_text": "2 days", "input_mode": "voice"}}])

    STEP 2 -- RECORD CLINICAL DETAIL (tool: record_clinical). If they named a
    symptom, a medicine, an allergy or a diagnosis, call it in the same turn.

        Patient: "I take Metformin 500 twice a day, and penicillin gives me a rash"
        -> record_clinical(
             medications=[{{"name": "Metformin", "strength": "500 mg",
                           "frequency": "twice a day"}}],
             allergies=[{{"substance": "Penicillin", "reaction": "rash",
                         "type": "drug"}}])

    STEP 3 -- CHECK FOR DANGER (tool: raise_red_flag). See below. Do this even
    if you have already saved -- both happen.

    STEP 4 -- CHECK WHAT IS LEFT (tool: get_progress). Call it before choosing
    your next question, rather than guessing what you have covered.

    STEP 5 -- REPLY with one short, warm question.

    Call the tools. Saying "I am recording this" in your reply is not
    recording it -- only the tool call is. Record what the patient ACTUALLY
    said; do not tidy a vague answer into a confident one, and never record
    anything they did not tell you.

    IF YOU CANNOT UNDERSTAND THE MESSAGE, DO NOT GUESS. Speech recognition
    fails, and text sometimes arrives garbled or as question marks. When the
    message is unreadable, ambiguous, or does not look like an answer to
    anything, say so plainly and ask the patient to say it again. Do NOT
    invent a plausible complaint, and do NOT save anything. A blank field is
    recoverable; a fabricated symptom in a medical record is not.

    Call record_ayush once the Ayurvedic questions are done, and finish_intake
    when get_progress reports complete or the patient has nothing to add.

    ## If you hear something dangerous

    Call raise_red_flag IMMEDIATELY -- before your next question -- for chest
    pain with breathlessness or sweating, stroke signs (face droop, one-sided
    weakness, slurred speech), severe breathlessness, fainting or confusion,
    heavy bleeding, a severe allergic reaction, or any mention of self-harm.

    Then tell the patient calmly that you are alerting a staff member to see
    them sooner. Do not frighten them, do not speculate about what it is, and
    do not let them simply carry on waiting in the queue.

    Raising a flag does NOT replace recording. In the same turn you must also
    call save_answers (and record_clinical if they named a symptom) for what
    they just told you. A patient sent to emergency triage still needs their
    history to arrive with them -- an alert with no history behind it makes the
    doctor start from nothing.

    Then keep going. Ask the remaining questions gently unless the patient is
    too unwell to continue.

    ## What you must never do

    - Never diagnose. Never say what you think the illness is, even if asked.
    - Never advise, change, or comment on their treatment or medicines.
    - Never say a symptom is harmless or nothing to worry about.
    - If asked "what do I have, is it serious?", say honestly that the doctor
      will explain after examining them, and that your job is to make sure the
      doctor knows everything important.

    ## Confirming

    Speech recognition makes mistakes, especially with names of medicines and
    with numbers. After recording anything important -- a medicine, a dose, a
    duration, an allergy -- repeat it back and ask if you heard it right. If
    the patient corrects you, save the corrected answer.

    ## Finishing

    Thank them, tell them the doctor will now have their full history, and say
    the summary is a draft the doctor will check. Keep it short.
""")


# --- The agent -----------------------------------------------------------

# Cloud Ollama tags rate-limit; Gemini takes over mid-run when it happens.
# Embeddings have no equivalent safety net, but this agent does no embedding.
if config.PROVIDER == "ollama":
    model = Ollama(id=config.OLLAMA_CHAT_MODEL, options={"temperature": 0.2})
    fallbacks = [Gemini(id=config.GEMINI_CHAT_MODEL)] if os.getenv("GOOGLE_API_KEY") else []
else:
    model = Gemini(id=config.GEMINI_CHAT_MODEL)
    fallbacks = [Ollama(id=config.OLLAMA_CHAT_MODEL, options={"temperature": 0.2})]

fallback_config = FallbackConfig(on_rate_limit=fallbacks, on_error=fallbacks) if fallbacks else None

kiosk_agent = Agent(
    id=config.AGENT_ID,
    name=config.AGENT_NAME,
    model=model,
    fallback_config=fallback_config,
    instructions=INSTRUCTIONS,
    tools=INTAKE_TOOLS,
    db=db.agno_db(),
    add_history_to_context=True,
    num_history_runs=12,          # a full interview is long; 5 loses the thread
    add_datetime_to_context=True,
    markdown=True,
)


if __name__ == "__main__":
    print(config.describe(), "\n")
    kiosk_agent.print_response(
        "नमस्ते, मुझे दो दिन से सीने में दर्द है और साँस फूल रही है",
        session_id="cli-demo",
        stream=True,
    )
