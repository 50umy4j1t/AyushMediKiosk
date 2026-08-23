"""The clinical history ontology and the red-flag rules.

The problem statement asks for "a dialogue manager constrained by a clinical
history ontology", so the interview structure lives here as DATA, not as prose
inside a prompt. Two things follow from that:

  * "Which sections are still unanswered?" is a query against history_items,
    not a judgement the model makes about its own progress.
  * A new question is a tuple added here -- no prompt surgery, no migration.

The model still questions adaptively *within* a section; the ontology decides
what must be covered, not how to ask it.

RED FLAGS ARE DELIBERATELY NOT THE MODEL'S JOB ALONE.
`match_red_flags()` is pure Python over text. It runs on every patient turn
regardless of what the agent does, because a model that forgets to call a tool
must not be the only thing standing between "chest pain and I can't breathe"
and a routine queue position.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# --- Question model ------------------------------------------------------


@dataclass(frozen=True)
class Question:
    """One slot in the history.

    text/text_hi are hand-authored. The other nine supported languages are
    machine-translated once at prerender time and cached -- see workflows.py.
    English and Hindi are authored because they are the demo languages and
    because they anchor the translations.
    """
    key: str
    text: str
    text_hi: str
    kind: str = "open"          # open | choice | multi | scale | number | yes_no
    options: tuple[str, ...] = ()
    unit: str | None = None
    required: bool = True
    # Only asked when this predicate over already-collected answers is true.
    # None = always ask.
    when: str | None = None
    help: str | None = None


@dataclass(frozen=True)
class Section:
    key: str
    title: str
    title_hi: str
    questions: tuple[Question, ...]
    # AYUSH sections are skipped in an allopathic OPD and vice versa.
    applies_to: tuple[str, ...] = ("all",)
    intro: str | None = None


Q = Question

# --- Sections ------------------------------------------------------------

CHIEF_COMPLAINT = Section(
    key="chief_complaint",
    title="Chief complaint",
    title_hi="मुख्य शिकायत",
    intro="What brings you in today?",
    questions=(
        Q("cc_main", "What is the main problem that brought you here today?",
          "आज आप किस मुख्य तकलीफ़ के लिए आए हैं?"),
        Q("cc_duration", "How long have you had this problem?",
          "यह तकलीफ़ कब से है?", kind="open"),
        Q("cc_other", "Is there anything else troubling you?",
          "इसके अलावा और कोई तकलीफ़ है?", required=False),
    ),
)

# SOCRATES. The classic mnemonic, one slot each -- this is the structure the
# problem statement names explicitly for probing a presenting complaint.
HPI = Section(
    key="hpi",
    title="History of present illness",
    title_hi="वर्तमान बीमारी का इतिहास",
    questions=(
        Q("hpi_site", "Where exactly do you feel it? Can you point to the place?",
          "यह आपको ठीक कहाँ महसूस होता है? क्या आप जगह दिखा सकते हैं?"),
        Q("hpi_onset", "When did it start, and did it come on suddenly or slowly?",
          "यह कब शुरू हुआ, और अचानक शुरू हुआ या धीरे-धीरे?"),
        Q("hpi_character", "What does it feel like -- sharp, dull, burning, cramping?",
          "यह कैसा लगता है — तेज़, हल्का, जलन, या मरोड़?"),
        Q("hpi_radiation", "Does it spread anywhere else in your body?",
          "क्या यह शरीर में कहीं और फैलता है?"),
        Q("hpi_associations", "Do you have any other symptoms along with it?",
          "इसके साथ कोई और लक्षण भी होते हैं?"),
        Q("hpi_time_course", "Is it there all the time, or does it come and go?",
          "यह हमेशा रहता है, या आता-जाता है?"),
        Q("hpi_exacerbating", "What makes it worse?",
          "किससे यह बढ़ जाता है?"),
        Q("hpi_relieving", "What makes it better? Does any medicine help?",
          "किससे आराम मिलता है? क्या कोई दवा असर करती है?"),
        Q("hpi_severity", "On a scale of 0 to 10, how bad is it right now?",
          "शून्य से दस के पैमाने पर, अभी यह कितना तेज़ है?",
          kind="scale", unit="0-10"),
        Q("hpi_progression", "Since it started, is it getting better, worse, or staying the same?",
          "शुरू होने के बाद से यह बेहतर हो रहा है, बिगड़ रहा है, या वैसा ही है?",
          kind="choice", options=("Better", "Worse", "Same")),
    ),
)

PAST_MEDICAL = Section(
    key="past_medical",
    title="Past medical history",
    title_hi="पिछला चिकित्सा इतिहास",
    questions=(
        Q("pmh_chronic",
          "Do you have any long-term illness -- diabetes, blood pressure, "
          "asthma, thyroid, heart or kidney problems?",
          "क्या आपको कोई पुरानी बीमारी है — मधुमेह, रक्तचाप, दमा, थायरॉइड, "
          "हृदय या गुर्दे की समस्या?"),
        Q("pmh_hospital", "Have you ever been admitted to a hospital? What for?",
          "क्या आप कभी अस्पताल में भर्ती हुए हैं? किस कारण?", required=False),
        Q("pmh_tb_covid", "Have you ever been treated for tuberculosis, or had COVID-19?",
          "क्या आपका कभी टीबी का इलाज हुआ है, या कोविड-19 हुआ है?", required=False),
    ),
)

PAST_SURGICAL = Section(
    key="past_surgical",
    title="Past surgical history",
    title_hi="पिछली शल्य चिकित्सा",
    questions=(
        Q("psh_any", "Have you had any operation or surgery? Which one, and in which year?",
          "क्या आपका कोई ऑपरेशन हुआ है? कौन सा, और किस साल?"),
    ),
)

DRUG = Section(
    key="drug",
    title="Medication history",
    title_hi="दवाओं का इतिहास",
    questions=(
        Q("drug_current",
          "Which medicines are you taking now? Please include the dose and timing "
          "if you know them.",
          "आप अभी कौन-सी दवाइयाँ ले रहे हैं? यदि पता हो तो मात्रा और समय भी बताइए।"),
        Q("drug_ayush", "Are you taking any Ayurvedic, homeopathic or herbal medicines?",
          "क्या आप कोई आयुर्वेदिक, होम्योपैथिक या जड़ी-बूटी की दवा ले रहे हैं?"),
        Q("drug_adherence", "Do you ever miss doses or stop a medicine on your own?",
          "क्या आप कभी दवा की खुराक भूल जाते हैं या अपने आप बंद कर देते हैं?",
          required=False),
    ),
)

ALLERGY = Section(
    key="allergy",
    title="Allergies",
    title_hi="एलर्जी",
    questions=(
        Q("allergy_drug", "Are you allergic to any medicine? What happened when you took it?",
          "क्या आपको किसी दवा से एलर्जी है? लेने पर क्या हुआ था?"),
        Q("allergy_other", "Any allergy to food, dust, pollen or anything else?",
          "भोजन, धूल, पराग या किसी और चीज़ से एलर्जी है?", required=False),
    ),
)

FAMILY = Section(
    key="family",
    title="Family history",
    title_hi="पारिवारिक इतिहास",
    questions=(
        Q("family_illness",
          "Does anyone in your family have diabetes, blood pressure, heart disease, "
          "cancer, asthma or a mental illness?",
          "क्या आपके परिवार में किसी को मधुमेह, रक्तचाप, हृदय रोग, कैंसर, दमा "
          "या मानसिक रोग है?"),
        Q("family_similar", "Has anyone in the family had the same problem as you?",
          "क्या परिवार में किसी को आपकी जैसी ही तकलीफ़ हुई है?", required=False),
    ),
)

PERSONAL = Section(
    key="personal",
    title="Personal history",
    title_hi="व्यक्तिगत इतिहास",
    questions=(
        Q("personal_diet", "Is your diet vegetarian, non-vegetarian or mixed?",
          "आपका भोजन शाकाहारी है, मांसाहारी है, या मिला-जुला?",
          kind="choice", options=("Vegetarian", "Non-vegetarian", "Mixed", "Vegan")),
        Q("personal_appetite", "How is your appetite these days?",
          "इन दिनों आपकी भूख कैसी है?",
          kind="choice", options=("Good", "Reduced", "Increased", "Variable")),
        Q("personal_sleep", "How many hours do you sleep, and do you sleep well?",
          "आप कितने घंटे सोते हैं, और नींद अच्छी आती है?"),
        Q("personal_bowel", "How are your bowel movements? Regular, constipated or loose?",
          "शौच कैसा रहता है? नियमित, कब्ज़, या पतला?",
          kind="choice", options=("Regular", "Constipated", "Loose", "Irregular")),
        Q("personal_urine", "Any difficulty or burning while passing urine?",
          "पेशाब करते समय कोई तकलीफ़ या जलन होती है?", required=False),
        Q("personal_tobacco", "Do you use tobacco in any form -- smoking, chewing, gutkha?",
          "क्या आप किसी रूप में तंबाकू लेते हैं — बीड़ी-सिगरेट, खैनी, गुटखा?"),
        Q("personal_alcohol", "Do you drink alcohol? How often?",
          "क्या आप शराब पीते हैं? कितनी बार?"),
        Q("personal_activity", "How physically active are you during the day?",
          "दिन भर में आप कितना शारीरिक रूप से सक्रिय रहते हैं?", required=False),
        Q("personal_occupation", "What work do you do? Any exposure to dust, chemicals or smoke?",
          "आप क्या काम करते हैं? धूल, रसायन या धुएँ का संपर्क होता है?", required=False),
        Q("personal_menstrual", "Are your periods regular? When was your last period?",
          "क्या आपका मासिक धर्म नियमित है? पिछली बार कब हुआ था?",
          required=False, when="sex == 'female'"),
    ),
)

ROS = Section(
    key="ros",
    title="Review of systems",
    title_hi="प्रणालियों की समीक्षा",
    questions=(
        Q("ros_general", "Any fever, weight loss, or unusual tiredness?",
          "बुखार, वज़न कम होना, या असामान्य थकान?"),
        Q("ros_cardioresp", "Any chest pain, breathlessness, cough, or palpitations?",
          "छाती में दर्द, साँस फूलना, खाँसी, या धड़कन तेज़ होना?"),
        Q("ros_gi", "Any stomach pain, vomiting, loose motions, or blood in stool?",
          "पेट दर्द, उल्टी, दस्त, या शौच में खून?"),
        Q("ros_neuro", "Any headache, giddiness, fits, weakness or numbness?",
          "सिरदर्द, चक्कर, दौरे, कमज़ोरी या सुन्नपन?"),
        Q("ros_uro", "Any burning urine, blood in urine, or swelling of the feet?",
          "पेशाब में जलन, खून, या पैरों में सूजन?"),
        Q("ros_msk", "Any joint pain, back pain, or swelling?",
          "जोड़ों का दर्द, कमर दर्द, या सूजन?"),
        Q("ros_skin", "Any rash, itching, or wounds that will not heal?",
          "चकत्ते, खुजली, या ऐसे घाव जो भरते नहीं?", required=False),
        Q("ros_mental", "How has your mood been? Any anxiety, sadness or sleep trouble?",
          "आपका मन कैसा रहता है? चिंता, उदासी या नींद की तकलीफ़?", required=False),
    ),
)

# --- AYUSH: Dashavidha Pariksha -----------------------------------------
# The ten-fold examination. The problem statement's point is that OPD time
# makes this impossible to capture by hand -- which is exactly why it is worth
# a kiosk's patience.

AYUSH = Section(
    key="ayush",
    title="Ayurvedic assessment (Dashavidha Pariksha)",
    title_hi="आयुर्वेदिक परीक्षा (दशविध परीक्षा)",
    applies_to=("ayush",),
    questions=(
        # Prakriti -- asked as observable habits, never as "what is your dosha".
        # The dominant dosha is DERIVED from these, not asserted by the patient.
        Q("ayush_prakriti_build", "Is your body build thin, medium, or heavy?",
          "आपका शरीर दुबला है, मध्यम है, या भारी?",
          kind="choice", options=("Thin", "Medium", "Heavy")),
        Q("ayush_prakriti_skin", "Is your skin usually dry, warm and oily, or cool and soft?",
          "आपकी त्वचा आमतौर पर रूखी रहती है, गर्म और तैलीय, या ठंडी और मुलायम?",
          kind="choice", options=("Dry", "Warm and oily", "Cool and soft")),
        Q("ayush_prakriti_temperament",
          "Do you feel more troubled by cold, by heat, or by damp weather?",
          "आपको ठंड ज़्यादा परेशान करती है, गर्मी, या नमी वाला मौसम?",
          kind="choice", options=("Cold", "Heat", "Damp")),
        Q("ayush_prakriti_sleep", "Is your sleep light and broken, moderate, or deep and long?",
          "आपकी नींद हल्की और टूटती रहती है, मध्यम, या गहरी और लंबी?",
          kind="choice", options=("Light and broken", "Moderate", "Deep and long")),

        Q("ayush_agni", "How is your digestion -- irregular, very strong, slow, or normal?",
          "आपकी पाचन शक्ति कैसी है — अनियमित, बहुत तेज़, धीमी, या सामान्य?",
          kind="choice", options=("Irregular (Vishama)", "Very strong (Tikshna)",
                                  "Slow (Manda)", "Normal (Sama)")),
        Q("ayush_koshtha", "Do your bowels tend to be hard, soft, or in between?",
          "आपका पेट सख़्त रहता है, नरम, या बीच का?",
          kind="choice", options=("Hard (Krura)", "In between (Madhya)", "Soft (Mridu)")),
        Q("ayush_ahara_shakti", "How much can you eat at one meal, and do you digest it well?",
          "आप एक बार में कितना खा सकते हैं, और क्या वह अच्छी तरह पचता है?"),
        Q("ayush_vyayama_shakti", "How much physical exertion can you do before tiring?",
          "थकने से पहले आप कितना शारीरिक परिश्रम कर सकते हैं?"),
        Q("ayush_satmya", "Which foods or habits suit you well, and which do not?",
          "कौन-से भोजन या आदतें आपको रास आती हैं, और कौन-सी नहीं?", required=False),
        Q("ayush_sattva", "How do you usually cope when something worries you?",
          "जब कोई चिंता होती है तो आप आमतौर पर कैसे सँभालते हैं?", required=False),
        Q("ayush_ahara_vihara", "Describe your usual daily routine and meal times.",
          "अपनी दिनचर्या और भोजन के समय के बारे में बताइए।"),
        Q("ayush_nidana", "What do you think brought this problem on?",
          "आपको क्या लगता है, यह तकलीफ़ किस कारण हुई?", required=False),
    ),
)

SECTIONS: tuple[Section, ...] = (
    CHIEF_COMPLAINT, HPI, PAST_MEDICAL, PAST_SURGICAL, DRUG,
    ALLERGY, FAMILY, PERSONAL, ROS, AYUSH,
)

SECTIONS_BY_KEY = {s.key: s for s in SECTIONS}
QUESTIONS_BY_KEY = {q.key: q for s in SECTIONS for q in s.questions}


def sections_for(mode: str = "ayush") -> tuple[Section, ...]:
    """Sections that apply to this OPD. `mode` is 'ayush' or 'allopathic'."""
    return tuple(s for s in SECTIONS if "all" in s.applies_to or mode in s.applies_to)


def all_prompts(mode: str = "ayush") -> list[tuple[str, str, str]]:
    """Every fixed string the kiosk speaks: (key, english, hindi).

    This is what --prerender walks. Section titles are included because they
    are announced aloud when the interview moves on.
    """
    out: list[tuple[str, str, str]] = []
    for section in sections_for(mode):
        out.append((f"section.{section.key}", section.title, section.title_hi))
        for q in section.questions:
            out.append((f"q.{q.key}", q.text, q.text_hi))
    return out


# --- Red flags -----------------------------------------------------------


@dataclass(frozen=True)
class RedFlagRule:
    """An emergency pattern.

    `all_of` is a list of synonym groups: EVERY group must match somewhere in
    the text. That conjunction is what keeps "chest pain" alone from firing
    while "chest pain with breathlessness" does -- specificity matters, because
    a triage alert that cries wolf gets switched off by the second day.

    `any_of` fires on a single group, for symptoms that are emergencies on
    their own.
    """
    key: str
    label: str
    severity: str                      # emergency | urgent
    message: str
    all_of: tuple[tuple[str, ...], ...] = ()
    any_of: tuple[str, ...] = ()


# Synonym groups carry English, Devanagari and romanised Hindi, because the
# transcript arrives in whatever the patient spoke. The agent's normalised
# structured fields are scanned too -- see match_red_flags().
_CHEST = ("chest pain", "chest discomfort", "chest tightness", "chest heaviness",
          "pain in chest", "सीने में दर्द", "छाती में दर्द", "सीने में जकड़न",
          "seene mein dard", "chhati mein dard")
_BREATHLESS = ("breathless", "breathlessness", "short of breath", "shortness of breath",
               "difficulty breathing", "cannot breathe", "can't breathe", "gasping",
               "साँस फूल", "साँस लेने में तकलीफ", "दम घुट", "saans phool", "dam ghut")
_SWEATING = ("cold sweat", "sweating profusely", "clammy", "पसीना", "ठंडा पसीना",
             "paseena")
_RADIATION = ("pain in left arm", "arm pain", "jaw pain", "pain spreading to arm",
              "बाएँ हाथ में दर्द", "जबड़े में दर्द", "baayen haath mein dard")

RED_FLAG_RULES: tuple[RedFlagRule, ...] = (
    RedFlagRule(
        key="acs",
        label="Possible acute coronary syndrome",
        severity="emergency",
        message="Chest pain with breathlessness, sweating or radiation. "
                "Move to emergency triage now -- do not queue.",
        all_of=(_CHEST, _BREATHLESS + _SWEATING + _RADIATION),
    ),
    RedFlagRule(
        key="stroke",
        label="Possible stroke (FAST)",
        severity="emergency",
        message="Sudden facial droop, limb weakness or speech difficulty. "
                "Time-critical -- move to emergency triage now.",
        any_of=("face droop", "facial droop", "mouth is twisted", "slurred speech",
                "cannot speak", "can't speak", "speech difficulty",
                "sudden weakness", "one side weakness", "weakness on one side",
                "arm went numb", "paralysis", "लकवा", "मुँह टेढ़ा",
                "बोलने में तकलीफ", "एक तरफ कमज़ोरी", "lakwa", "munh tedha"),
    ),
    RedFlagRule(
        key="severe_dyspnoea",
        label="Severe breathlessness at rest",
        severity="emergency",
        message="Breathlessness at rest or unable to complete a sentence. "
                "Check oxygen saturation immediately.",
        all_of=(_BREATHLESS,
                ("at rest", "even sitting", "cannot walk", "can't walk",
                 "cannot complete", "आराम में", "बैठे-बैठे", "चलने पर नहीं")),
    ),
    RedFlagRule(
        key="altered_consciousness",
        label="Altered consciousness",
        severity="emergency",
        message="Fainting, confusion or unresponsiveness reported. Assess now.",
        any_of=("unconscious", "fainted", "passed out", "blacked out", "not responding",
                "confused", "disoriented", "seizure", "fits", "convulsion",
                "बेहोश", "मूर्छा", "दौरा", "मिर्गी", "behosh", "daura"),
    ),
    RedFlagRule(
        key="haemorrhage",
        label="Significant bleeding",
        severity="emergency",
        message="Active or heavy bleeding reported. Assess now.",
        any_of=("vomiting blood", "blood in vomit", "coughing blood", "blood in stool",
                "black stool", "heavy bleeding", "bleeding a lot", "haemorrhage",
                "खून की उल्टी", "खून आना", "काला मल", "ज़्यादा खून",
                "khoon ki ulti", "khoon aana"),
    ),
    RedFlagRule(
        key="anaphylaxis",
        label="Possible anaphylaxis",
        severity="emergency",
        message="Facial or throat swelling with breathing difficulty after a "
                "drug or food. Treat as anaphylaxis.",
        all_of=(("swelling of face", "face swelling", "throat swelling", "lips swollen",
                 "tongue swollen", "चेहरे पर सूजन", "गले में सूजन", "होंठ सूज"),
                _BREATHLESS),
    ),
    RedFlagRule(
        key="meningitis",
        label="Fever with neck stiffness",
        severity="emergency",
        message="Fever with neck stiffness or photophobia. Consider meningitis.",
        all_of=(("fever", "बुखार", "bukhar", "temperature"),
                ("neck stiffness", "stiff neck", "cannot bend neck", "गर्दन अकड़",
                 "गर्दन में जकड़न", "gardan akad")),
    ),
    RedFlagRule(
        key="acute_abdomen",
        label="Possible acute abdomen",
        severity="emergency",
        message="Severe abdominal pain with rigidity or persistent vomiting. "
                "Surgical assessment needed.",
        all_of=(("stomach pain", "abdominal pain", "pain in abdomen", "belly pain",
                 "पेट में दर्द", "पेट दर्द", "pet dard"),
                ("severe", "unbearable", "rigid", "hard stomach", "cannot touch",
                 "vomiting repeatedly", "असहनीय", "बहुत तेज़", "पेट सख़्त",
                 "asahniya", "bahut tez")),
    ),
    RedFlagRule(
        key="pregnancy_bleeding",
        label="Bleeding in pregnancy",
        severity="emergency",
        message="Bleeding or severe pain during pregnancy. Obstetric emergency.",
        all_of=(("pregnant", "pregnancy", "गर्भवती", "गर्भ", "garbhvati"),
                ("bleeding", "spotting", "severe pain", "खून", "रक्तस्राव", "khoon")),
    ),
    RedFlagRule(
        key="suicidal_ideation",
        label="Self-harm risk",
        severity="emergency",
        message="Expression of self-harm or suicidal intent. Escalate to a "
                "clinician immediately -- do not leave the patient queueing alone.",
        any_of=("kill myself", "end my life", "suicide", "want to die",
                "harm myself", "no point living",
                "आत्महत्या", "जान देना", "मरना चाहता", "जीने का मन नहीं",
                "aatmahatya", "jaan dena"),
    ),
    RedFlagRule(
        key="vision_loss",
        label="Sudden vision loss",
        severity="urgent",
        message="Sudden loss or blurring of vision. Needs same-day assessment.",
        any_of=("sudden vision loss", "cannot see", "can't see", "lost vision",
                "blurred vision suddenly", "अचानक दिखना बंद", "आँख से दिख नहीं",
                "achanak dikhna band"),
    ),
    RedFlagRule(
        key="high_fever_infant",
        label="High fever with drowsiness",
        severity="urgent",
        message="High fever with drowsiness or refusal to feed. Priority triage.",
        all_of=(("high fever", "very high temperature", "तेज़ बुखार", "tez bukhar"),
                ("drowsy", "not feeding", "refusing food", "lethargic",
                 "सुस्त", "दूध नहीं", "sust")),
    ),
)


def _normalise(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace and punctuation.

    NFKC first so Devanagari composed/decomposed forms compare equal -- without
    it, the same Hindi word typed two ways would fail to match.
    """
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"[^\w\sऀ-ॿ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class RedFlagHit:
    key: str
    label: str
    severity: str
    message: str
    matched: list[str] = field(default_factory=list)


def match_red_flags(*texts: str) -> list[RedFlagHit]:
    """Scan text for emergency patterns. Pure function, no model involved.

    Pass everything you have: the raw transcript, and the agent's normalised
    chief complaint and symptom names. The normalised fields are the more
    reliable surface (the model translates them to English); the raw transcript
    is the backstop for when the model records nothing at all.
    """
    blob = _normalise(" \n ".join(t for t in texts if t))
    if not blob:
        return []

    hits: list[RedFlagHit] = []
    for rule in RED_FLAG_RULES:
        matched: list[str] = []

        if rule.any_of:
            found = [term for term in rule.any_of if _normalise(term) in blob]
            if not found:
                continue
            matched = found
        elif rule.all_of:
            for group in rule.all_of:
                found = [term for term in group if _normalise(term) in blob]
                if not found:
                    matched = []
                    break
                matched.append(found[0])
            if not matched:
                continue
        else:
            continue

        hits.append(RedFlagHit(rule.key, rule.label, rule.severity,
                               rule.message, matched))

    # Emergencies first, so a caller taking hits[0] gets the worst one.
    hits.sort(key=lambda h: 0 if h.severity == "emergency" else 1)
    return hits


def triage_level(hits: list[RedFlagHit]) -> str:
    """Collapse hits into an encounters.triage_level value."""
    if any(h.severity == "emergency" for h in hits):
        return "emergency"
    if hits:
        return "urgent"
    return "routine"


# --- Prakriti derivation -------------------------------------------------

# Maps a chosen option to the dosha it counts towards. Derived, not asserted:
# the patient answers about their body, the system infers the constitution.
_PRAKRITI_SCORING = {
    "ayush_prakriti_build": {"thin": "vata", "medium": "pitta", "heavy": "kapha"},
    "ayush_prakriti_skin": {"dry": "vata", "warm and oily": "pitta",
                            "cool and soft": "kapha"},
    "ayush_prakriti_temperament": {"cold": "vata", "heat": "pitta", "damp": "kapha"},
    "ayush_prakriti_sleep": {"light and broken": "vata", "moderate": "pitta",
                             "deep and long": "kapha"},
}


def score_prakriti(answers: dict[str, str]) -> dict[str, object]:
    """Turn Prakriti answers into vata/pitta/kapha counts plus a dominant type.

    Ties are reported as dual-dosha ('vata-pitta') rather than silently
    picking one -- dual constitutions are normal, and inventing a single
    winner would misrepresent the assessment.
    """
    scores = {"vata": 0, "pitta": 0, "kapha": 0}
    for key, mapping in _PRAKRITI_SCORING.items():
        answer = (answers.get(key) or "").strip().lower()
        if dosha := mapping.get(answer):
            scores[dosha] += 1

    top = max(scores.values(), default=0)
    if top == 0:
        dominant = None
    else:
        leaders = [d for d, n in scores.items() if n == top]
        dominant = "-".join(leaders)

    return {"vata": scores["vata"], "pitta": scores["pitta"],
            "kapha": scores["kapha"], "dominant": dominant}


def _self_check() -> int:
    """python ontology.py -- structural sanity + red-flag behaviour."""
    failures = 0

    keys = [q.key for s in SECTIONS for q in s.questions]
    if len(keys) != len(set(keys)):
        dupes = {k for k in keys if keys.count(k) > 1}
        print(f"FAIL duplicate question keys: {dupes}")
        failures += 1

    for section in SECTIONS:
        for q in section.questions:
            if q.kind == "choice" and not q.options:
                print(f"FAIL {q.key}: kind='choice' with no options")
                failures += 1
            if not q.text_hi.strip():
                print(f"FAIL {q.key}: missing Hindi text")
                failures += 1

    cases: list[tuple[str, str | None]] = [
        ("I have chest pain and I can't breathe", "acs"),
        ("सीने में दर्द है और साँस फूल रही है", "acs"),
        ("chest pain only, mild, for two days", None),   # must NOT fire
        ("my mouth is twisted since morning", "stroke"),
        ("I feel like I want to die", "suicidal_ideation"),
        ("fever with neck stiffness for a day", "meningitis"),
        ("mild headache and cough", None),
    ]
    for text, expected in cases:
        hits = match_red_flags(text)
        got = hits[0].key if hits else None
        if got != expected:
            print(f"FAIL red flag {text!r}: expected {expected}, got {got}")
            failures += 1

    p = score_prakriti({"ayush_prakriti_build": "Thin", "ayush_prakriti_skin": "Dry",
                        "ayush_prakriti_temperament": "Cold",
                        "ayush_prakriti_sleep": "Light and broken"})
    if p["dominant"] != "vata" or p["vata"] != 4:
        print(f"FAIL prakriti scoring: {p}")
        failures += 1

    n_prompts = len(all_prompts())
    print(f"sections   {len(SECTIONS)} ({len(sections_for('allopathic'))} without AYUSH)")
    print(f"questions  {len(keys)}")
    print(f"prompts    {n_prompts} fixed strings to prerender per language")
    print(f"red flags  {len(RED_FLAG_RULES)} rules")
    print("OK" if not failures else f"{failures} FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
