"""Read who overruled whom from the grammar of a sentence.

"Smith, overruling Jones" and "Smith, overruled by Jones" differ by one ending. A small model
mixes them up, but a few patterns do not. Every decision in the text becomes a token such as §3§
first, so that the dots and commas in a citation cannot break a sentence.
"""

import re
from dataclasses import dataclass

ONE = r"§\d+§"
_JOIN = r"(?:\s*(?:,|;|&|and|or|as well as|nor|both))+\s*"
MANY = rf"{ONE}(?:{_JOIN}{ONE})*"
_BE = r"(?:is|are|was|were|be|been|being|stands?|stood)"
_ADVERB = (
    r"(?:which|that|it|they|unanimously|in|has|have|had|since|now|later|subsequently|expressly"
    r"|explicitly|partially"
    r"|partly|effectively|squarely|long|itself|also|both|all|then|and|hereby|specifically|must"
    r"|should|therefore|accordingly|thus|to that extent|to this extent|in part|in effect"
    r"|in turn|ago|today|largely|necessarily|impliedly|virtually|clearly"
    r"|implicitly|pro tanto|definitely|as|sub silentio|recently|finally|eventually|decision"
    r"|decisions|cases?|supra|[’']s|in this respect"
    r"|disapproved|discredited|repudiated|rejected|limited|modified|or|to be|deemed|considered"
    r"|regarded as|not followed|two|three|years?|only|our|holding|rule|doctrine)"
)
_AFTER_PASSIVE = (
    r"(?=\s*(?:$|[.,;:()\]”\"—-]|by\b|in\b|on\b|to\b|as\b|insofar\b|pro tanto\b|sub\b|for\b|with\b"
    r"|because\b|so far\b|only\b|and\b|or\b|at\b|without\b|today\b|after\b|when\b|this\b))"
)
_PASSIVE = re.compile(
    rf"(?P<who>{MANY})(?P<mid>(?:[\s,;:(\[“—–-]|{_ADVERB}\b|{_BE}\b)*)overruled{_AFTER_PASSIVE}",
    re.I,
)
_OBJECT = (
    r"(?:expressly|the|our|its|their|decisions?|holdings?|in|of|cases?|rules?|doctrines?"
    r"|earlier|prior|previous|such|as|and|those|aspects?|portions?|parts?|so much|that|both|also"
    r"|pro tanto|judgments?|opinions?|rulings?|results?|reached|announced|to|extent|contrary|two"
    r"|three|four|this|own|recent|old|now|today|explicitly|effectively|much|authority|line|case"
    r"|language|reasoning|principles?|established|by|laid|down|a|precedents?|either|nearly"
    r"|century-old|above|cited|like|from|court’s|court's|statements?|dicta|dictum|declared"
    r"|court)"
)
_ACTIVE = re.compile(
    rf"\boverrul(?:e|es|ed|ing)\b(?!\s+(?:by|in)\b(?!\s+part))"
    rf"(?P<mid>(?:[\s,“\"‘'(]|{_OBJECT}\b)*?)(?P<whom>{MANY})",
    re.I,
)
_CHAIN = re.compile(
    rf"({ONE}),?\s+(?:(?:which|that)\s+)?(?:\w+\s+){{0,2}}overrul(?:ed|ing)\s+$", re.I
)
# "§1§ was questioned in §2§, and overruled in §3§" is about §1§
_GOES_ON = re.compile(r"\s*,?\s*and\b(?!.*\bboth\b)|\s*,\s*(?:is|was|has)\b", re.I)
_CARRIED = re.compile(rf"({ONE})[^§;]{{1,80}}\b(?:in|by|on|upon|with)\s+$")
_WHICH_WE = re.compile(
    rf"({ONE}),?\s+(?:which|that)\s+we\s+(?:(?:now|today|hereby|expressly|therefore)\s+)*overrule\b"
    r"(?!\s+(?:only|when|if)\b)"
)
_NOUN = re.compile(
    rf"(?i)\b(?:the|its|our|this|that) (?:\w+ )?overruling of (?:the )?(?:\w+ in )?(?P<whom>{MANY})"
)
# What is left of a long name in front of its token: "Louisville, C., & C. R. Co. v. §1§"
_REST = r"(?:(?:[A-Z&][\w.,&’'-]*|of|and|the|ex|rel\.|v\.|re)\s+){0,10}?"
_BY = re.compile(
    r"\s*,?\s*(?i:(?:(?!(?:and|but|while|when|where|which|reasons?|given|noted|explained|said|stated)\b)\w+,?\s+){0,5}?(?:by|in)\s+(?!part\b|effect\b)(?:the\s+)?(?:\w+\s+){0,3}?)"
    rf"{_REST}({ONE})"
)
_NEXT = re.compile(
    r"\s*[,;(\[]?\s*(?i:(?:on other (?:grounds|points?)|in part|pro tanto)\s*)*"
    rf"[,;(\[]\s*(?:[Ss]ee\s+)?{_REST}({ONE})"
)
# "I agree with the Court's decision to overrule §1§". "Today the Court overrules §1§" is not here,
# because in a dissent that is mostly an accusation.
_REPORTED = re.compile(
    r"(?i)\b(?:agree|join|concur)\b[^.;,§]{0,40}\b(?:court|majority)(?:[’']s)?"
    r"(?:\s+(?:decision|holding|conclusion|judgment|opinion|today|that|in|its|partial|to|and|we"
    r"|should|must))*"
    rf"\s+overrul(?:es?|ing)(?:\s+of)?\s+(?:\w+\s+){{0,3}}?(?P<whom>{MANY})"
)
_NEXT_VERB = re.compile(
    r",?\s+(?!(?:to|in|into|insofar|so|as|on|for|from|because|and|or|but|by|with|without|which|that"
    r"|where|when|since|today|only|pro|sub|at|the|if|until|rather|not)\b)[a-z]"
)
_NEW_CLAUSE = re.compile(
    r",?\s*(?:is|are|was|were|has|had|have|remains?|stands?|does|did|holds?|held)\b"
)
_IN_EFFECT = re.compile(
    r"(?i)\b(?:effectively|in effect|implicitly|apparent(?:ly)?|virtually|sub silentio|silently"
    r"|all but|practically)\b"
)
_STATUTE = re.compile(
    r"(?i)[^.;§]{0,40}\bby (?:the )?(?:statute|act\b|congress|amendment|legislat|\w+ amendment)"
)
_LAST = re.compile(rf"({ONE})(?!.*§)", re.S)
# Words before "overrule" that turn a statement into a question, a wish, a refusal, or somebody
# else's view.
_REFUSED = re.compile(
    r"(?i)\b(?:not|never|nothing|doubt\w*|den(?:y|ies|ied)|hardly|nearly|almost|mistaken|purport\w*"
    r"|seeks?|sought|unable|without|nor|neither|declin\w+|refus\w+|whether|unless|until|if|ask(?:s|ed"
    r"|ing)?|urg\w+|invit\w+|reluctan\w+|cannot|argu\w+|conten\w+|insist\w*|request\w*|hesitat\w+"
    r"|suggest\w*|consider(?:ed|ing)?|threat\w*|propos\w+|vot(?:e|ed|ing) to|occasion to"
    r"|need(?:s|ed)? to|thought to|prediction|expected"
    r"|no (?:reason|basis|warrant|need|occasion|cause)|assert\w*|submit\w*"
    r"|no (?:decision|case|opinion)|rather than|reject\w*"
    r"|unwilling\w*|disinclin\w+|inappropriate"
    r"|no int\w+|all but|appeal"
    r"|says?|claims?|persuad\w+|either|wants?|on its face|conclusion that|exceptions?"
    r"|according to"
    r"|motions?|objections?|demurrers?"
    r"|he|she|petitioners?|respondents?|appell\w+|dissent\w*|congress"
    r"|legislat\w+|statute|provision|act|amendment|clause|intended|designed|far from|any"
    r"|calls? for"
    r"|calling for|require\w*|instead of|unlikely|in saying|short of|favor"
    r"|tantamount|as (?:if|though)"
    # "they argue" is somebody's view, but "they are now overruled" is about decisions
    r"|they(?!\s+(?:(?:now|also|too|both|therefore|accordingly)\s+)*"
    r"(?:are|were|have|must|should|stand)\b)"
    r")\b.*$"
)
# What a statute did, or what another court thought.
_NOT_OURS = re.compile(
    r"(?i)§§? ?\d+(?!\d*§)|\b(?:this|the|that) (?:\w+ )?(?:sentence|section|subsection|paragraph)\b"
    r"|\b(?:it|courts? of appeals?|(?:district|circuit|state|lower|trial) courts?|courts? below"
    r"|supreme court of (?!the united)\w+)\b[^,;§]{0,40}"
    r"\b(?:concluded|held|holds?|reasoned|believed|found|ruled|said|thought|determined)\b"
)
_WISH = re.compile(r"(?i)\b(?:would|could|might|may|should|ought|must)\b.*$")
_MODAL = re.compile(r"(?i)\b(?:would|could|might|may|ought|will)\b.*$")
_SHOULD = re.compile(r"(?i)\bshould\b")
_THEN = re.compile(r"[^.;]{0,60}\b(?:would|could|might|will|may)\b")  # "Overruling it would"
_DECIDED = re.compile(
    r"(?i)\b(?:we|therefore|accordingly|now|hereby|and (?:it )?is"
    r"|(?:must|should) be (?:regarded|deemed|considered|treated|held))\b"
)
# "We hold that it does not, and overrule §1§": the "not" belongs to the part before. So does the
# one in "Because it cannot stand, §1§ is overruled".
_CLAUSE = re.compile(
    r"(?i:^\s*(?:because|since|although|though|while)\b[^,]*,\s(?=§|(?:we|it|they|this|these|those|the|our|both)\b))|"
    r"(?<![A-Z])(?<!\bv)(?<!\bPub)\.(?=\s+\D)|[;:](?!\s*(?:(?:and|or) )?that\b)"
    r"|(?<=[a-z)”§])\.\d{1,2}(?=\s+[A-Z])"
    r"|,\s*(?:and|but)\s(?=\s*(?:we|it|they|now|therefore|accordingly|hereby|overrul))"
)
# "The demurrer was overruled" and "overruled his objection" are about motions in this case.
_MOTION = (
    r"(?:demurrer|motion|objection|exception|plea|petition|assignment|rehearing|claim|contention"
    r"|challenge|defen[cs]e|point|proposition|offer|ground|protest)s?"
)
_BEFORE_MOTION = re.compile(rf"(?i)\b{_MOTION}\b[^;§]{{0,60}}$")
_ABOUT_MOTION = re.compile(rf"(?i)\b(?:{_MOTION}|objected|demurred|excepted)\b")
_AFTER_MOTION = re.compile(rf"(?i)\s*(?:[\w’']+\s+){{0,3}}?{_MOTION}\b")
_PARTICIPLE = re.compile(
    r"(?i)(?:^|[,(;:\[—–]|§|\b(?:expressly|explicitly|partially|thereby|squarely|and|in|we are"
    r"|decisions?))\s*$"
)
_NOW = re.compile(r"(?i)\b(?:is|are|must|should|hereby|today|now)\b")
_PAST = re.compile(r"(?i)\b(?:was|were|been|since|long|later|subsequently|had|ago)\b")
_PART = re.compile(
    r"(?i)\bin part\b|\bto the extent\b|\bto (?:that|this) extent\b|\binsofar\b|\bso far as\b"
    r"|\bpro tanto\b|\bpartial|\bso much of\b|\bon other grounds\b|\baspects?\b|\bportions?\b"
)
HERE, UNNAMED = -1, None


@dataclass(frozen=True)
class Claim:
    overruled: int  # the number in the token
    by: int  # a number, or HERE for the opinion itself
    part: bool
    start: int  # of the sentence
    end: int


# "Pub. L. 96" and "Southern Ry. Co." do not end a sentence.
_BREAK = re.compile(
    r"(?<=[^\s.]{2}[.?!])[”\"’)]*(\s+)(?!Co\.|L\. \d)(?=[A-Z“\"§(\[])|(?<=§[.?!])(\s+)"
)


def sentences(text: str) -> list[tuple[int, int]]:
    """Where each sentence starts and ends."""
    breaks = [m.span(1 if m[1] else 2) for m in _BREAK.finditer(text)]
    starts = [0, *(end for _, end in breaks)]
    return list(zip(starts, [*(start for start, _ in breaks), len(text)], strict=True))


def claims(text: str, court: bool) -> list[Claim]:
    """What a text with tokens states. ``court``: it is from the opinion of the Court.

    A sentence that does not say by whom, such as "§1§ has long been overruled", is left out.
    """
    found = []
    for start, end in sentences(text):
        sentence = text[start:end]
        if "overrul" not in sentence.lower() or _is_question(sentence):
            continue
        for number, by, part in _stated(sentence, court):
            if by == HERE and _quoted(text, start, start + sentence.lower().index("overrul")):
                continue
            if by is not UNNAMED:
                found.append(Claim(number, by, part, start, end))
    return found


def _is_question(sentence: str) -> bool:
    return sentence.rstrip("”\"’')] ").endswith("?")


def _quoted(text: str, start: int, at: int) -> bool:
    """Inside a quotation, "we overrule" are the words of another opinion, or of a lawyer.

    ``start`` is where the sentence begins.
    """
    first = max(0, at - 1500)
    if text.rfind("“", first, at) > text.rfind("”", first, at):
        return True
    # Older texts have straight quotation marks, which look the same at both ends.
    return text.count('"', start, at) % 2 == 1


def _doubtful(clause: str, court: bool) -> bool:
    """A wish, a refusal, somebody else's view, or a ruling on a motion."""
    return bool(
        _REFUSED.search(clause)
        or _NOT_OURS.search(clause)
        or (_MODAL if court else _WISH).search(clause)
        or (_SHOULD.search(clause) and not _DECIDED.search(clause))
        or _BEFORE_MOTION.search(clause)
    )


def _clause(sentence: str, at: int) -> str:
    """The words before a position, back to the start of the clause."""
    start = max((m.end() for m in _CLAUSE.finditer(sentence) if m.end() <= at), default=0)
    return sentence[start:at]


_SUBJECT_WORD = re.compile(
    r"(?i)§|\b(?:we|it|they|this|that|these|those|both|which|the|our)\b|\w+\W+\w+\W+\w+"
)


def _statement(sentence: str, at: int) -> str:
    """The clause before a position. A clause without a subject goes on from the one before:
    "They were wrong and should be, and now are, overruled"."""
    clause = _clause(sentence, at)
    return clause if _SUBJECT_WORD.search(clause) else sentence[:at]


def _stated(sentence: str, court: bool) -> list[tuple[int, int | None, bool]]:
    """The number of the overruled decision, by whom, and whether only in part."""
    said = _passive(sentence, court) or _active(sentence, court) or _noun(sentence, court)
    if court:
        return said
    # "The Court has overruled §1§": in a dissent this is mostly an exaggeration.
    return [x for x in said if x[1] != UNNAMED] or _reported(sentence)


def _reported(sentence: str) -> list[tuple[int, int | None, bool]]:
    """What a separate opinion says that the Court does in the same case."""
    out = []
    for m in _REPORTED.finditer(sentence):
        if _IN_EFFECT.search(sentence) or _REFUSED.search(_clause(sentence, m.start())):
            continue
        part = bool(_PART.search(m[0]))
        out += [(n, HERE, part) for n in _numbers(m["whom"])]
    return out


def _noun(sentence: str, court: bool) -> list[tuple[int, int | None, bool]]:
    """ "The overruling of §1§ in §2§"."""
    out = []
    for m in _NOUN.finditer(sentence):
        if _doubtful(_clause(sentence, m.start()), court) or _THEN.match(sentence, m.end()):
            continue
        named = _BY.match(sentence, m.end())
        by = _number(named[1]) if named else UNNAMED
        out += [(n, by, False) for n in _listed(m["whom"]) if n != by]
    return out


def _passive(sentence: str, court: bool) -> list[tuple[int, int | None, bool]]:
    """ "§1§ was overruled by §2§", "§1§, overruled, §2§", "§1§ must be, and is, overruled"."""
    out = [
        (_number(m[1]), HERE, False)
        for m in _WHICH_WE.finditer(sentence)
        if court and not _doubtful(_clause(sentence, m.start()), court)
    ]
    for m in _PASSIVE.finditer(sentence):
        after = re.sub(r"^\s*\([^()]*\)(?=\s*(?:by|in)\b)", "", sentence[m.end() :])
        # In "see §1§; §2§, overruled by §3§" only the last one was overruled. So is only one in
        # "Unlike §1§, §2§ was overruled by §3§".
        verb = re.search(rf"\b{_BE}\b", m["mid"])
        many = verb and not re.search(r"(?i)\b(?:is|was|has|itself)\b", m["mid"])
        who = _numbers(m["who"]) if many else _numbers(m["who"])[-1:]
        at = m.end("who") - len(re.search(rf"{ONE}$", m["who"])[0])
        clause = _clause(sentence, m.start("who") if many else at) + m["mid"]
        if _doubtful(clause, court):
            continue
        # "§1§ is overruled; §2§ is affirmed" does not say that §2§ did it.
        named = _BY.match(after) or (not verb and _NEXT.match(after))
        if not named and not verb and not re.search(r"[,(]", m["mid"]):
            continue  # "the two cases that §2§ overruled"
        if not named and _STATUTE.match(after):
            continue
        if named:
            by = _number(named[1])
        elif verb and court and _NOW.search(m["mid"]) and not _PAST.search(m["mid"]):
            by = HERE
        else:
            by = UNNAMED
        part = bool(_PART.search(m["mid"] + after[:90]))
        if _GOES_ON.match(m["mid"]) and (first := _CARRIED.search(sentence, 0, at)):
            who = [_number(first[1])]
        elif chain := _CHAIN.search(sentence, 0, at):
            # "§1§, which overruled §2§, was itself overruled by §3§"
            first = _number(chain[1])
            out += [(n, first, False) for n in who]
            who = [first]
        out += [(n, by, part) for n in who if n != by]
    return out


def _active(sentence: str, court: bool) -> list[tuple[int, int | None, bool]]:
    """ "We overrule §1§", "§2§ overruled §1§", "in §2§ the Court overruled §1§"."""
    out = []
    for m in _ACTIVE.finditer(sentence):
        before = sentence[: m.start()]
        clause = _clause(sentence, m.start())
        word = re.match(r"\w+", m[0])[0].lower()
        if _doubtful(clause, court) or (word == "overruled" and _PASSIVE_BE.search(clause)):
            continue
        subject = _LAST.search(clause)
        inside = re.search(rf"(?i)\bin ({ONE})[^§]*$", clause)
        later = re.match(rf"\s*in ({ONE})", sentence[m.end() :])
        if word == "overruling" and not _PARTICIPLE.search(before):
            continue
        if word == "overruling" and _THEN.match(sentence, m.end()):
            continue
        if word == "overrules" and not court:
            continue  # "the Court in effect overrules" is what a dissent says
        if word == "overruled" and later and not subject:
            by = _number(later[1])  # "We overruled §1§ in §2§"
        elif word == "overrule" and inside:
            by = _number(inside[1])
        elif word == "overrule" or (word == "overrules" and not subject):
            if not court:
                continue  # dissents say that the Court "in effect" overrules what it does not
            if not _HERE.search(_statement(sentence, m.start())):
                continue  # "the Government seeks to overrule §1§"
            by = HERE
        elif subject:
            by = _number(subject[1])
        elif word == "overruling" and (
            next_one := re.match(rf"[.,]?\s*({ONE})", sentence[m.end() :])
        ):
            by = _number(next_one[1])  # "We reversed, overruling Smith. Jones, 700 U. S. 1"
        elif word == "overruling" and court and re.search(r"(?i)\bwe\b|\btoday\b", clause):
            by = HERE
        else:
            by = UNNAMED
        around = sentence[max(0, m.start() - 20) : m.end() + 90]  # "to that extent overruled §1§"
        part = bool(_PART.search(around))
        whom = _numbers(m["whom"].split(";")[0]) if word == "overruling" else _listed(m["whom"])
        if len(whom) > 1 and (_NEXT_VERB if by == HERE else _NEW_CLAUSE).match(sentence, m.end()):
            whom.pop()  # "We overrule §1§, and §2§ is reaffirmed"
        out += [(n, by, part) for n in whom if n != by]
    return out


def _listed(tokens: str) -> list[int]:
    """ "§1§; §2§; and §3§" is one list. In "overruling §1§ and §2§; §3§; §4§" new citations follow
    after the semicolon."""
    parts = tokens.split(";")
    one_list = re.search(r"\b(?:and|or|nor|as well as)\b|&", parts[-1])
    return _numbers(tokens if one_list else parts[0])


def _last(pattern: re.Pattern, text: str) -> int:
    return max((m.end() for m in pattern.finditer(text)), default=-1)


def _number(token: str) -> int:
    return int(token.strip("§"))


def _numbers(tokens: str) -> list[int]:
    return [int(n) for n in re.findall(r"§(\d+)§", tokens)]


LOOK_BACK = 1300  # characters before the sentence


@dataclass(frozen=True)
class Question:
    """A statement that something was overruled, and the decisions that it may be about."""

    numbers: tuple[int, ...]  # tokens in the sentence and shortly before it
    by: int  # a number, or HERE
    start: int  # of the sentence
    end: int


def open_questions(text: str, court: bool) -> list[Question]:
    """ "They are now overruled": the grammar says by whom. Who "they" are is for a model.

    Sentences that do not say by whom ("it was later overruled") are left out. They were two thirds
    of all questions, a small model said yes to most of them, and they could reach at most 7 more of
    the 88 development cases.
    """
    out, sentence = [], ""
    for start, end in sentences(text):
        previous, sentence = sentence, text[start:end]
        cue = _CUE.search(sentence)
        if not cue or _is_question(sentence) or _stated(sentence, court):
            continue
        by = _who(sentence, court, previous)
        if by is None or (by == HERE and _quoted(text, start, start + cue.start())):
            continue
        before = text[max(0, start - LOOK_BACK) : start]
        if near := tuple(n for n in _numbers(before) + _numbers(sentence) if n != by):
            out.append(Question(near, by, start, end))
    return out


# Other words for the same thing. "Repudiated", "abandoned", "departed from" and the like were tried
# on the development cases: thousands of sentences, and next to no overruling that was not found.
_NO_LONGER = re.compile(
    r"(?i)\bno longer\s+(?:(?:be|is|are|a|as|the|deemed|regarded|considered|treated)\s+)*"
    r"(?:good law|valid|sound|viable|controlling|authorit\w+|followed|survives?|stands?)\b"
    r"|\bwe (?:can )?no longer (?:adhere to|follow)\b"
)
_CUE = re.compile(r"(?i)overrul|no longer")
_IS = re.compile(rf"(?i)\b(?:is|are|be)\b(?:[\s,]|{_ADVERB}\b)*$")
_PASSIVE_BE = re.compile(rf"(?i)\b{_BE}\b(?:[\s,]|{_ADVERB}\b)*$")
_WAS = re.compile(r"(?i)\b(?:was|were|been|has|have|had|since|long|later|subsequently)\b[^,;]*$")
_SUBJECT = re.compile(rf"({ONE})(?:[\s,]|{_ADVERB}\b)*$", re.I)
# "is overruled by that in 3 Swan 9", which is a state court
_BY_ANOTHER = re.compile(
    r"(?i)\s*(?:\w+\s+){0,2}?by\b(?!\s+(?:the \w+ in )?(?:this|our|us|what we)\b)"
)
_HERE = re.compile(r"(?i)\b(?:we|our|today|hereby)\b")


# What was overruled has to be a decision: "that case", "both", "it", but not "the offer".
_DECISION = (
    r"(?:cases?|decisions?|holdings?|rulings?|doctrines?|rules?|views?|precedents?|opinions?"
    r"|authorit(?:y|ies)|conclusions?|principles?|language|statements?|parts?)"
)
_THAT = r"(?:the|that|this|those|these|such|our|whose|each|earlier|prior|previous|former)"
_THING_BEFORE = re.compile(
    rf"(?i)\b(?:it|they|which|both)\b|\b{_THAT}\b[^,;]{{0,90}}\b{_DECISION}\b"
    rf"|\b{_DECISION}\b[^,;]*{ONE}"
)
_THING_AFTER = re.compile(
    rf"(?i)[\s,“]*(?:\w+\s+){{0,4}}?(?:(?:it|them|both)\b|{_THAT}\b[^,;]{{0,90}}\b{_DECISION}\b)"
)
_PRONOUN = re.compile(r"(?i)^[\s,“]*(?:\w+\s+)*?(?:it|they|them|which|both)$")
_DECISIONS = re.compile(rf"(?i)\b{_DECISION}\b")
_PRECEDENT = re.compile(rf"(?i)\b{_DECISION}\b|{ONE}")
_OTHER_COURT = re.compile(
    r"(?i)\b(?:courts? of appeals?|supreme court of (?!the united)|state (?:supreme )?courts?"
    r"|(?:district|circuit|trial|lower) (?:court|judge)|courts? below|legislature|house of lords"
    r"|solicitor|department|commission(?:er)?|secretary)\b|\bF\. ?[23]d\b"
)


def _who(sentence: str, court: bool, before: str) -> int | None:
    """By whom, if the sentence states an overruling and says so.

    `before` is the sentence in front of it: "A demurrer was filed. It was overruled."
    """
    for cue in re.finditer(r"(?i)\boverrul(?:ed|es|e|ing)\b", sentence):
        clause, after = _statement(sentence, cue.start()), sentence[cue.end() :]
        if _doubtful(clause, court) or _AFTER_MOTION.match(after):
            continue
        word, subject = cue[0].lower(), _SUBJECT.search(clause)
        passive = word == "overruled" and (
            not _THING_AFTER.match(after) or _PASSIVE_BE.search(clause)
        )
        named = word == "overruled" and (_BY.match(after) or _NEXT.match(after))
        about = _THING_BEFORE.search(clause) if passive else _THING_AFTER.match(after)
        if not about and not (named and _THING_BEFORE.search(after)):
            continue
        if about and _PRONOUN.search(about[0]):
            # "It" may be an objection. The nearest noun decides: a motion, or a decision.
            here_before = sentence[: cue.start()]
            if _last(_ABOUT_MOTION, here_before) > _last(_DECISIONS, here_before):
                continue
            words = f"{before} {here_before}"
            if _last(_ABOUT_MOTION, words) > _last(_PRECEDENT, words):
                continue
        here = court and bool(_HERE.search(clause))
        if named:
            return _number(named[1])
        if word in ("overruled", "overruling") and subject:
            return _number(subject[1])  # "§2§ expressly overruled that decision"
        if word == "overruled":
            if _BY_ANOTHER.match(after):
                continue
            if court and _IS.search(clause) and not _WAS.search(clause):
                return HERE
        elif here:
            return HERE
    if court and (m := _NO_LONGER.search(sentence)):
        clause, before = _statement(sentence, m.start()), sentence[: m.start()]
        about = _THING_BEFORE.search(before) or _numbers(before) or m[0].lower().startswith("we")
        doubt = _doubtful(clause, True) or _WAS.search(clause) or _OTHER_COURT.search(clause)
        return HERE if about and not doubt else None
    return None
