"""Reading a CV or a job advertisement, and finding the questions that are hiding in it.

Without Claude this is done by rules, and the rules look for what interviewers look for: a claim without
a number, a word like "led" or "responsible for", and something the job asks for that the CV never mentions.
"""

import io
import re
import zipfile
from collections.abc import Sequence

from jawab.bank import Point, Question
from jawab.core.errors import Invalid

MAX_PAGES = 12
MAX_CHARS = 40_000
MAX_UNPACKED = 20_000_000

_BETTER = r"improv|increas|reduc|optimi[sz]|speed|accelerat|boost|grew|cut\b|lower|enhanc|streamlin|automat"
_LEAD = r"\bled\b|\blead\b|\bmanag|\bcoordinat|\bmentor|\bheaded\b|responsible for|\bsupervis"
_MADE = r"\bbuilt\b|\bdevelop|\bdesign|\bcreat|\blaunch|\bimplement|\bwrote\b|\bintroduc|\bmigrat|\bset up\b"
_NUMBER = re.compile(
    r"\d+\s?(%|percent|x\b|k\b|users|customers|ms|s\b|seconds|minutes|hours|days|people|million|times)|[$€£₹]\s?\d",
    re.I,
)

SKILLS = [
    "Python", "Java", "JavaScript", "TypeScript", "React", "Angular", "Vue", "Svelte", "Next.js", "Node.js", "Go", "Rust", "C#", "C++", "PHP", "Ruby",
    "Kotlin", "Swift", "Flutter", "Django", "FastAPI", "Spring", "Laravel", ".NET", "GraphQL", "REST", "gRPC", "PostgreSQL", "MySQL", "MongoDB",
    "Redis", "Kafka", "RabbitMQ", "Elasticsearch", "Docker", "Kubernetes", "Terraform", "AWS", "Azure", "Google Cloud", "Linux", "CI/CD", "SQL",
    "Excel", "Tableau", "Power BI", "Looker", "dbt", "Airflow", "Spark", "pandas", "A/B testing", "statistics", "machine learning", "Figma",
    "user research", "roadmap", "Scrum", "Jira", "accessibility", "testing", "security", "SAP", "Salesforce",
]  # fmt: skip


def read(name: str, data: bytes) -> str:
    """The text of a PDF, a Word document or a text file."""
    try:
        if data[:5] == b"%PDF-":
            text = _pdf(data)
        elif data[:2] == b"PK":
            text = _docx(data)
        else:
            text = data.decode("utf-8-sig")
            if any(ord(c) < 32 and c not in "\t\n\r\f" for c in text[:4000]):
                raise ValueError("not a text")
    except (UnicodeDecodeError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise Invalid(f"“{name}” could not be read. A PDF, a Word document (.docx) or plain text works.") from exc
    text = tidy(text)
    if len(text) < 80:
        raise Invalid(f"There is hardly any text in “{name}”. If it is a scan, please paste the text instead.")
    return text


def tidy(text: str) -> str:
    text = text.replace("\r", "\n").replace("\x00", "").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n\s*", "\n\n", text).strip()[:MAX_CHARS]


def _pdf(data: bytes) -> str:
    import pypdfium2 as pdfium

    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise ValueError("not a readable PDF") from exc
    try:
        return "\n".join(document[n].get_textpage().get_text_bounded() for n in range(min(len(document), MAX_PAGES)))
    finally:
        document.close()


def _docx(data: bytes) -> str:
    from lxml import etree

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if archive.getinfo("word/document.xml").file_size > MAX_UNPACKED:
            raise ValueError("too large")
        xml = archive.read("word/document.xml")
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    try:
        root = etree.fromstring(xml, parser)
    except etree.XMLSyntaxError as exc:
        raise ValueError("broken document") from exc
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    return "\n".join("".join(str(t.text or "") for t in p.iter(f"{w}t")) for p in root.iter(f"{w}p"))


def lines(text: str) -> list[str]:
    """The statements of a CV. PDF lines that were broken in the middle are put together again."""
    out: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        bullet = re.match(r"^[•▪●◦○\-–—*·]\s*", line)
        line = re.sub(r"^[•▪●◦○\-–—*·]\s*", "", line)
        if not line:
            out.append("")
        elif out and out[-1] and not bullet and line[0].islower():
            out[-1] += " " + line
        else:
            out.append(line)
    return [line for line in out if 4 <= len(line.split()) <= 45]


def skills(text: str) -> set[str]:
    return {
        s
        for s in SKILLS
        if re.search(rf"(?<![\w.]){re.escape(s)}(?![\w+#])", text, re.I if len(s) > 4 or s.islower() else 0)
    }


def _short(line: str) -> str:
    line = line.rstrip(".;,")
    words = line.split()
    return line if len(words) <= 16 else " ".join(words[:15]) + " and so on"


_OWN = Point("Makes their own part clear", "The speaker says what they did personally.",
             ["i built", "i wrote", "i did", "i decided", "my part", "i made", "i was"], "Which part of that was yours?")  # fmt: skip
_HOW = Point("Explains how it was done", "The speaker explains step by step how they did it.",
             ["first", "then", "because", "started", "after that", "so i"], "How exactly did you do it?")  # fmt: skip
_MUCH = Point("Gives a number", "The speaker gives a number that shows the result.",
              ["percent", "from", "seconds", "hours", "users", "times", "half", "thousand"], "By how much?")  # fmt: skip
_KNOW = Point("Says how it was measured", "The speaker says how they measured or noticed the result.",
              ["measured", "compared", "before", "after", "dashboard", "checked", "test", "noticed"], "How did you measure that?")  # fmt: skip
_HARD = Point("Tells about a difficulty", "The speaker describes a difficulty and what they did about it.",
              ["difficult", "problem", "hard", "did not work", "didn't work", "stuck", "challenge"], "What was the hardest part?")  # fmt: skip
_PEOPLE = Point("Says how many people, and who", "The speaker says how many people were in the team or who they were.",
                ["people", "team of", "two", "three", "four", "five", "developers", "colleagues"], "How many people was that?")  # fmt: skip


def questions(cv: str, job: str = "", count: int = 6) -> list[Question]:
    better, lead, made = [], [], []
    for line in lines(cv):
        if re.search(_BETTER, line, re.I) and not _NUMBER.search(line):
            better.append(line)
        elif re.search(_LEAD, line, re.I):
            lead.append(line)
        elif re.search(_MADE, line, re.I):
            made.append(line)
    out: list[Question] = []

    def add(topic: str, ask: str, points: Sequence[Point], source: str) -> None:
        out.append(Question(f"paper-{len(out)}", topic, ask, list(points), kind="paper", level=2, source=source))

    missing = sorted(skills(job) - skills(cv), key=lambda s: job.lower().find(s.lower())) if job else []
    for line in better[:3]:
        add(
            "Your CV",
            f"You write: “{_short(line)}”. By how much, and how do you know?",
            [_MUCH, _KNOW, _OWN, _HOW],
            line,
        )
    for skill in missing[:2]:
        source = next((x for x in lines(job) if skill.lower() in x.lower()), skill)
        add("The advertisement", f"The job asks for {skill}, and I cannot find it in your CV. How do you deal with that?", [
            Point("Is honest about it", "The speaker says how much experience they have with it.",
                  ["not yet", "never", "a little", "have not", "haven't", "once", "honest", "used"], f"Have you ever worked with {skill}?"),
            Point("Names something close to it", "The speaker names similar experience that helps.",
                  ["similar", "but i", "same", "comparable", "worked with", "instead", "know"], "What do you know that comes closest?"),
            Point("Has a plan for learning it", "The speaker says how they would learn it.",
                  ["learn", "first week", "course", "small project", "read", "documentation", "month"], "What would your first two weeks look like?"),
        ], source)  # fmt: skip
    for line in lead[:2]:
        add(
            "Your CV",
            f"Your CV says: “{_short(line)}”. What did that look like on an ordinary Tuesday?",
            [_OWN, _PEOPLE, _HARD, _MUCH],
            line,
        )
    for line in made[:3]:
        add(
            "Your CV",
            f"Tell me about this one: “{_short(line)}”. What was the hardest decision?",
            [_HARD, _HOW, _OWN, _MUCH],
            line,
        )
    return out[:count]
