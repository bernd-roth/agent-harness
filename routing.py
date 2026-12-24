"""Route one user request locally. Model replies and tool results never select tools."""

import re


INSPECT = {"list_files", "read_file", "search_text"}
EDIT = "replace_text"

# Recognize typical Android paths and filenames, including ones in inline backticks.
FILE = re.compile(r"\b[\w-]+[/\\][\w.-]+|\b[\w-]+\.(?:kts?|java|xml|gradle|"
                  r"properties|toml|json|ya?ml|md|txt|py|js|ts|html|css|sql|cpp|h)\b")
PROJECT = re.compile(r"\b(?:project|repo(?:sitory)?|codebase|workspace|our app|this app|"
                     r"my app|our code|this build)\b")
LIST = re.compile(r"\b(?:ls|list_files|project (?:structure|tree)|list [\w.-]+[/\\]|"
                  r"(?:what|which) files are (?:here|in|under)|"
                  r"(?:list|show|what(?:'s| is) in)\b[^\n.?!]{0,40}"
                  r"\b(?:files|folders?|director(?:y|ies)|root|tree))\b")
SEARCH = re.compile(r"\b(?:search(?:_text)?|grep|find|locate|look up|look for|usages|references|"
                    r"where (?:is|are|does|do))\b")
READ = re.compile(r"\b(?:read(?:_file)?|open|inspect|review|explain|summari[sz]e|debug|"
                  r"check|analy[sz]e|tell me about|show (?:me )?(?:its |the )?(?:code|contents))\b")
# Require a request to change something. "Search for fix" is a search.
CHANGE = re.compile(r"(?:^|[.,!?:]\s+|\b(?:and|then|please|now|can you|could you|would you|"
                    r"want you to|call|use)\s+)(replace(?:_text)?|change|edit|modify|update|"
                    r"fix|rename|remove|delete|refactor|add|implement|patch|rewrite|correct)\b")
READ_ONLY = re.compile(r"\b(?:read[- ]only|no (?:edits?|changes?|writes?)|"
                       r"(?:do not|don't|don’t|never|without) (?:\w+ ){0,2}(?:edit|chang|modif|"
                       r"writ|replac|updat|fix|delet|remov|renam|refactor|patch)\w*)\b")
NO_TOOLS = re.compile(r"\b(?:no tools|without (?:using )?tools|don't use tools|do not use tools)\b")
FOLLOW_UP = re.compile(r"\b(?:it|that|there|them|those|same|next (?:lines?|\d+)|continue)\b")
GENERAL = re.compile(r"(?:how (?:can|do|should) i|(?:explain |show me )?how to|what (?:is|are))\b")
CALCULATION = re.compile(
    r"(?:(?:what(?:'s| is)|calculate|compute|evaluate)\s+)?"
    r"[-+ (]*\d[\d.() ]*[-+*/×÷%x^][\d.() +*/×÷%x^-]*\d[) ]*[?=.!]?",
    re.IGNORECASE,
)


def standalone_calculation(prompt):
    """Recognize self-contained arithmetic for context selection. Qwen still answers."""
    return len(prompt) <= 256 and bool(CALCULATION.fullmatch(prompt.strip()))

# Match the entire request. A second file, line range, condition or extra action
# should go to the regular tool loop. Preserve case and spaces inside quotes.
DIRECT_READ = re.compile(
    r"(?:(?:can|could|would) you\s+)?(?:please\s+)?read\s+(?:(?:the\s+)?file\s+)?"
    r"""(?:(?P<quote>["'`])(?P<quoted>[^"'`\r\n]+)(?P=quote)|(?P<bare>[\w./\\-]*\w))"""
    r"(?:,?\s+(?:and\s+|then\s+)?(?:explain|summari[sz]e|describe|tell me)"
    r"(?:\s+(?:it|this file|what it does|how it works))?)?[.!?]?",
    re.IGNORECASE,
)


def direct_read_path(prompt):
    """Recognize a literal project file. Workspace.read_file still validates access."""
    match = DIRECT_READ.fullmatch(prompt.strip())
    if not match:
        return None
    path = match["quoted"] or match["bare"]
    if path.startswith(("/", "\\", "~")) or ".." in re.split(r"[/\\]", path):
        return None
    return path if FILE.search(path.casefold()) else None


def infer(prompt, previous="", custom=()):
    """Match common tasks. Use prior user intent only to resolve short follow-ups."""
    # Pasted code and quoted search terms aren't requests to perform actions.
    task = re.sub(r"```.*?(?:```|$)", " ", prompt, flags=re.S).strip().casefold()
    text = re.sub(r'"[^"\n]*"|`[^`\n]*`', " ", task)
    if NO_TOOLS.search(text):
        return set()
    # New functions can be requested by name without changing these rules.
    selected = set(custom).intersection(re.findall(r"\w+", text)) if custom else set()
    project = PROJECT.search(text)
    file = FILE.search(task)
    if GENERAL.match(text) and not project and not (file and re.search(r"\b(?:in|inside|from)\b", text)):
        return selected

    listing = LIST.search(text) or text == "list ."
    searching = SEARCH.search(text)
    reading = READ.search(text) or ("show" in text and "file" in text and not listing)
    change = CHANGE.search(text)
    editing = change and not READ_ONLY.search(text)
    if editing and change[1] in {"add", "implement", "rewrite", "correct"} and not (file or project):
        editing = False  # Usually a standalone coding or writing request.
    if listing:
        selected.add("list_files")
    if searching:
        selected.add("search_text")
    if ((file and not (listing or searching)) or "read_file" in text
            or (reading and (file or searching or "file" in text))):
        selected.add("read_file")

    if previous and FOLLOW_UP.search(text) and not (file or listing or searching):
        prior = infer(previous) & INSPECT
        if prior and (reading or editing or "line" in text):
            selected.add("read_file")
        elif prior and "continue" in text:
            selected.update(prior)

    if editing:
        selected.add(EDIT)
        if "read_file" not in selected:
            selected.update(INSPECT)
    if project and not selected:
        selected.update(INSPECT)
    return selected


def route(prompt, history, tools):
    """Return the model-facing task and an ordered subset of registered tools."""
    override = re.match(r"\s*\[tools=([^\]]*)\]\s*", prompt)
    if override:
        names = override[1].strip()
        prompt = prompt[override.end():]
        if not prompt.strip() or not names:
            raise ValueError("Use [tools=none], [tools=all] or [tools=name,...] followed by a task.")
        if names == "all":
            selected = set(tools)
        elif names == "none":
            selected = set()
        else:
            selected = {name.strip() for name in names.split(",")}
            if selected.difference(tools):
                raise ValueError("Unavailable tool. Registered tools: " + (", ".join(tools) or "none"))
    else:
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        selected = infer(prompt, previous, set(tools) - INSPECT - {EDIT})
    return prompt, {name: tool for name, tool in tools.items() if name in selected}


# Continue provides the actual definitions, argument names and tool policies.
# A Plan request may only use inspection tools, even if a client offers more.
IDE_INSPECT = {
    "read_file", "read_currently_open_file", "file_glob_search", "ls", "list_files",
    "grep_search", "search_text", "view_diff", "read_skill", "codebase_search",
    "fetch_url_content", "search_web",
}


def ide_tools(prompt, previous, offered, plan):
    """Narrow common IDE tasks and leave complex Agent tasks to the IDE's tool policy."""
    if plan or READ_ONLY.search(prompt.casefold()):
        offered = {k: v for k, v in offered.items() if k in IDE_INSPECT}
    if prompt.lstrip().startswith("[tools="):
        return route(prompt, [], offered)
    text = prompt.strip().casefold()
    if not offered or standalone_calculation(prompt) or NO_TOOLS.search(text) or re.fullmatch(
            r"(?:hi|hello|hey|thanks|thank you)[.!? ]*", text):
        return prompt, {}
    if (GENERAL.match(text) and not PROJECT.search(text) and not FILE.search(text)
            and not FOLLOW_UP.search(text) and not SEARCH.search(text)
            and not re.search(r"\b(?:my|our|this|current|file|build|diff|commit|branch|code)\b", text)):
        return prompt, {}
    intent = infer(prompt, previous)
    if intent == {"list_files"}:
        names = {"ls", "list_files"}
    elif intent == {"read_file"} and direct_read_path(prompt):
        names = {"read_file"}
    elif intent == {"search_text"}:
        names = {"grep_search", "search_text", "file_glob_search", "read_file"}
    elif intent and intent <= INSPECT and READ.search(text):
        names = IDE_INSPECT
    else:
        return prompt, offered
    selected = {k: v for k, v in offered.items() if k in names}
    return prompt, selected or offered
