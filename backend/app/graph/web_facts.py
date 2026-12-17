"""Extract small, source-bound facts from web framework calls and route declarations."""
import re
import posixpath
from datetime import date, datetime, timezone
from pathlib import Path

from app.tools.code_index import path_class


def _firestore_condition(access, condition):
    """Describe a checked-in rule and distinguish it from deployed policy."""
    access = " and ".join(part.strip() for part in access.split(","))
    match = re.fullmatch(r"request\.time\s*<\s*timestamp\.date\(\s*(\d{4}),\s*(\d{1,2}),\s*(\d{1,2})\s*\)", condition)
    if match:
        try:
            cutoff = date(*(int(value) for value in match.groups()))
        except ValueError:
            cutoff = None
        if cutoff:
            timing = "That cutoff has passed." if cutoff <= datetime.now(timezone.utc).date() else ""
            return f"The checked-in rule allows {access} only before {cutoff.isoformat()} UTC. {timing} Check the deployed rules separately."
    return f"The checked-in Firestore rules conditionally allow {access} when {condition}. Check the deployed rules separately."


def _runtime_write(path, lines, index):
    """Bind a collection reference to the operation that writes it."""
    if path_class(path) != "prod" or re.match(r"seed|fixture", Path(path).stem, re.I):
        return None
    line = lines[index]
    direct = re.search(r"\b(?:addDoc|setDoc|updateDoc)\(\s*(?:collection|doc)\(\w+,\s*['\x22]([\w-]+)", line)
    if direct:
        return direct[1], index
    binding = re.search(r"\b(?:const|let)\s+(\w+)\s*=\s*(?:collection|doc)\(\w+,\s*['\x22]([\w-]+)", line)
    if binding:
        for end in range(index+1, min(index+4, len(lines))):
            if re.search(r"\b(?:addDoc|setDoc|updateDoc)\(\s*" + re.escape(binding[1]) + r"\s*,", lines[end]):
                return binding[2], end
    return None


def web_facts(files, question, overview=False):
    backend = bool(re.search(r"\b(?:backend|database|firebase|services?|firestore|through repo)\b",question,re.I))
    location = bool(re.search(r"\b(?:geo\w*|location|radius|proximity)\b",question,re.I))
    if not (overview or backend or location):
        return []
    facts = {}

    for path,lines in files.items():
        if path_class(path) in {"example","test","doc","changelog"}:
            continue
        if Path(path).suffix not in {".js",".jsx",".ts",".tsx",".rules"}:
            continue

        def record(goal, first, last, text):
            if goal in facts or last-first >= 45:
                return
            facts[goal] = dict(goal=goal, file_path=path,start_line=first+1,end_line=last+1,
                               source_text="\n".join(lines[first:last+1]),claim=text)

        text = "\n".join(lines)
        if overview and "<Route " in text:
            seen = set()
            for n,line in enumerate(lines):
                role = re.search(r'requiredRole=["\x27](\w+)["\x27]',line)
                if not role or role[1] in seen or len(seen) >= 3:
                    continue
                seen.add(role[1])
                candidates = []
                for i in range(n,min(n+44,len(lines)-1)):
                    if role[0] in lines[i]:
                        page = re.search(r"<([A-Z]\w+)\s*/>",lines[i+1])
                        if page:
                            candidates.append((i+1,re.sub(r"(?<=[a-z])(?=[A-Z])"," ",page[1]).lower()))
                if candidates:
                    pages = ", ".join(label for _, label in candidates[:5])
                    record("Routes for "+role[1],n-1 if n else 0,candidates[min(4,len(candidates)-1)][0],
                           f"The {role[1]} role is required for these pages — {pages}.")

        if backend or overview:
            init = [i for i,line in enumerate(lines) if re.search(r"=\s*(?:initializeApp|getAuth|getFirestore)\(",line)]
            if len(init)>=3 and all(x in text for x in ("firebase/app","initializeApp(","getFirestore(","getAuth(")):
                record("Firebase initialization",init[0],init[-1],
                       "The client initializes Firebase and creates Authentication and Firestore clients.")
            for n,line in enumerate(lines):
                if re.search(r"\bawait signInWithEmailAndPassword\(",line):
                    record("Account sign-in",max(n-2,0),n,"Firebase Authentication handles email and password sign-in.")
                if not backend:
                    continue
                rule = re.search(r"allow (.+?): if (.+?);",line)
                if path.endswith(".rules") and rule and "service cloud.firestore" in text:
                    record("Firestore security rules",max(0,n-12),n,
                           _firestore_condition(rule[1], rule[2]))
                write = _runtime_write(path, lines, n)
                if write:
                    collection, end = write
                    record("Database writes to "+collection, n, end,
                           f"The runtime code writes documents to the {collection} collection in Firestore.")
        if (location or overview) and "getCurrentPosition(" in text:
            for n,line in enumerate(lines):
                if "getCurrentPosition(" not in line:
                    continue
                for j in range(n,min(n+43,len(lines))):
                    span = "\n".join(lines[n:j+1])
                    if not ("coords.latitude" in span and "coords.longitude" in span):
                        continue
                    role = re.sub(r"([a-z])([A-Z])",r"\1 \2",Path(path).stem)
                    check = re.search(r"\b(\w+)\s*(<=|<)\s*([\w.]*radius\w*)",lines[j],re.I)
                    if check and "distance" in span.lower():
                        limit = "at most" if check[2]=="<=" else "less than"
                        method = "Haversine " if "haversine" in span.lower() else ""
                        record("Location boundary",n,j,
                               f"{role} checks whether the {method}distance from the GPS coordinates is {limit} the radius ({check[3]}).")
                        break
                    call = re.search(r"(\w+)\([^;]*\.lat,\s*[\w.]+\.lng,\s*radius",lines[j])
                    if call:
                        record("Location origin",n,j,
                               f"{role} reads the device location and passes latitude, longitude and radius to {call[1]}.")
                        break
    priority = ["Firebase initialization", "Account sign-in", "Location origin", "Location boundary"]
    return sorted(facts.values(), key=lambda f: priority.index(f["goal"]) if f["goal"] in priority else 4)[:10]


def web_feature_facts(files):
    """Collect executable user-facing actions for a role-based web overview."""
    facts = web_facts(files, "features", overview=True)
    if sum(f["goal"].startswith("Routes for ") for f in facts) < 2:
        return []
    actions = {}
    patterns = (
        ("Class creation", r"await\s+createClass\(\s*\{", r"^\s*\}\);", "The class screen can create classes."),
        ("Bulk attendance", r"function markAll\(status\)", r"await markBulkAttendance\(", "The attendance screen can set a status for the whole roster and save attendance in bulk."),
        ("Attendance reporting", r"chartData.*\.map\(", r"percentage", "Reports prepare chart data with each student's attendance percentage for the selected class."),
        ("Student self check-in", r"type:\s*['\x22]MARK_ATTENDANCE", r"studentId:\s*state\.activeStudentId.*status:\s*['\x22]present", "Students can submit a present status for their own account and the selected class."),
    )
    for path, lines in files.items():
        if Path(path).suffix not in {".jsx", ".tsx"} or path_class(path) != "prod":
            continue
        for goal, opening, closing, claim in patterns:
            for start, line in enumerate(lines):
                if goal in actions or not re.search(opening, line):
                    continue
                end = next((i for i in range(start, min(start+24, len(lines))) if re.search(closing, lines[i])), None)
                if end is None:
                    continue
                span = "\n".join(lines[start:end+1])
                if goal == "Bulk attendance" and "studentIds" not in span:
                    continue
                actions[goal] = _source_fact(goal, path, lines, start, end, claim)
    return [*facts, *actions.values()] if len(actions) >= 3 else []


def _source_fact(goal, path, lines, start, end, claim):
    return dict(goal=goal, file_path=path, start_line=start+1, end_line=end+1,
                source_text="\n".join(lines[start:end+1]), claim=claim)


def _attendance_write_fact(files, page, handler_name):
    """Find the imported persistence call and cite its actual Firestore write."""
    source = "\n".join(files[page])
    match = re.search(r"import\s+\{[^}]*\b" + re.escape(handler_name) +
                      r"\b[^}]*\}\s+from\s+['\x22](\.[^'\x22]+)", source)
    if not match:
        return None
    base = posixpath.normpath(posixpath.join(posixpath.dirname(page), match[1]))
    for path in (base, *(base+ext for ext in (".js", ".jsx", ".ts", ".tsx"))):
        lines = files.get(path, [])
        for start, line in enumerate(lines):
            if not re.search(r"\bfunction\s+" + re.escape(handler_name) + r"\(", line):
                continue
            for end in range(start+1, min(start+16, len(lines))):
                span = "\n".join(lines[start:end+1])
                if (re.search(r"doc\(\w+,\s*['\x22]attendance['\x22]", span)
                    and re.search(r"await\s+setDoc\(", span) and "status," in lines[end]):
                    return _source_fact("Attendance storage", path, lines, start, end,
                                        "The service writes the status to a Firestore attendance document for that student, class and date.")
    return None


def geofence_facts(files):
    """Trace the same page's radius check, gated button and attendance call."""
    facts = web_facts(files, "geofence")
    by_goal = {fact["goal"]: fact for fact in facts}
    if {"Location origin", "Location boundary"} - by_goal.keys():
        return []
    origin, boundary = by_goal["Location origin"], by_goal["Location boundary"]
    path = boundary["file_path"]
    lines = files[path]
    for index, line in enumerate(lines):
        if not re.search(r"\bactive\s*&&\s*!alreadyMarked\s*&&\s*\w+\.status\s*===\s*['\x22]inRange", line):
            continue
        for target in range(index+1, min(index+13, len(lines))):
            handler = re.search(r"onClick=\{\(\)\s*=>\s*(\w+)\(", lines[target])
            if not handler:
                continue
            for start, declaration in enumerate(lines):
                if not re.search(r"\bfunction\s+" + re.escape(handler[1]) + r"\(", declaration):
                    continue
                for end in range(start+1, min(start+12, len(lines))):
                    write = re.search(r"await\s+(\w+)\([^\n]+,\s*['\x22]present['\x22]\)", lines[end])
                    if not write:
                        continue
                    storage = _attendance_write_fact(files, path, write[1])
                    return [
                        {**origin, "claim": "A geofence is a virtual boundary around a location. " + origin["claim"]},
                        boundary,
                        _source_fact("In-range action", path, lines, index, target,
                                     "The UI offers the check-in button when the session is active, attendance has not been marked, and the location check is in range."),
                        _source_fact("Attendance submission", path, lines, start, end,
                                     f"Pressing the button calls {write[1]} with the student's ID, class, date and a present status."),
                        *([storage] if storage else []),
                    ]
    return []
