"""Extract small, source-bound facts from web framework calls and route declarations."""
import re
from pathlib import Path

from app.tools.code_index import path_class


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
                           f"The Firestore security rules allow {rule[1]} under this condition — {rule[2]}.")
                collection = re.search(r"\b(?:collection|doc)\(\w+,\s*['\x22]([\w-]+)",line)
                if collection and path_class(path) == "prod" and re.search(r"\b(?:addDoc|setDoc|updateDoc)\("," ".join(lines[n:n+3])):
                    record("Database writes in "+Path(path).name,max(0,n-2),min(n+4,len(lines)-1),
                           f"The Firestore service writes documents in the {collection[1]} collection.")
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
