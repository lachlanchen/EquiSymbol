"""Retrospective reporting strata only. Never imported from a reader or trainer."""

import re
import unicodedata

TESTS = {
    "en": {
        "when": r"^(?:when|(?:in |on |during |at )?(?:what|which) (?:years?|dates?|months?|days?|centur(?:y|ies)|decades?|time|period))\b",
        "where": r"^(?:where|(?:in |at |from |to )?(?:what|which) (?:countries|country|cities|city|town|village|locations?|places?|continent|province|region|state|island|river))\b",
        "who": r"^who(?:m|se)?\b",
    },
    "zh": {
        "when": r"何[時时年月日]|什[麽么麼][時时](?:候|間|间|期)|[哪几幾]一?[年月日天]|哪個?(?:世[紀纪]|年代)|哪[时時]",
        "where": r"[哪那][里裡裏儿兒]|何[处處地]|什[么麼麽]地方|哪一?(?:个|個|座|一)?(?:國|国|城|省|州|地|村|[島岛]|大洲|鎮|镇)|哪[处處]",
        "who": r"[谁誰]|何人|什[么麼麽]人|哪一?位",
    },
}


def stratum(question, language):
    s = unicodedata.normalize("NFKC", question).strip().casefold()
    labels = [k for k, pattern in TESTS[language].items() if re.search(pattern, s)]
    return labels[0] if len(labels) == 1 else ("multiple" if labels else "other")
