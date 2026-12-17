# Module purpose: extract only facts explicitly declared by the user.
# This module is policy-neutral and never creates facts from model guesses.
# Pinecone: no namespace is accessed here; extracted facts are usually passed to
# memory.py, where facts are stored in the customer-memory namespace per thread.
"""Extract explicit personal facts. Store only user-declared facts, never model guesses."""

# Import re because the extraction rules below use regular expressions.
# This has no direct Pinecone namespace: it only analyzes text locally.
import re

# PATTERNS is the ordered configuration used by extract_facts().
# Pinecone namespace: none; this list defines local extraction rules only.
PATTERNS = [
    # Extract a name after "my name is" for the facts key "name".
    # The lookahead stops the match before and, punctuation, or end of text.
    # No Pinecone namespace is used by this pattern.
    ('name', r'\bmy name is\s+([a-z][a-z -]{0,35}?)(?=\s+and\b|[.,!?]|$)'),

    # Extract British-style or American-style "favorite programming language".
    # "favou?r ite" in the regex means the optional u recognizes both spellings;
    # the spelling means: favorite and favourite both match.
    # No Pinecone namespace is used by this pattern.
    ('favorite_programming_language', r'\bmy favou?rite programming language is\s+([a-z+#.0-9-]+)'),

    # Extract an explicitly stated programming-language preference.
    # The alternatives cover common preference phrases and supported languages.
    # No Pinecone namespace is used by this pattern.
    ('favorite_programming_language', r'\b(?:i prefer|i now prefer|i prefer using)\s+(python|java|javascript|typescript|go|rust|c\+\+|c#)\b'),

    # Extract an explicitly declared order ID in ORD plus four digits format.
    # Optional spaces or a hyphen are accepted before the four digits.
    # No Pinecone namespace is used by this pattern.
    ('order_id', r'\b(ORD[- ]?\d{4})\b'),

    # Extract an explicit email, SMS, text, or phone notification preference.
    # No Pinecone namespace is used by this pattern.
    ('notification_preference', r'\bi prefer\s+(email|sms|text|phone)\s+notifications?'),
]

# extract_facts() converts matching user text into a dictionary of fact key/value pairs.
# If a result is later stored, memory.py should write it to customer-memory.
def extract_facts(text):
    # found collects facts found in this text; it is separate for each call.
    # Namespace: no direct namespace; the result may feed customer-memory later.
    found = {}

    # Iterate through each configured fact key and regular-expression pattern.
    # Namespace: none at this stage; this loop only performs local text matching.
    for key, pattern in PATTERNS:
        # Search this text once for the current pattern, ignoring letter case.
        # re.I makes matching case-insensitive, while re.search returns the first match.
        # Namespace: none; the match is held in memory locally until used.
        m = re.search(pattern, text, re.I)

        # Continue only when this pattern found an explicit text value.
        # A match is treated as user-declared fact input for extraction purposes.
        if m:
            # Remove surrounding whitespace and trailing punctuation from the captured value.
            # This cleans the first capture group while preserving the original fact key.
            # Namespace: none; cleaning happens before any possible customer-memory storage.
            value = m.group(1).strip().rstrip('.,!?')

            # Order IDs need normalized format for consistent later storage and comparison.
            # This branch is used because raw matching permits either a space or hyphen.
            if key == 'order_id': value = value.upper().replace(' ', '-')

            # Store the cleaned value under the fact's logical key.
            # Storage into this dictionary does not write to any Pinecone namespace yet.
            found[key] = value

    # Return all explicitly extracted facts found in the supplied text.
    # A caller may pass these values to memory.py for the customer-memory namespace.
    return found

# memory_question() determines whether a question is asking to recall saved information.
# No Pinecone query occurs here; another service first identifies this intent and
# can then search memory.py, whose customer-memory namespace is thread-isolated.
def memory_question(q):
    # Lowercase the question so the keyword checks do not depend on user capitalization.
    # Namespace: none; this is only local question classification.
    low = q.lower()

    # Check whether the lowercase question contains one of the known memory prompts.
    # any() returns True immediately on the first match and False when none match.
    # This result can lead to a customer-memory Pinecone search in the caller flow.
    return any(x in low for x in ('what is my name', "what's my name", 'what was my name',
        'what is my favorite', 'what is my favourite', 'what programming language',
        'what language do i prefer', 'what did i tell you', 'what was my order number',
        'what is my order number', 'remember about me', 'remember my', 'summarize our conversation',
        'summarise our conversation', 'what did we discuss', 'what do you know about me'))