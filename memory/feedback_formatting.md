---
name: Do not reformat code
description: Never change indentation, spacing, or alignment when editing files
type: feedback
---

Only make the minimal change requested. Never reformat, reindent, realign, or restyle code that is not directly part of the change. Use Edit with surgical old_string/new_string pairs, not Write to rewrite entire files.

**Why:** User explicitly said not to touch formatting.

**How to apply:** Always use Edit for targeted changes. If a file must be fully rewritten (e.g. new file), copy the existing formatting exactly as-is.
