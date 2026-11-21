---
name: web-research
description: Find a current fact on the web and answer with links.
---

# Web research

Use this when the answer is not in memory or in the chat: news, prices, versions, docs.

## Steps
1. Call `web_search` with 3 to 6 key words.
2. Pick 2 or 3 results from different sites.
3. Call `web_fetch` for each page. Read only the part that answers the ask.
4. Compare the pages. If they disagree, say so.
5. Answer in a few lines. End with the links you used.

## Rules
- Never answer from the search snippets alone.
- No result -> change the key words once. Then say you found nothing.
- Give the date of the page when the fact can go old.
