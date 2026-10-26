# status_check.py — rule change log

Each version lists what changed in the rules, why (the example events that showed the problem), and the results after the change.
Every version must still score 9 of 9 caught and 0 wrongly flagged on the conv-26 hand labels (status_corrections.csv).
Errors found at each version are listed in `out/status_rule_errors.csv` (the `fixed_in` column says which version fixed them).

## v1: original rules
- FUTURE: gonna, going to, plan, planning, thinking about/of, next week/month/year/summer, wanna, want to, hope to, look(ing) forward, can't wait, will, ready to, when i have, could, let's, signed up, looking into, researching
- PAST: "i/we (just/finally/recently) <word ending in -ed / went / took / had / made / did / got / ran / saw / met / found / began / bought>", plus yesterday, last week/weekend/month/year/night/<day>, recently, ago
- ONGOING: "i'm / i am / we're / we are / i've been / we've been / been (still/just/now/really) <word ending in -ing>"
- Order: future words win, then past or ongoing words, then photo shared, otherwise stays planned
- conv-26: caught 9 of 9, wrongly flagged 0
- conv-30: changed 27 planned events to occurred (too many)

## v2: verbs that start something
- Change: added `to (open|start|launch|expand|build|grow)|(now )?i can|we can` to FUTURE
- Why: conv-30_s3_e3 "i'm still searching for a place to open my dance studio" (ONGOING rule fired on a plan); conv-30_s3_e2 "now i can expand" (photo rule fired on a plan)
- conv-26: caught 9 of 9, wrongly flagged 0
- Changed counts: conv-30 18 of 47 | conv-41 14 of 34 | conv-42 27 of 43 | conv-43 24 of 55 | conv-44 24 of 55 | conv-47 21 of 49 | conv-48 17 of 38 | conv-49 10 of 43 | conv-50 34 of 65

## v3: future time words, "planned", "decided to"
- Change: added `this (weekend|week)|tomorrow|tonight|weekends? later|planned|decided to` to FUTURE
- Why: "-ing" is also used for plans ("i'm hiking with some buddies this weekend", conv-42_s14_e4; "i'm organizing a gaming party two weekends later", conv-42_s14_e3); `\bplan\b` does not match "planned" ("we already planned a gaming session", conv-42_s23_e2); a decision is not the event ("we decided to do doggy playdates", conv-42_s13_e1)
- Also added: the script now prints the sentence and turn that caused each change to occurred, so changes can be reviewed
- conv-26: caught 9 of 9, wrongly flagged 0
- Changed counts: conv-30 18 of 47 | conv-41 13 of 34 | conv-42 21 of 43 | conv-43 23 of 55 | conv-44 23 of 55 | conv-47 20 of 49 | conv-48 16 of 38 | conv-49 10 of 43 | conv-50 34 of 65 (total 178)
- Hand review of all 178 changes: 131 correct, 27 wrong, 20 unclear (74-85% correct)

## v4: intention words and the "need" bug
- Change 1: added `consider|considering|hoping to|aiming|dying to|getting ready|coming up|soon|heading to` to FUTURE
- Why: "we're considering adopting a rescue dog" (conv-41_s17_e2); "i'm hoping to make a positive impact" (conv-47_s11_e3); "busy getting ready for a yoga retreat" (conv-48_s14_e1); "finals coming up this month" (conv-48_s24_e6); "my tour ends soon and i'm heading to boston" (conv-50_s15_e5)
- Change 2: PAST `\w+ed` changed to `(?!need\b)\w+ed`
- Why: "need" ends in -ed, so "we need to get the word out about the chili cook-off" (conv-41_s16_e4) was read as past tense
- Tried and removed: `should`. It was meant for conv-44_s14_e4 ("i shold take him hiking") but that word is misspelled, so it never matched; it also broke a correct event, conv-42_s19_e7 ("i thought i should do the same!", Nate recommends a book in that session), turning it to planned. Removed it.
- Result: 10 of the 11 targeted wrong changes fixed. conv-41_s16_e4 (chili cook-off) is still wrong: the "need" fix stopped the PAST rule, but the turn has a photo, so the photo rule fires instead.
- No correct events changed (checked event by event against v3).
- conv-26: caught 9 of 9, wrongly flagged 0
- Changed counts: conv-30 17 of 47 | conv-41 11 of 34 | conv-42 21 of 43 | conv-43 23 of 55 | conv-44 22 of 55 | conv-47 17 of 49 | conv-48 14 of 38 | conv-49 10 of 43 | conv-50 33 of 65 (total 168)
- Of the 168 changes: 131 correct, 17 wrong, 20 unclear (78-90% correct, up from 74-85% at v3)

## Known errors left (not fixed by rules)
- Wrong sentence matched: the keyword search picks a sentence about something else, mostly with the photo rule when only one common word matches ("my team is like my second family" used for "visiting family")
- Subtle wording a word list can't catch: "i'm down for a hike", "i booked a flight", "i got picked for a workshop", "on sunday i am going on a picnic"
- These are why outcome links get a hand spot-check (B4)
