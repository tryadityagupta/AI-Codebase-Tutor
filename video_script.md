# Video script — onboarding tutorial for `email-classifier`

10 scenes, ~1m00s total.


## Scene 1: email-classifier  (~6s)

- 10 code files, 2,439 lines
- Languages: html, markdown, python, text
- 5 API routes
- 6 commits of history

> **Narration:** Welcome to email-classifier. Here is the ten thousand foot view before we dive in.

## Scene 2: audit_teacher.py  (~6s)

- audit_teacher.py - check the teacher against labels YOU already made b
- def _user_labels(service...)
- def _emails_under(service, label_id, n...)
- def main(per_label...)

> **Narration:** Next, audit_teacher.py. audit_teacher.py - check the teacher against labels YOU already made by hand.

## Scene 3: build_dataset.py  (~6s)

- build_dataset.py - bootstrap a labeled dataset for fine-tuning.
- def already_labeled(...)
- def _fetch(service, label_ids, n...)
- def _user_labels(service...)
- def main(inbox, per_label...)

> **Narration:** Next, build_dataset.py. build_dataset.py - bootstrap a labeled dataset for fine-tuning.

## Scene 4: classifier.py  (~6s)

- classifier.py - the ML layer, now fully LOCAL.
- def to_text(sender, subject, body...)
- def classify_email(subject, body, sender...)

> **Narration:** Next, classifier.py. classifier.py - the ML layer, now fully LOCAL.

## Scene 5: cleanup_labels.py  (~6s)

- No docstring.
- def main(...)

> **Narration:** Next, cleanup_labels.py. No docstring.

## Scene 6: gmail_service.py  (~6s)

- gmail_service.py - the Gmail layer.
- def get_service(...)
- def fetch_recent_emails(service, max_results...)
- def _strip_html(html...)
- def _collect_parts(payload, found...)

> **Narration:** Next, gmail_service.py. gmail_service.py - the Gmail layer.

## Scene 7: main.py  (~6s)

- main.py - the API layer (the Server box).
- def lifespan(app...)
- def health(...)
- def classify(email...)
- def rename_label(rename...)

> **Narration:** Next, main.py. main.py - the API layer (the Server box).

## Scene 8: storage.py  (~6s)

- No docstring.
- def init_db(...)
- def set_override(user_id, original_label, custom_label...)
- def get_overrides(user_id...)
- def apply_override(user_id, label...)

> **Narration:** Next, storage.py. No docstring.

## Scene 9: teacher.py  (~6s)

- teacher.py - the "teacher" for knowledge distillation.
- def _match_category(raw...)
- def label_email(subject, body, sender...)

> **Narration:** Next, teacher.py. teacher.py - the "teacher" for knowledge distillation.

## Scene 10: How we got here  (~6s)

- 2026-06-05  Episode 1: core classify-and-extract API engine
- 2026-06-11  Added storage layer
- 2026-06-16  Add Gmail integration and switch to LLM-based labeling
- 2026-06-16  Added new end to end flow diagram
- 2026-06-16  Added notes and handoff doc

> **Narration:** The git history tells the story of this project.