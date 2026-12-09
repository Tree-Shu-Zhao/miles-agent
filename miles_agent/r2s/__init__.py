"""R2S teacher repair (the paper's pipeline) over the pilot dump of an opd arm, in token space.

Stages, each `python -m miles_agent.r2s.<stage>` over plain jsonl (docs/r2s.md section 4):
  A  divergence.py  per-turn student/teacher divergence; the top states
  B  takeover.py    the base teacher finishes each state's episode K times through the live env
  J  judge.py       WebShop only: the teacher judges each purchase against the instruction
  C  select.py      the per-env table and the selection rule that picks tau
  D  label.py       privileged top-k teacher labels on the student's episode, with tau in context
  E  teacher_ft.py  full-parameter FT of the teacher on the labels, promoted only when held-out CE drops
common.py holds the dump row, jsonl io, summaries, resume helpers and the shared flags. No stage parses chat text.
"""
