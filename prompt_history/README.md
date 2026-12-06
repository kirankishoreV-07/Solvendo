# Prompt history

`claude_code_session_export.zip` is the raw, unedited export of the Claude Code session (desktop app → session menu → Export). It holds:
- `transcript.jsonl`: every prompt, reply and tool call
- the research subagent's transcript
- session metadata

The session's arc in short:
1. Read the brief and profiled the data.
2. Researched entity resolution and fact-checking methods.
3. Wrote a plan, then revised it twice after outside critique.
4. Built Problem A iteratively (F1 0.954 → 0.970; run time 20 s → 8 s).
5. Verified Problem B through official sources, with an overturn pass.
6. Ran a clean-room Linux test and a stress test.
7. Took an outside audit, accepted most of it, and re-tested everything.

`../DECISIONS.md` lists every change of direction.
