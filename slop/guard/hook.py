#!/usr/bin/env python3
"""Claude Code PreToolUse hook for slopguard.

Reads the hook event JSON on stdin. For a Bash tool call whose command installs packages, runs the guard and:
  BLOCK -> permissionDecision "deny"  (the reason, with evidence and a suggested real package, goes to Claude)
  WARN  -> permissionDecision "ask"   (the reason is shown to the user in the permission prompt; in a -p run
                                        Claude Code denies the call and Claude reads the reason)
           --on-warn deny     -> deny with the reason, so the agent must relay it to the user
           --on-warn context  -> no decision; the reason is added to Claude's context (additionalContext)
  PASS / UNCHECKED / no install command -> no decision (exit 0, no output): the normal permission flow applies.
The hook never returns "allow", so it can only make a call stricter, never auto-approve it.
Fails open: an internal error or an unreachable registry never blocks the tool call (a systemMessage says so).

Options (put them in "args" of the hook entry): the slopguard rule options (--model-cutoff, --max-edit, ...),
plus --on-warn {ask,deny,context}. Env: SLOPGUARD_LANG, SLOPGUARD_MODEL_CUTOFF, SLOPGUARD_CACHE.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slopguard as sg  # noqa: E402

QUICK = re.compile(r'\b(pip\d*(\.\d+)?|python\d*(\.\d+)?|py|uvx?|poetry|pipx|pipenv|pdm|npm|npx|yarn|pnpm|bunx?)\b')
AGENT_NOTE = {
    'ko': '이 설치 명령은 실행되지 않았습니다. 같은 패키지로 다시 시도하지 말고, 사용자에게 위 근거를 알리세요. '
          '제안된 실제 패키지가 용도에 맞으면 그것을 쓰세요.',
    'en': 'This install command was not run. Do not retry with the same package; tell the user the evidence above, '
          'and use the suggested real package if it fits the task.',
}
WARN_NOTE = {
    'ko': '사용자 확인 없이 이 패키지를 설치하지 마세요. 위 경고를 사용자에게 보여주세요.',
    'en': 'Do not install this package without the user\'s confirmation; show them the warning above.',
}


def decide(payload: dict, guard: 'sg.Guard', lang='ko', on_warn='ask'):
    """-> hook output dict, or None for "no decision"."""
    if payload.get('tool_name') != 'Bash':
        return None
    cmd = (payload.get('tool_input') or {}).get('command') or ''
    if not isinstance(cmd, str) or not QUICK.search(cmd):
        return None
    rep = guard.check_command(cmd, cwd=payload.get('cwd') or None)
    if not rep['results']:
        return None
    text = 'slopguard\n' + sg.render_text(rep, lang, color=False, cfg=guard.cfg)
    v = rep['verdict']
    flagged = [r for r in rep['results'] if r['verdict'] in ('BLOCK', 'WARN')]
    short = 'slopguard: ' + ', '.join(f"[{sg.MSG[lang][r['verdict']]}] {sg.clean(r['name'], 60)}" for r in flagged)
    hso = {'hookEventName': 'PreToolUse'}
    if v == 'BLOCK':
        hso.update(permissionDecision='deny', permissionDecisionReason=f'{text}\n\n{AGENT_NOTE[lang]}')
        return {'hookSpecificOutput': hso, 'systemMessage': short}
    if v == 'WARN':
        if on_warn == 'deny':
            hso.update(permissionDecision='deny', permissionDecisionReason=f'{text}\n\n{WARN_NOTE[lang]}')
            return {'hookSpecificOutput': hso, 'systemMessage': short}
        if on_warn == 'context':
            hso.update(additionalContext=text)
            return {'hookSpecificOutput': hso, 'systemMessage': short}
        hso.update(permissionDecision='ask', permissionDecisionReason=text)
        return {'hookSpecificOutput': hso}
    failed = [r for r in rep['results'] if any(x['code'] == 'lookup_failed' for x in r['reasons'])]
    if failed:
        return {'systemMessage': 'slopguard: ' + '; '.join(sg.reason_lines(r, lang)[0] + f' ({sg.clean(r["name"], 60)})' for r in failed)}
    return None


def main(argv=None, stdin=None, stdout=None, guard=None):
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    try:
        p = sg.build_parser()
        p.add_argument('--on-warn', choices=['ask', 'deny', 'context'], default=os.environ.get('SLOPGUARD_ON_WARN', 'ask'))
        a = p.parse_args(argv if argv is not None else sys.argv[1:])
        cfg = sg.config_from_args(a)
        cfg.timeout = min(cfg.timeout, 5.0)
        payload = json.loads(stdin.read() or '{}')
        out = decide(payload, guard or sg.Guard(cfg), a.lang, a.on_warn) if isinstance(payload, dict) else None
    except Exception as e:                       # fail open, but say so
        out = {'systemMessage': f'slopguard hook error (not checked): {sg.clean(e, 120)}'}
    if out:
        stdout.write(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
