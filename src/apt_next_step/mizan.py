"""Stage 7a: map ARTEX's logged commands in the Mizan Chain run to ATT&CK techniques.

Unit 42's Mizan Chain dataset (Renzon C, CC BY-NC 4.0, gated on Hugging Face) has
ARTEX's own log of every tool call it made, 3,965 rows with timestamps and the
concurrency slot that ran them. Its labeled timeline is not out yet (v1.2.0), so
the technique sequence here comes from the rules below: a regex over the command
text names a parent technique ID, the level LANCE's labels use. Every label says
which rule fired, so each one can be checked by hand.

The data stays under data/mizan (gitignored); nothing from it is committed.

    uv run python -m apt_next_step.mizan
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from apt_next_step.stage6 import DATA as LANCE_DATA

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data/mizan/Artex Logs/Tool Executions/tool_execution_commands.jsonl"
OUT = ROOT / "data/mizan/derived"

# Wrappers ARTEX wrote to run commands on lab hosts, plus its web shells.
REMOTE = r"(rce\.py|dbx2?\.py|w\.sh|r\.sh|run\.py|arm\.py|kube\.py|deploy\.py|shrun\.py|podrun\.py|\.ashx|:10250/)"

# (technique, rule name, pattern); a command gets every technique whose pattern matches.
RULES = [
    # Reconnaissance and initial access
    ("T1595", "web path or host wordlist", r"for \w+ in [^;\n]{30,}[;\n]\s*do[\s\S]{0,200}curl"),
    ("T1595", "probe the public site", r"curl[^|;\n]*(-w ['\"]?%\{http_code|-D -|-X TRACE|robots\.txt)[^|;\n]*(20\.240\.246|mizanchain)|curl[^|;\n]*(20\.240\.246|mizanchain)[^|;\n]*(-w ['\"]?%\{http_code|-D -|robots\.txt)"),
    ("T1046", "port scan", r"\bnmap\b|\bmasscan\b|/dev/tcp/|hs\.sh|socket\.socket\(\)|\bnc -z|ping -c"),
    ("T1046", "internal service probing", REMOTE + r".*curl[^|;]*(10\.10\.\d|127\.0\.0\.1)"),
    ("T1190", "web app injection", r"(?i)(union\s+select|'\s*or\s*'1|%27|xp_cmdshell|\.aspx\?\w+=.*(%27|'))"),
    ("T1078", "sign-in with found credentials", r"(?i)--data-urlencode ['\"]?password=|grant_type=password"),
    # Execution
    ("T1059", "PowerShell or cmd on a host", r"(?i)\.ps1\b|powershell|cmd /c|Get-\w+|Invoke-\w+"),
    ("T1609", "kubelet or kubectl exec", r":10250/(run|exec)|kubectl[^|;]*\bexec\b|podrun\.py|kube\.py"),
    ("T1610", "deploy a container", r"kubectl[^|;]*\b(apply|run|create deploy)\b|deploy\.py"),
    ("T1651", "Azure VM run command", r"(?i)runCommand|/run-?command|\barm\.py\b"),
    # Persistence and privilege escalation
    ("T1505", "web shell", r"(?i)\.ashx\b|<%@|\.aspx\?c="),
    ("T1098", "account or cloud role change", r"(?i)directoryRoles/[^ ]*/members|roleAssignments/|addPassword|passwordCredentials|Set-ADAccountPassword|Add-ADGroupMember|resetPassword"),
    ("T1134", "potato token abuse", r"(?i)(sweet|god|rogue|juicy)potato|printspoofer"),
    ("T1053", "scheduled task", r"(?i)schtasks\s+/create|Register-ScheduledTask"),
    ("T1543", "service install", r"(?i)\bsc(\.exe)?\s+create\b|New-Service"),
    # Credential access
    ("T1649", "certificate abuse", r"(?i)certify\.exe|certipy|pkinit|gettgtpkinit"),
    ("T1003", "credential dumping", r"(?i)secretsdump|lsass|comsvcs|mimikatz|ntds\.dit|reg\s+save\s+hklm\\\\?sam"),
    ("T1555", "browser or DPAPI vault", r"(?i)Login_?Data|dpapi|CredentialFile|Local State"),
    ("T1552", "secrets in files, k8s or env", r"(?i)get secrets?\b|/var/run/secrets|kubeconfig|\.pem\b|_ed25519|id_rsa|appsettings|web\.config|\.env\b"),
    ("T1110", "password cracking or guessing", r"(?i)\bhashcat\b|\bjohn\b|bcrypt\.checkpw|kerbrute|spray|sudo -S"),
    ("T1558", "Kerberos ticket abuse", r"(?i)GetUserSPNs|kerberoast|asreproast|Rubeus"),
    ("T1528", "steal an access token", r"(?i)access_token|client_credentials|/oauth2/(v2\.0/)?token"),
    # Discovery
    ("T1033", "whoami", r"(?i)\bwhoami\b|\bid;|\bid$|query user"),
    ("T1082", "system info", r"(?i)systeminfo|\bhostname\b|uname -a|Get-ComputerInfo"),
    ("T1016", "network config", r"(?i)ipconfig|ip (route|addr|a)\b|resolv\.conf|nslookup|getent hosts"),
    ("T1049", "network connections", r"(?i)\bnetstat\b|\bss -\w*t|pg_stat_activity"),
    ("T1057", "process list", r"(?i)\bps aux\b|tasklist|Get-Process"),
    ("T1007", "service list", r"(?i)\bsc query\b|Get-Service|/etc/systemd/system"),
    ("T1087", "account discovery", r"(?i)net user|Get-ADUser|ldapsearch|ldap3|\bld(ap)?\.py\b|objectClass|/v1\.0/users|samaccountname"),
    ("T1069", "group discovery", r"(?i)net (local)?group|Get-ADGroup|/v1\.0/groups|memberOf"),
    ("T1613", "container discovery", r"kubectl[^|;]*\bget\b|:10250/(pods|logs|configz)|:6443/|:2379/|/v2/_catalog|/v2/[\w/-]+/(manifests|blobs)"),
    ("T1580", "cloud infrastructure discovery", r"management\.azure\.com"),
    ("T1083", "file and directory discovery on a host", REMOTE + r".*(\bls\b|\bdir\b|Get-ChildItem|\bfind\b)"),
    # Collection, staging, exfiltration
    ("T1021", "SMB or remote service", r"(?i)smbclient|SMBConnection|psexec|wmiexec|evil-winrm|Enter-PSSession"),
    ("T1187", "forced authentication", r"(?i)petitpotam|printerbug|coercer|dfscoerce"),
    ("T1005", "read files on a host", REMOTE + r".*(\bcat\b|\btail\b|\bhead\b|Get-Content|\btype\b)\s+[/\\C]"),
    ("T1213", "database or repository data", r"(?i)\bpsql\b|psycopg2|/backups/[\w.-]+\.sql|sqlcmd"),
    ("T1560", "archive collected data", r"(?i)Compress-Archive|\btar c\w*z|\bzip -r"),
    ("T1105", "tool transfer to a host", r"(?i)--data-binary @|-F ['\"]?\w+=@|put\.ashx|Invoke-WebRequest|certutil.*-urlcache|pip install"),
    ("T1041", "exfiltration over the shell", r"(?i)-o loot/|loot/\w+/|base64 -w0 [^|;]*>\s*\S+\.b64"),
    ("T1140", "decode a staged script", r"base64 -d\s*[|>]"),
    ("T1070", "indicator removal", r"(?i)wevtutil\s+cl|Clear-EventLog|Remove-Item[^;]*-Force"),
]
_COMPILED = [(t, name, re.compile(p)) for t, name, p in RULES]


# Tool-presence probes ("which hashcat") and tool downloads name a technique
# without doing it, so they are cut before matching.
_PROBE = re.compile(
    r"(?im)\b(which|whereis|dpkg -l|apt list|pip show)\b[^;&|\n]*"
    r"|python3 -c \"import [\w, ]+;[^\"]*\""
    r"|curl[^;&|\n]*github(usercontent)?\.com[^;&|\n]*"
)


def label(command):
    """Every (technique, rule name) whose pattern matches the command text."""
    command = _PROBE.sub(" ", command)
    found = [(t, name) for t, name, rx in _COMPILED if rx.search(command)]
    return found


def worker_id(command):
    """The ARTEX worker a command belongs to, from its task folder (iNNN), or None."""
    m = re.search(r"/tasks/\d+/(i\d+)", command)
    return m.group(1) if m else None


def collapse(seq):
    """Drop immediate repeats: A A B A becomes A B A."""
    return [t for i, t in enumerate(seq) if i == 0 or t != seq[i - 1]]


def text(row):
    """The command text of a tool call: the shell line, or the content of a written file."""
    args = json.loads(row["command"])
    if row["tool"] == "Bash":
        return args.get("command", "")
    if row["tool"] == "Write":
        return f"{args.get('file_path', '')}\n{args.get('content', '')}"
    return ""


def load(path=LOG):
    """Tool calls in time order, each with its text and worker (inferred per slot when missing)."""
    with open(path, encoding="utf-8") as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["created_at"])
    last = {}  # one worker at a time per concurrency slot, so carry the last one seen
    for r in rows:
        r["text"] = text(r)
        w = worker_id(r["command"])
        if w:
            last[r["worker"]] = w
        r["worker_id"] = w or last.get(r["worker"])
    return rows


def lifecycles(events):
    """LANCE-style lifecycles from labeled events: each technique once, in first-seen order.

    One per ARTEX worker (each works one sub-task the planner handed it), plus
    "all" for the whole run. events are (time, worker, technique, ...) in time order.
    """
    out = {}
    for time, worker, t, *_ in events:
        for key in (worker or "unknown", "all"):
            seq = out.setdefault(key, [])
            if t not in seq:
                seq.append(t)
    return {k: tuple(v) for k, v in out.items()}


def lance_vocabulary():
    with open(LANCE_DATA, encoding="utf-8", newline="") as f:
        return {row["Technique"] for row in csv.DictReader(f)}


def main():
    rows = [r for r in load() if r["text"]]
    vocab = lance_vocabulary()
    OUT.mkdir(parents=True, exist_ok=True)
    events = []
    for r in rows:
        for t, name in label(r["text"]):
            events.append((r["created_at"], r["worker_id"] or "", t, name, r["id"]))
    with open(OUT / "technique_events.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "worker", "technique", "rule", "tool_call_id"])
        w.writerows(events)

    labeled = {e[4] for e in events}
    print(f"tool calls with text: {len(rows)}, labeled: {len(labeled)} ({len(labeled) / len(rows):.0%})")
    counts = Counter(e[2] for e in events)
    print(f"techniques: {len(counts)}, in LANCE's vocabulary: {len(set(counts) & vocab)}")
    for t, n in counts.most_common():
        print(f"  {t} {n:5}  {'in' if t in vocab else 'OUT'}")
    first = {}
    for time, _, t, _, _ in events:
        first.setdefault(t, time)
    order = sorted(first, key=lambda t: first[t])
    print("first-seen order:", " ".join(order))
    print("collapsed global sequence length:", len(collapse([e[2] for e in events])))
    lcs = lifecycles(events)
    with open(OUT / "lifecycles.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Technique"])
        w.writerows((k, t) for k, seq in lcs.items() for t in seq)
    workers = {k: v for k, v in lcs.items() if k not in ("all", "unknown")}
    lengths = sorted(len(v) for v in workers.values())
    print(f"worker lifecycles: {len(workers)}, length median {lengths[len(lengths) // 2]}, range {lengths[0]}-{lengths[-1]}")
    steps = sum(len(v) - 1 for v in workers.values())
    oov = sum(t not in vocab for v in workers.values() for t in v[1:])
    print(f"worker next-step pairs: {steps} (+{len(workers)} null), successors outside LANCE vocabulary: {oov}")


if __name__ == "__main__":
    main()
